# Self-hosting a shared memory on Google Cloud Storage (GCS)

By default, `funes` is **100% local** (`~/.funes/memory/chunks.lance/`). When you want to sync
across machines or share a memory with teammates **inside your own GCP project**—without sending
session data to Hugging Face—bind or push to a private Google Cloud Storage bucket (`gs://<bucket>[/<prefix>]`).

Nothing organization- or bucket-specific lives in the `funes` codebase: every developer keeps their
own remote binding and optional aliases locally under `~/.funes/`.

## How it works

A GCS remote memory stores the same append-only Lance dataset (`chunks.lance/`) inside your bucket:

```text
gs://<your-bucket>/<prefix>/chunks.lance/
├── data/*.lance           immutable columnar fragments (text + provenance + 384-d vectors)
├── _indices/**            BM25 full-text + IVF_PQ vector indexes
├── _versions/*.manifest   Lance time-travel manifests (atomic conditional-put CAS)
└── _transactions/*.txn    transaction records
```

- **No server to operate**: `funes` talks directly to GCS via Lance's native GCP object store.
- **Safe multi-member pushes**: Concurrent pushes rely on GCS atomic conditional puts
  (`ifGenerationMatch=0`), retrying cleanly on commit conflicts.
- **Fail-closed secret gate**: `funes push gs://…` runs the exact same offline TruffleHog secret
  scan, in-place redaction, and hold-back gate as Hugging Face Hub pushes.
- **Fast warm recalls**: UUID-addressed immutable Lance files (`data/*.lance`, `_indices/**`,
  `_transactions/*.txn`) are cached locally under `~/.funes/cache/gcs/` on first read, while
  `_versions/` listings, manifests, and mutable hints always read live so teammates' new pushes
  appear immediately and recreated prefixes never serve stale metadata.
- **Local unpushed overlay + offline fallback**: When your host is bound to a `gs://` memory,
  `recall` queries both GCS and your own unpushed local turns in parallel, and degrades cleanly to
  your local index if offline.

## 1. Provision a private GCS bucket

`funes` never creates GCP buckets automatically—provision one through Terraform or `gcloud` with
uniform bucket-level access and your preferred region/KMS policy:

```bash
gcloud storage buckets create gs://<your-team-bucket> \
  --location=us-central1 \
  --uniform-bucket-level-access
```

### IAM roles

| Audience | Recommended IAM role | Capabilities |
| --- | --- | --- |
| Teammates pushing & recalling | `roles/storage.objectUser` (on the bucket or prefix) | `recall`, `get`, `sessions`, `push`, `compact` |
| Read-only teammates / CI | `roles/storage.objectViewer` | `recall`, `get`, `sessions`, `scan`, `sketch` |

## 2. Authenticate locally

`funes` uses Google Cloud's standard Application Default Credentials (ADC) chain:

```bash
gcloud auth application-default login
```

Alternatively:
- Set `GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json` (supports service accounts,
  authorized-user ADC, and Workload Identity `external_account` files).
- On GCE / GKE / Cloud Run, Workload Identity / Metadata Server credentials work automatically.
- Or point `[gcs].service_account_path` in `~/.funes/config.toml` at a key file.

## 3. Configure a local alias & bind (optional)

Each developer can either use the full `gs://` URI directly or define a short local alias in
`~/.funes/config.toml`:

```bash
# Optional: save a short local alias on your machine
funes config set-remote team gs://<your-team-bucket>/funes/my-repo
funes config show

# Bind this host (all installed agents follow and start syncing to it)
funes bind team
# …or without an alias:
funes bind gs://<your-team-bucket>/funes/my-repo
```

To push or recall one-off without changing your host binding:

```bash
funes push gs://<your-team-bucket>/funes/my-repo
funes recall "why did we switch to Cloud Run" --memory gs://<your-team-bucket>/funes/my-repo
```

To switch back to local-only at any time:

```bash
funes bind local
```

## Local config options (`~/.funes/config.toml`)

Run `funes config init` to generate a commented starter file:

```toml
[remotes]
team = "gs://my-team-bucket/funes-memory"
personal = "hf://datasets/your-user/funes-memory"

[gcs]
# service_account_path = "/path/to/service-account.json"
# endpoint = "http://127.0.0.1:4443"
# skip_signature = false
# cache = true
```

Environment overrides:
- `FUNES_GCS_ENDPOINT` — overrides `[gcs].endpoint`.
- `STORAGE_EMULATOR_HOST` — standard GCP emulator address (e.g. `127.0.0.1:4443` for
  `fake-gcs-server`); automatically enables HTTP and unsigned requests when no GCP credentials are
  present.
- `FUNES_GCS_SKIP_SIGNATURE=1` — skips request signing (for local emulators).

## Optional: zero Hugging Face egress (air-gapped environments)

If your security policy forbids any outbound requests to `huggingface.co`:
1. Mirror the two pinned local model repos (~710 MB total) into your internal GCS bucket and sync
   them into `~/.cache/huggingface/hub/`:
   - `BAAI/bge-small-en-v1.5` (or `intfloat/multilingual-e5-small`)
   - `Alibaba-NLP/gte-reranker-modernbert-base`
2. Mirror agent integrations in an internal git repo and install with `funes add <agent> --from <dir>`.
3. Set `FUNES_NO_TELEMETRY=1`.
