# Configuration and local files

funes requires no configuration file — by default it is 100% local (`~/.funes/memory`). An optional
per-host `~/.funes/config.toml` (`funes config init`) lets each developer define named remote
aliases (`[remotes]`) and optional GCP Cloud Storage overrides (`[gcs]`). A read's memory is the
one it names, else the one this host is bound to (`funes bind`), else the local memory; the hooks
publish to the bound memory. The files below hold the local derived memory, incremental state, the
binding, optional local config, and integration wiring.

## The funes home

`FUNES_HOME` changes funes's state directory; the default is `~/.funes`. On Windows `~` is your
user profile, `%USERPROFILE%`.

```bash
FUNES_HOME=/tmp/funes-demo funes index ./traces
FUNES_HOME=/tmp/funes-demo funes recall "what changed"
```

Use the same value on every command that should see that isolated memory. This is useful for demos,
benchmarks, and tests because it leaves the normal local memory untouched.

| Path below `$FUNES_HOME` | Purpose |
| --- | --- |
| `memory/chunks.lance/` | The local Lance memory: passages, provenance, embeddings, and search indexes. |
| `state.json` | Per-source incremental indexing state. |
| `index-coverage.json` | The last sweep's small coverage snapshot used by `funes status`. |
| `pushed/` | Per-remote receipts used to report this host's pending push coverage. |
| `bound` | The memory this host is bound to, as typed to `funes bind`; absent when the host is local. |
| `config.toml` | Optional local configuration (`0600` on Unix): `[identity]` author handle/email, `[remotes]` aliases, `[repo_remotes]` per-repository targets, and `[gcs]` transport overrides (managed with `funes config`). |
| `repo-map.json` | Durable local worktree lease map (`0600` on Unix, guarded by `repo-map.lock`): maps checkout and linked-worktree paths to their authoritative `origin` repository so transcripts drained after worktree removal still attribute cleanly. |
| `cache/gcs/` | Local whole-file read-through cache for immutable Lance files fetched from `gs://` remotes. |

### Author identity (`[identity].author` and `FUNES_AUTHOR`)

Remote pushes (`funes push`) stamp outgoing chunks with `pushed_by`, resolved from `FUNES_AUTHOR`,
then `[identity].author` in `~/.funes/config.toml`, then `git config --get user.email`:

```bash
funes config set-author alice@example.com
funes config get-author
funes config clear-author
```

Values must be a valid ASCII handle or email (`alice` or `alice@example.com`, `1..=128` chars, no
spaces or `"Name <email>"` display wrappers).

### Ephemeral worktrees and repository attribution repair

When an agent works in a short-lived `git worktree` that is deleted before background spool hooks
drain, `funes` consults `$FUNES_HOME/repo-map.json` to recover the checkout's `origin` repository
(`owner/name`). Live checkouts (and their linked `git worktree list` entries) populate
`repo-map.json` automatically during `funes index`; worktree orchestrators can also pre-register a
worktree explicitly without touching `store.lock`:

```bash
funes config record-worktree /abs/path/to/worktree
funes config record-worktree /abs/path/to/removed-worktree --from-checkout /abs/path/to/primary
```

For automated multi-repo workflows, `funes index` also supports:

- `--no-embed` — ingest chunks and refresh text search indexes without loading the embedding model.
- `--repo <owner/name>` — embed only pending chunks attributed to `<owner/name>` (never overrides
  the `repo` recorded on ingested turns).
- `--wait-lock <secs>` — wait up to `0..=300` seconds for `store.lock` instead of exiting
  immediately with `EX_TEMPFAIL` (`75`) when invoked off-TTY.
- `--repair-repos` — backfill empty `repo` metadata in place on stored chunks using live `cwd`,
  `$FUNES_HOME/repo-map.json`, and fail-closed `tool_use` path attribution without re-embedding
  vectors.

### Per-repository `.funes.toml` (Trust-On-First-Use)

Any private or public repository can optionally commit a 2-line `.funes.toml` at its git root so
teammates do not need to copy-paste bucket URIs manually while keeping the `funes` binary itself
100% generic:

```toml
[memory]
remote = "gs://my-team-bucket/my-repo"
```

- Only `[memory].remote` (`gs://…`, `hf://datasets/…`, or `<org>/<repo>`) is permitted — transport
  overrides (`[gcs]`, `endpoint`, `skip_signature`, credentials), local paths, symlinks, and unknown
  fields are rejected fail-closed.
- Never trusted silently: running `funes push --current-repo` or `funes recall --current-repo`
  prompts once at a terminal (`[y/N]`, default no) and refuses off-TTY until you run
  `funes config trust-repo`, which saves the mapping into your local `~/.funes/config.toml`
  `[repo_remotes]`.
- Your local `~/.funes/config.toml` `[repo_remotes]` always takes precedence if you want to
  override a repository's `.funes.toml`.

The memory and indexing state are derived from the original agent transcripts and can be rebuilt,
and push receipts can be recreated by running `funes push <memory>`.

`FUNES_HOME` does **not** relocate agent configuration, installed integrations, model caches, or
the install id (`~/.funes/install-id`). Those paths must remain stable after an agent records them.

## Agent integration files

`funes add <agent>` installs the integration under `~/.funes/agents/<id>/`, and the integration's
setup registers it with the agent. `funes remove <agent>` removes that registration and the
integration's files.

Beside each integration's directory, `~/.funes/agents/<id>.json` records what `funes add`
installed there and where the files came from. A funes from before the host binding noted a memory
beside each agent, as `<id>.memory`; the next `funes update` or bare `funes add` moves that into
the binding.

What each integration installs into its agent, and which of its agent's events it hooks, is in the
integration's README — the maintained ones are in
[funes-integrations](https://github.com/huggingface/funes-integrations#readme).

## Authentication

Private-memory reads and all Hub writes need a Hugging Face token. funes uses the first non-empty
token in this order:

1. `HF_TOKEN`
2. `HUGGING_FACE_HUB_TOKEN`
3. `HUGGINGFACE_TOKEN`
4. the token file, written by `hf auth login`: `$HF_TOKEN_PATH` if set, else `$HF_HOME/token`
   (`HF_HOME` defaults to `~/.cache/huggingface`)

`HF_HUB_DISABLE_IMPLICIT_TOKEN`, set to anything, makes funes use none of them, as it does hf-hub.

A token used only for recall needs read access; `push` needs write
access to the target dataset repository. Public-memory recall needs no token.

## Model and remote caches

The default inference backend downloads its pinned embedder and reranker into the standard
Hugging Face cache (`$HF_HUB_CACHE` when set, else `$HF_HOME/hub`, else
`~/.cache/huggingface/hub`). The optional ONNX build
downloads its reranker there too, and its embedders into fastembed's `.fastembed_cache` under the
process working directory unless configured by that library.

Remote `hf://` recall also uses the standard hf-hub file cache. `HF_HUB_CACHE` can relocate that
cache; `HF_HOME` relocates the broader Hugging Face home. See [hub-caching.md](hub-caching.md) for the
file-grained cache design and cold-versus-warm behavior.

## Environment reference

| Variable | Effect |
| --- | --- |
| `FUNES_HOME` | Local memory and funes state directory; default `~/.funes`. |
| `FUNES_AUTHOR` | Explicit author handle or email (`alice@example.com`) stamped as `pushed_by` on `funes push`, overriding `[identity].author` and `git config user.email`. Fails closed if set to an empty or invalid value. |
| `FUNES_BIN` | Binary path recorded in supported MCP registrations and used by the pi bridge. Hook workers instead find `funes` on `PATH` or in common install directories. |
| `FUNES_MEMORY` | Per-run memory override understood by the pi extension; otherwise its copy of the host's binding is used. |
| `FUNES_INTEGRATIONS` | Directory `funes add` installs an agent integration from, instead of the published one. funes can't vouch for those files, so it asks you to confirm before running them — once, until they change. |
| `FUNES_TRUFFLEHOG` | Explicit TruffleHog binary for secret scanning. Push and scrub refuse to run without one. |
| `GOOGLE_APPLICATION_CREDENTIALS` | Standard GCP ADC / service account / Workload Identity JSON file for `gs://` memories (see [gcs.md](gcs.md)). |
| `FUNES_GCS_ENDPOINT`, `STORAGE_EMULATOR_HOST` | Custom GCS API endpoint or local emulator address (`fake-gcs-server`) for `gs://` memories. |
| `FUNES_GCS_SKIP_SIGNATURE` | Set to `1`/`true` to skip GCS request signing against unauthenticated local emulators. |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HUGGINGFACE_TOKEN` | Hugging Face authentication, in the precedence shown above. |
| `HF_TOKEN_PATH` | The token file, when it is not `$HF_HOME/token`. |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN` | Set to anything: no token is used, from the variables or a file. |
| `HF_HOME` | Hugging Face home: the token file, and the default backend's model cache. |
| `HF_HUB_CACHE` | Hugging Face Hub file-cache location, including cached remote-memory files. |
| `HF_HUB_USER_AGENT_ORIGIN` | Origin hf-hub appends to the User-Agent of every Hub request. funes adds `funes/<version>` and an optional `install/<id>`, keeps caller origins such as `agent/<harness>`, and ends with an optional `os/<name>`. |
| `DO_NOT_TRACK`, `FUNES_NO_TELEMETRY` | Either set keeps the install id and the OS out of the User-Agent. |
| `NO_COLOR` | Disable ANSI color in human-facing terminal output. |
| `COLUMNS` | Human-rendering width, clamped to 40–120 columns. |

The host's binding is `$FUNES_HOME/bound`, written by `funes bind` alone, which `funes add <agent>
<memory>` runs first on a local host. Each agent's registration carries a copy, kept in step by
`bind` re-running the setups. `funes bind local` unbinds; `funes remove <agent>` removes that agent
integration without touching the binding or the memory.
