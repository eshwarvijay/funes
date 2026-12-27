<p align="center">
  <img src="docs/img/logo.png" alt="funes elephant mascot" width="180">
</p>

# funes

**Durable memory for your AI coding agents.** `funes` indexes your past sessions across all of them
and lets any agent recall the past decisions, rationale, and findings.
Your memory is a dataset you can publish to the Hugging Face Hub — then any machine, teammate, or
agent can recall from it.

![Asking a published memory why funes is append-only; funes recalls the relevant sessions and a coding agent answers, grounded, naming its sources](docs/img/ask.gif)

*Put a question to a memory and borrow a coding agent to answer it: funes recalls the relevant sessions, hands them over, and you get one grounded answer that names the sessions it drew from — nothing installed. Here it reads the public `huggingface/funes-memory` dataset named right in the command.*

## Features at a glance

- **Your agent recalls your past work.** The model spontaneously uses `funes` to recall prior decisions, rationale, and findings mid-task.
- **One memory across your agents.** Each agent you add indexes into a single memory;
  recall spans all of them, and every hit shows which agent it came from.
- **Your memory is a Hugging Face dataset.** Publish it to the Hugging Face Hub; a teammate,
  another of your machines — or anyone, if you make it public — recalls from it with one flag.

![A coding agent, mid-task, reaches for funes on its own and recalls from the public huggingface/funes-memory dataset, then answers grounded, naming the session it drew from](docs/img/recall.gif)

*And it happens on its own: with funes added, your agent reaches for `recall` mid-conversation — no command to run. Here it recalls to answer a question about funes's own design, grounded, naming the session it drew from.*

![Choosing an embedding model in Claude Code, then Codex recalling that decision in a separate session](docs/img/cross-agents.gif)

*Different agents, one memory: Claude picks an embedding model; a session-end hook indexes it on its own; Codex — a separate agent — uses funes to recall the decision. No `funes` command in sight — the hooks do the capturing.*

*Look closely at Codex's hits: some timestamps predate this recording. Those are earlier takes of this very demo — funes had already memorized the rehearsals. An append-only memory has no clean take, so we kept the Droste effect rather than pretend otherwise.*

## Get funes

Linux, macOS:

```bash
curl -fsSL "https://huggingface.co/buckets/huggingface/funes/resolve/install.sh?src=readme" | sh
```

Windows:

```powershell
irm "https://huggingface.co/buckets/huggingface/funes/resolve/install.ps1?src=readme" | iex
```

[docs/installation.md](docs/installation.md) covers the installers' options, updating, the
prebuilt binaries and building from source.

Then add funes to your agent, with its id from this list:

<a href="https://github.com/huggingface/funes-integrations#readme">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/buckets/huggingface/funes-integrations/resolve/badge-dark.svg">
    <img alt="The maintained integrations, with the id and newest release of each" src="https://huggingface.co/buckets/huggingface/funes-integrations/resolve/badge-light.svg">
  </picture>
</a>

```bash
funes add <agent>
```

That one command sets everything up. Your agent gets `recall`, `get` and the other read tools.
funes indexes the agent's past sessions, then keeps the index current at every turn. With a memory
bound, it also pushes to that memory at each session boundary. After that, you just work.
`funes status` tells you whether recall reads your own memory yet. [docs/add.md](docs/add.md)
covers memory binding and what `funes add` does.

For another agent, see the integrations their authors maintain in
[funes-integrations/COMMUNITY.md](https://github.com/huggingface/funes-integrations/blob/main/COMMUNITY.md).
`funes add <id> --from …` installs one from where it is published. To write your own, start with
[Writing an integration](CONTRIBUTING.md#writing-an-integration).

funes identifies itself to the Hub. The User-Agent of its Hugging Face requests carries its version,
its OS and an anonymous install id. That id is a random UUID, created on the first run in
`~/.funes/install-id`. It is not derived from anything (your hostname, user, hardware or Hugging
Face account), and it goes nowhere but the Hub. It only lets the project count installs and active
installs, including local-only ones. Set `DO_NOT_TRACK=1` or `FUNES_NO_TELEMETRY=1` to leave the
id and the OS out, or delete the file to start a new id. The installer's own downloads only say
which script revision and platform they are for.

## Works across your agents (and models)

Your memory isn't tied to one tool. Because every agent you add indexes into a single
memory, you can **switch agents without losing anything** — start a task in Claude Code, pick it up
in Codex next week, and each one recalls the *entire* history, not just its own sessions (every hit
shows which agent it came from). Another agent can join by writing its sessions as
[funes JSONL](docs/funes-jsonl.md) turns files.

Models work the same way. funes runs pinned local embedding and reranking models, but no generative
model of its own: you reason with whatever your agent uses — through **pi**, any local model or one
served through the Hugging Face router. Switch models between sessions and the memory doesn't move.

## Your memory on your cloud (GCP GCS) or the Hub

`funes` is **local by default** (`~/.funes/memory`). When you want to sync across machines or share
a memory with teammates, choose either remote backend—configured locally per developer under
`~/.funes/`:

- **Self-hosted Google Cloud Storage (`gs://<bucket>/<prefix>`)** — keep all data inside your own
  GCP project with IAM access control, native conditional-put concurrency, and local file-grained
  read caching ([docs/gcs.md](docs/gcs.md)):
  ```bash
  funes config set-remote team gs://<your-bucket>/funes-memory
  funes bind team
  funes push team
  ```
- **Hugging Face Hub (`<user|org>/funes-memory`)** — publish as a private Hugging Face dataset repo:
  ```bash
  funes push <user|org>/funes-memory                    # publish your local memory's new chunks
  funes recall "..." --memory <user|org>/funes-memory   # read any remote memory for one call
  ```

Publishing to **either** backend passes through the same always-on, fail-closed TruffleHog secret
gate. Dataset repositories created on the Hub are **private by default**; GCS buckets are never
auto-created by funes so region, IAM, and KMS remain under your GCP admin's control.

That second form is how you read **someone else's** published memory on a topic, without touching
your own setup. Publishing is guarded: an always-on gate redacts credentials from what it publishes,
and holds back what it can't redact. And because a published memory is just a dataset, you can try
recall **right now**, before indexing anything of your own:

```bash
funes recall "why is funes append-only" --memory huggingface/funes-memory
```

And to get an **answer** rather than ranked passages, borrow an agent for one question — nothing
installed:

```bash
funes ask claude "why is funes append-only" --memory huggingface/funes-memory   # or: funes ask codex
```

See [docs/push.md](docs/push.md) for publishing, the secrets gate, selecting what to publish, and
inspecting a memory; [docs/ask.md](docs/ask.md) for grounded answers;
[docs/hub-caching.md](docs/hub-caching.md) for how remote recall caches to local speed.

## Commands

`funes add` wires all of this into your agent; each command is also usable on its own. Browse the
workflow-oriented [documentation index](docs/README.md) for the complete guides.

| Command | Docs |
| --- | --- |
| `funes add <agent> [memory]` / `funes bind <memory>` / `funes remove <agent>` / `funes mcp [memory]` | [docs/add.md](docs/add.md) — supported agents, integration lifecycle, memory binding, generic MCP clients, and hooks |
| `funes config init` / `show` / `set-remote` / `rm-remote` | [docs/configuration.md](docs/configuration.md) & [docs/gcs.md](docs/gcs.md) — local `~/.funes/config.toml` remote aliases and self-hosted GCP GCS options |
| `funes index [path]` / `funes compact [memory]` | [docs/index.md](docs/index.md) — build/update the memory and compact it; sources, incremental, flags |
| `funes recall "…"` / `funes get …` | [docs/recall.md](docs/recall.md) — recall passages and drill into them |
| `funes sessions` / `funes sketch …` / `funes scan …` | [docs/sessions.md](docs/sessions.md) — list sessions, digest one, find a literal in one |
| `funes ask <agent> "…"` | [docs/ask.md](docs/ask.md) — borrow an agent for a grounded answer |
| `funes push <memory>` (+ `scrub`, `status`) | [docs/push.md](docs/push.md) & [docs/gcs.md](docs/gcs.md) — publish and share a memory (self-hosted GCP GCS or HF Hub) |
| `funes export <dir>` | [docs/export.md](docs/export.md) — export sessions as ATIF trajectory files |
| `funes update` | [installation and updating](#get-funes) — replace the installed binary with a verified release, and update the agent integrations |

## How it works

`funes add` runs one loop: **index** what you've done, **recall** it when it matters — and index what
you just did, so it's recallable next time. Both halves are one deterministic pipeline: each source
is parsed into a generic turn/block shape, chunked, written to a local Lance dataset, and embedded
with a pinned local model; recall fuses vector + BM25 search, and reranks the pool with a cross-encoder.
Integrations convert each agent's transcripts into the shared [turns format](docs/funes-jsonl.md).
Adding an agent means publishing an [integration](CONTRIBUTING.md#writing-an-integration) of your
own; the indexing and query pipeline already reads that format.

`funes` shapes its output for agents, not people — so to put a question to a memory yourself, borrow
an agent: `funes ask` recalls from the memory and answers grounded in what it finds, installing
nothing. `funes recall` prints the raw ranked passages behind an answer, and `funes get` reassembles
any cited turn in full.

- [docs/index.md](docs/index.md) — sources, progress, and incremental indexing.
- [docs/recall.md](docs/recall.md) — retrieval, drill-down with `get`, and reading a shared memory.
- [docs/sessions.md](docs/sessions.md) — browsing a memory by session: `sessions`, `sketch`, `scan`.
- [docs/ask.md](docs/ask.md) — borrow an agent for a grounded answer, nothing installed.

## Building from source

See [docs/installation.md](docs/installation.md#building-from-source).

## Notes

- **Each memory names its embedding model**, and funes embeds a query with the model of the memory
  it searches. A memory holds one model's vectors: funes indexes into it with that model, and refuses
  to push another model's vectors into it. To change it, rebuild from the transcripts (the memory is a disposable derived
  artifact — the raw text is retained in every row). This is separate from the model you *reason*
  with, which is free to change.
- **Subagent transcripts** (`.../subagents/agent-*.jsonl`) are indexed too.

## Why funes

> *"To think is to forget differences, generalize, make abstractions."*
> — Jorge Luis Borges, *Funes the Memorious*

Why `funes` is built the way it is — and how it compares to other memory tools — is documented in
[docs/RATIONALE.md](docs/RATIONALE.md).

## License

`funes` is licensed under the [Apache License 2.0](LICENSE).
