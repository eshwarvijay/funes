//! `push`: publish the local memory's not-yet-remote chunks into a remote memory on the HF Hub.
//!
//! Streamed, never a full mirror. "What's already there" is the memory's own chunk ids, so the
//! delta is `embedded_local_ids − remote_ids`. `push` is orchestration:
//! it computes the delta, redacts the secrets in the rows it ships (holding back the blocks it
//! can't redact in place, which wait for `funes scrub`), and drives the HF write operations in
//! [`crate::memory::remote`], which own the atomic, parent-commit-guarded commits.
//!
//! - **First publish:** build the dataset locally (data + FTS/IVF indexes) and upload every file in
//!   one commit.
//! - **Append:** [`remote::append`] lands the new fragment + manifest + transaction in one
//!   guarded `create_commit`, retried against a fresh head if a concurrent push moved it. The new
//!   rows are left unindexed (a query still finds them by brute force).
//! - **Compaction:** separate commits ([`remote::compact`]), kept off the data commit so the
//!   data commit stays small. `push` runs it after the data commit when the unindexed backlog
//!   crosses [`COMPACT_THRESHOLD`] or the remote has no text index (best-effort: a head-moved
//!   conflict is a warning, the next push retries), or eagerly with `--compact` (retried until it
//!   lands).
//!
//! What a push ships is the embedded chunks the remote doesn't hold, optionally restricted to the
//! sessions named with `--sessions`. Rows awaiting embedding stay local until a later push.

use super::compact;
use crate::config::{self, Config};
use crate::inference::{self, embed_batched, EmbeddingModel};
use crate::memory::card::{self, CardAction, CardCtx};
use crate::memory::dataset::{self, RecordBatch};
use crate::memory::lock;
use crate::memory::receipt;
use crate::memory::remote::{self, Appended, Compacted, FirstPublished};
use crate::memory::{self, Memory, MemoryState, Reachability, RemoteBackend};
use crate::repo_map::RepoMap;
use crate::ui::prompt::confirm;
use crate::{chunk, scan, ui};
use anyhow::{anyhow, bail, Result};
use bytes::Bytes;
use chrono::Utc;
use lance::Dataset;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::IsTerminal;
use std::time::Duration;
use uuid::Uuid;

/// Compact the remote once this many appended rows are sitting unindexed (answered by a
/// brute-force scan until folded in). Bounds per-query cost, not push count, and is stateless —
/// [`remote::append`] reads it off the manifest. Nonzero so tiny per-push deltas don't pile up
/// between compactions.
const COMPACT_THRESHOLD: u64 = 500;

/// This host's session-level push coverage for one remote. A session is fully pushed only when
/// every chunk it currently has is in the local receipt, so a session that later grows returns to
/// `pending` until its new chunks are pushed.
pub(crate) struct PushCoverage {
    pub total: usize,
    pub pending: usize,
    pub held: Option<Skipped>,
}

fn push_coverage(by_session: &HashMap<String, Vec<String>>, pushed_ids: &HashSet<String>) -> PushCoverage {
    let complete = by_session
        .values()
        .filter(|ids| ids.iter().all(|id| pushed_ids.contains(id)))
        .count();
    PushCoverage {
        total: by_session.len(),
        pending: by_session.len() - complete,
        held: None,
    }
}

pub(crate) async fn local_push_coverage(local: &Dataset, memory_uri: &str) -> Option<PushCoverage> {
    let repo_scope = Config::load().ok().and_then(|c| c.repo_for_remote(memory_uri));
    local_push_coverage_for(local, memory_uri, repo_scope.as_deref()).await
}

pub(crate) async fn local_push_coverage_for(
    local: &Dataset,
    memory_uri: &str,
    repo_scope: Option<&str>,
) -> Option<PushCoverage> {
    let pushed_ids = receipt::load(memory_uri)?;
    let repo_map = RepoMap::load().unwrap_or_default();
    let by_session = match repo_scope {
        Some(r) => dataset::ids_by_session_for_push_repo(local, r, &repo_map).await.ok()?,
        None => dataset::ids_by_session(local).await.ok()?,
    };
    let mut coverage = push_coverage(&by_session, &pushed_ids);
    if coverage.pending > 0 {
        let pending: HashSet<String> = by_session
            .values()
            .flatten()
            .filter(|id| !pushed_ids.contains(*id))
            .cloned()
            .collect();
        let quarantined = receipt::load_held(memory_uri).unwrap_or_default();
        let known_held = pending.iter().filter(|id| quarantined.contains(*id)).count();
        if known_held > 0 && known_held == pending.len() {
            coverage.held = Some(Skipped {
                rows: known_held,
                summary: "secrets".to_string(),
            });
        } else {
            coverage.held = held_among(local, &pending).await;
        }
    }
    Some(coverage)
}

/// What the secret gate would hold back of the `pending` rows, scanned exactly as a push would.
async fn held_among(local: &Dataset, pending: &HashSet<String>) -> Option<Skipped> {
    if pending.is_empty() {
        return None;
    }
    let rows = rows_with_ids(local, pending).await.ok()?;
    let held = gate(&rows).ok()?.held;
    (held.rows > 0).then_some(held)
}

/// Every embedded row of the local memory, whole — a publish ships each row as it stands.
async fn all_rows(local: &Dataset) -> Result<Vec<RecordBatch>> {
    dataset::scan_rows(local, &[], Some(dataset::EMBEDDED), None).await
}

/// The ids of the local chunks that carry a vector — the only ones a push may publish.
#[cfg(test)]
async fn embedded_ids(local: &Dataset) -> Result<HashSet<String>> {
    dataset::ids(local, Some(dataset::EMBEDDED)).await
}

/// Don't make this a scan filter. On a memory that hasn't been pushed in a while, that filter lists
/// every pending id. Lance copies the whole filter into every fragment before it reads a row. RAM
/// use climbs with both the size of the backlog and the number of fragments.
async fn rows_with_ids(local: &Dataset, ids: &HashSet<String>) -> Result<Vec<RecordBatch>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut selected = Vec::new();
    for batch in dataset::scan_rows_with_ids(local, &["id"], None).await? {
        let (chunk_ids, row_ids) = (dataset::strs(&batch, "id"), dataset::row_ids(&batch)?);
        let matching: Vec<u64> = (0..batch.num_rows())
            .filter(|&i| ids.contains(chunk_ids.get(i)))
            .map(|i| row_ids.get(i))
            .collect();
        if !matching.is_empty() {
            selected.push(dataset::take_rows(local, &matching, &[]).await?);
        }
    }
    Ok(selected)
}

/// The outcome of a [`run_push`]: the report to print, and `blocked` — true when the secret gate
/// held *everything* back so nothing was published. A caller (the CLI) can exit non-zero on
/// `blocked` so automation sees that secrets, not success, stopped the publish.
pub struct Pushed {
    pub report: String,
    pub blocked: bool,
}

/// A plain report (nothing blocked) — most return paths.
impl From<String> for Pushed {
    fn from(report: String) -> Self {
        Pushed { report, blocked: false }
    }
}

/// Why a target holds none of the chunks a push would publish, as far as the comparison can tell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Disjoint {
    /// `--sessions` named sessions the target lacks entirely.
    Selection { sessions: usize },
    /// `--repo` / `--current-repo` selected one repository whose chunks the target lacks.
    Repo { repo: String },
    /// The target has no rows yet.
    FirstPublish,
    /// The target has rows, none from this host.
    NewHost { remote_chunks: usize },
    /// The target has rows and held chunks from this host before, yet shares nothing with it now.
    Unexplained { remote_chunks: usize },
}

/// Optional scoping filters for [`run_scoped`] / [`run_push_scoped`].
#[derive(Debug, Clone, Default)]
pub struct PushScope {
    /// Restrict candidate chunks to this `owner/name` repository.
    pub repo: Option<String>,
    /// Resolve `repo` from the current working directory's git `origin` remote.
    pub current_repo: bool,
    /// Explicitly allow pushing chunks across all local repositories even when `[repo_remotes]`
    /// is configured in `$FUNES_HOME/config.toml`.
    pub all_repos: bool,
    /// Restrict candidate chunks to these session ids.
    pub sessions: Vec<String>,
    /// Allow publishing to a repository-scoped remote even when no author identity is configured.
    pub allow_anonymous: bool,
    /// Short-circuit locally via push receipt + `.held` quarantine before any network call;
    /// auto-confirm initial publishes to trusted `[repo_remotes]` while refusing
    /// [`Disjoint::Unexplained`].
    pub if_ahead: bool,
    /// Read-only inspection of local ahead/held chunks and remote reachability; writes nothing.
    pub check: bool,
    /// Optional reachability probe timeout override in milliseconds.
    pub probe_timeout_ms: Option<u64>,
}

impl PushScope {
    fn probe_timeout(&self) -> Duration {
        match self.probe_timeout_ms {
            Some(ms) => Duration::from_millis(ms),
            None if self.if_ahead || self.check => memory::IF_AHEAD_PROBE_TIMEOUT,
            None => memory::DEFAULT_PROBE_TIMEOUT,
        }
    }
}

/// How a push handles a target that holds none of the chunks it would publish.
pub enum Confirm {
    /// Proceed without asking (`--yes`, or a caller that has already established intent, e.g. tests).
    Yes,
    /// Ask before publishing. Called with the target label, the chunk count, and the [`Disjoint`] case.
    Ask(fn(&str, usize, Disjoint) -> bool),
    /// `--if-ahead` confirmation rules: always refuses [`Disjoint::Unexplained`]; allows initial
    /// publishes (`FirstPublish`, `NewHost`, `Repo`) when `yes` or `trusted_repo_remote` is true.
    IfAhead { yes: bool, trusted_repo_remote: bool },
}

impl Confirm {
    /// Whether the push may proceed to a share-nothing target.
    fn proceed(self, label: &str, chunks: usize, why: Disjoint) -> bool {
        match self {
            Confirm::Yes => true,
            Confirm::Ask(ask) => ask(label, chunks, why),
            Confirm::IfAhead {
                yes,
                trusted_repo_remote,
            } => match why {
                Disjoint::Unexplained { .. } => {
                    eprintln!("{}", disjoint_refusal(label, chunks, &why));
                    false
                }
                Disjoint::FirstPublish | Disjoint::NewHost { .. } | Disjoint::Repo { .. } => {
                    if yes || trusted_repo_remote {
                        true
                    } else {
                        prompt_new_memory(label, chunks, why)
                    }
                }
                Disjoint::Selection { .. } => {
                    if yes {
                        true
                    } else {
                        prompt_new_memory(label, chunks, why)
                    }
                }
            },
        }
    }
}

/// Whether a push must be confirmed first, and why: there are rows to publish and the remote holds
/// none of them. [`Disjoint::Unexplained`] (`known_host && remote_chunks > 0`) always precedes
/// [`Disjoint::Repo`] so a wiped or mispointed remote is never masked by `--repo` / `--current-repo`.
fn disjoint(
    publishable: usize,
    to_push: usize,
    sessions: usize,
    repo: Option<&str>,
    remote_chunks: usize,
    known_host: bool,
) -> Option<Disjoint> {
    if to_push == 0 || to_push != publishable {
        return None;
    }
    Some(if sessions > 0 {
        Disjoint::Selection { sessions }
    } else if known_host && remote_chunks > 0 {
        Disjoint::Unexplained { remote_chunks }
    } else if let Some(r) = repo {
        Disjoint::Repo { repo: r.to_string() }
    } else if remote_chunks == 0 {
        Disjoint::FirstPublish
    } else {
        Disjoint::NewHost { remote_chunks }
    })
}

/// The chunk ids of exactly `sessions`, from a memory's rows grouped as `by_session`. Every named
/// session must be in the memory: a mistyped id would otherwise publish a subset silently, and a
/// publication is not a place to guess.
#[cfg(test)]
fn named_ids(by_session: &HashMap<String, Vec<String>>, sessions: &[String]) -> Result<HashSet<String>> {
    let unknown: Vec<&str> = sessions
        .iter()
        .filter(|s| !by_session.contains_key(*s))
        .map(String::as_str)
        .collect();
    if !unknown.is_empty() {
        bail!(
            "not in your local memory: {} — `funes sessions` lists what is",
            unknown.join(", ")
        );
    }
    Ok(sessions.iter().flat_map(|s| by_session[s].iter().cloned()).collect())
}

/// `funes push`: publish to the memory `spec` names (or the remote mapped in `[repo_remotes]`
/// when `spec` is omitted and `--repo` / `--current-repo` is set). Unless `yes` (or `--if-ahead`
/// on an initial publish to a trusted `[repo_remotes]` target), a memory that holds none of the
/// chunks to publish is confirmed at a terminal first, and refused off one.
pub async fn run_scoped(spec: Option<&str>, compact: bool, yes: bool, mut scope: PushScope) -> Result<Pushed> {
    let cfg = Config::load()?;
    if scope.current_repo {
        if scope.repo.is_some() {
            bail!("pass either `--repo` or `--current-repo`, not both");
        }
        let cwd = std::env::current_dir()?;
        let cwd_str = cwd.to_string_lossy();
        let detected = crate::traces::repo::origin_of_cwd(&cwd_str).ok_or_else(|| {
            anyhow!(
                "`--current-repo` requires running inside a git checkout with an `origin` remote \
                 (or a single unambiguous remote)"
            )
        })?;
        scope.repo = Some(detected);
    }
    if let Some(r) = &scope.repo {
        crate::traces::repo::validate_repo(r)?;
    }

    if scope.check {
        return run_check_scoped(&cfg, spec, &scope).await;
    }

    let (resolved_spec, trusted_repo_remote) = match spec.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => {
            let parsed_label = Memory::parse(s).label();
            let trusted = scope
                .repo
                .as_deref()
                .and_then(|r| cfg.resolve_repo_remote(r))
                .is_some_and(|u| u == parsed_label);
            (s.to_string(), trusted)
        }
        None => {
            let repo = scope.repo.as_deref().ok_or_else(|| {
                anyhow!(
                    "missing push target MEMORY — pass a remote URI/alias, or pass `--current-repo` / \
                     `--repo <owner/name>` with `[repo_remotes]` configured in ~/.funes/config.toml"
                )
            })?;
            let cwd = std::env::current_dir()?;
            if scope.if_ahead {
                // `--if-ahead` never prompts interactively on a terminal (T2/T3) and validates any
                // checked-in `.funes.toml` in the active checkout before proceeding.
                let cwd_str = cwd.to_string_lossy();
                let same_checkout =
                    crate::traces::repo::origin_of_cwd(&cwd_str).is_some_and(|orig| orig.eq_ignore_ascii_case(repo));
                if same_checkout {
                    let _ = config::discover_repo_config(&cwd)?;
                }
                let uri = cfg.resolve_repo_remote(repo).ok_or_else(|| {
                    anyhow!(
                        "repository {repo:?} has no trusted `[repo_remotes]` entry in ~/.funes/config.toml — \
                         run `funes config trust-repo` or `funes config set-repo {repo} <uri>` first"
                    )
                })?;
                (uri, true)
            } else {
                let uri = super::config::resolve_or_trust_repo_remote(&cfg, repo, &cwd)?;
                (uri, true)
            }
        }
    };

    let confirm = if scope.if_ahead {
        Confirm::IfAhead {
            yes,
            trusted_repo_remote,
        }
    } else if yes {
        Confirm::Yes
    } else {
        Confirm::Ask(prompt_new_memory)
    };
    run_push_scoped(Memory::parse(&resolved_spec), compact, confirm, scope)
        .await
        .map_err(|e| {
            if remote::is_read_only(&e) {
                read_only_error(&resolved_spec)
            } else {
                e
            }
        })
}

async fn run_check_scoped(cfg: &Config, spec: Option<&str>, scope: &PushScope) -> Result<Pushed> {
    let repo_label = scope.repo.as_deref().unwrap_or("-");
    let cwd = std::env::current_dir().ok();

    let (target_uri, pre_conn): (Option<String>, Option<&'static str>) =
        match spec.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => match Memory::parse(s) {
                Memory::Remote { uri } => (Some(uri), None),
                Memory::Local { .. } => {
                    bail!(
                        "push target must be a remote memory (`gs://…`, `hf://…`, `<org>/<repo>`, or a \
                         configured `[remotes]` alias)"
                    )
                }
            },
            None => {
                let repo = scope.repo.as_deref().ok_or_else(|| {
                    anyhow!(
                        "missing push target MEMORY — pass a remote URI/alias, or pass `--current-repo` / \
                         `--repo <owner/name>`"
                    )
                })?;
                let same_checkout = cwd
                    .as_deref()
                    .and_then(|d| crate::traces::repo::origin_of_cwd(&d.to_string_lossy()))
                    .is_some_and(|orig| orig.eq_ignore_ascii_case(repo));
                let repo_toml = if same_checkout {
                    cwd.as_deref().map(config::discover_repo_config).transpose()?.flatten()
                } else {
                    None
                };
                match cfg.resolve_repo_remote(repo) {
                    Some(uri) => (Some(uri), None),
                    None if repo_toml.is_some() => (None, Some("untrusted")),
                    None => (None, Some("unconfigured")),
                }
            }
        };

    let publishable = match Memory::local().state().await? {
        MemoryState::Ready(local) => {
            let repo_map = RepoMap::load().unwrap_or_default();
            dataset::embedded_ids_for_scope(&local, scope.repo.as_deref(), &scope.sessions, &repo_map).await?
        }
        _ => HashSet::new(),
    };

    let (ahead, held, receipt_known, conn) = match (&target_uri, pre_conn) {
        (None, Some(status)) => (publishable.len(), 0usize, false, status),
        (Some(uri), _) => {
            let pushed = receipt::load(uri);
            let receipt_known = pushed.as_ref().is_some_and(|s| !s.is_empty());
            let pushed_ids = pushed.unwrap_or_default();
            let held_ids = receipt::load_held(uri).unwrap_or_default();
            let ahead = publishable
                .iter()
                .filter(|id| !pushed_ids.contains(*id) && !held_ids.contains(*id))
                .count();
            let held = publishable
                .iter()
                .filter(|id| !pushed_ids.contains(*id) && held_ids.contains(*id))
                .count();
            let status = match memory::remote_reachability_with_timeout(uri, scope.probe_timeout()).await {
                Reachability::Ok => "ok",
                Reachability::Offline => "offline",
                Reachability::Unauthorized => "unauthorized",
                Reachability::Missing => "missing",
            };
            (ahead, held, receipt_known, status)
        }
        (None, None) => (publishable.len(), 0usize, false, "unconfigured"),
    };

    let target_display = target_uri.as_deref().unwrap_or("-");
    Ok(format!(
        "target: {target_display}\nrepo: {repo_label}\nahead_chunks: {ahead}\nheld_chunks: {held}\nreceipt_known: {receipt_known}\nconnection: {conn}\n"
    )
    .into())
}

/// Backward-compatible entry point for callers naming a memory and optional session ids.
pub async fn run(spec: &str, compact: bool, yes: bool, sessions: &[String]) -> Result<Pushed> {
    run_scoped(
        Some(spec),
        compact,
        yes,
        PushScope {
            sessions: sessions.to_vec(),
            ..Default::default()
        },
    )
    .await
}

/// The error for credentials the remote lets read `label` but not write to.
pub(crate) fn read_only_error(label: &str) -> anyhow::Error {
    match Memory::parse(label).remote_backend() {
        Some(RemoteBackend::Gcs) => anyhow!(
            "{label} is read-only for your GCP credentials — recall can read it, but publishing \
             needs write access (`roles/storage.objectUser`)"
        ),
        _ => anyhow!(
            "{label} is read-only for your token — recall can read it, but publishing needs write \
             access (check your HF token)"
        ),
    }
}

/// The push confirmation for a target holding none of the chunks to publish. Fails closed (returns
/// false) off a terminal, so an unattended push can't silently publish to the wrong memory — there it
/// must be re-run with `--yes`.
pub(crate) fn prompt_new_memory(label: &str, chunks: usize, why: Disjoint) -> bool {
    if !std::io::stdin().is_terminal() {
        eprintln!("{}", disjoint_refusal(label, chunks, &why));
        return false;
    }
    confirm(&disjoint_prompt(label, chunks, &why), false)
}

/// What the push found about the target and the chunks to publish, in the words of that case.
fn disjoint_finding(label: &str, chunks: usize, why: &Disjoint) -> String {
    match why {
        Disjoint::Selection { sessions } => {
            format!("{label} holds none of the {chunks} chunk(s) of the {sessions} named session(s)")
        }
        Disjoint::Repo { repo } => {
            format!("{label} holds none of the {chunks} chunk(s) for repository {repo}")
        }
        Disjoint::FirstPublish => {
            format!("{label} is empty, so these {chunks} chunk(s) would be its first publish")
        }
        Disjoint::NewHost { remote_chunks } => {
            format!("{label} holds {remote_chunks} chunk(s), none from this host: a new host of yours")
        }
        Disjoint::Unexplained { remote_chunks } => format!(
            "{label} holds {remote_chunks} chunk(s) and none of the {chunks} to publish, although it held \
             chunks from this host before: check that it is the right memory"
        ),
    }
}

/// The question put to the user at a terminal: the finding, then a question that fits it.
fn disjoint_prompt(label: &str, chunks: usize, why: &Disjoint) -> String {
    let question = match why {
        Disjoint::Selection { .. } | Disjoint::Repo { .. } => "Publish them?",
        Disjoint::FirstPublish => "Publish?",
        Disjoint::NewHost { .. } | Disjoint::Unexplained { .. } => "Publish anyway?",
    };
    format!("{}. {question} [y/N] ", disjoint_finding(label, chunks, why))
}

/// The refusal off a terminal, where no question can be asked.
fn disjoint_refusal(label: &str, chunks: usize, why: &Disjoint) -> String {
    format!(
        "refusing to push: {}. Re-run with `--yes` to confirm.",
        disjoint_finding(label, chunks, why)
    )
}

/// Publish the local memory's new embedded chunks to `target` (a remote memory on the HF Hub). With
/// `compact`, compact the remote after the data commit (retrying until it goes through) even if
/// the unindexed backlog is below [`COMPACT_THRESHOLD`]. With no new chunks pending, it only
/// compacts, or gives a remote with no dataset yet the local memory's embedding model. `confirm`
/// gates a publish to a memory holding none of the chunks to publish.
///
/// `sessions`, when non-empty, restricts candidates to those sessions' embedded chunks.
/// Empty publishes all embedded chunks the local memory holds that the remote does not.
pub async fn run_push(target: Memory, compact: bool, confirm: Confirm, sessions: &[String]) -> Result<Pushed> {
    run_push_scoped(
        target,
        compact,
        confirm,
        PushScope {
            sessions: sessions.to_vec(),
            ..Default::default()
        },
    )
    .await
}

/// Publish the local memory's new embedded chunks to `target`, optionally scoped by `scope`
/// (`--repo`, `--sessions`, `--all-repos`).
pub async fn run_push_scoped(target: Memory, compact: bool, confirm: Confirm, scope: PushScope) -> Result<Pushed> {
    let sessions = &scope.sessions;
    let repo_filter = scope.repo.as_deref();
    if let Some(r) = repo_filter {
        crate::traces::repo::validate_repo(r)?;
    }

    let uri = match &target {
        Memory::Remote { uri } => uri.clone(),
        Memory::Local { .. } => {
            bail!(
                "push target must be a remote memory (`gs://…`, `hf://…`, `<org>/<repo>`, or a \
                 configured `[remotes]` alias) — it publishes your local index to the remote"
            )
        }
    };

    let cfg = Config::load()?;
    // Fail-closed cross-repo guard: if this remote is mapped to one repository in `[repo_remotes]`,
    // refuse an unfiltered push — or a mismatched `--repo` — unless explicitly opted in via `--all-repos`.
    if let Some(mapped_repo) = cfg.repo_for_remote(&uri) {
        if repo_filter.is_none() && sessions.is_empty() && !scope.all_repos {
            bail!(
                "refusing unfiltered push to repo-scoped remote {} (mapped to {mapped_repo} in \
                 `[repo_remotes]`) — pass `--repo {mapped_repo}`, `--current-repo`, `--sessions`, \
                 or `--all-repos`",
                target.label()
            );
        }
        if let Some(r) = repo_filter {
            if !mapped_repo.eq_ignore_ascii_case(r) && !scope.all_repos {
                bail!(
                    "refusing push for repository {r} to remote {} (mapped to {mapped_repo} in \
                     `[repo_remotes]`) — target {r}'s own remote or pass `--all-repos`",
                    target.label()
                );
            }
        }
    }

    // A push's delta is only valid against the head it read, so a concurrent one republishes those rows.
    let Some(_push_lock) = lock::try_lock_regular_file_no_follow(&receipt::push_lock_path(&uri))? else {
        return Ok(format!(
            "{}: another push to this memory is in flight — skipped\n",
            target.label()
        )
        .into());
    };

    let probe_timeout = scope.probe_timeout();
    let cwd = std::env::current_dir().ok();
    let author = crate::config::resolve_author(&cfg, cwd.as_deref())?;
    let repo_map = RepoMap::load().unwrap_or_default();

    // Fast pre-network local receipt + `.held` check (`--if-ahead`): opens local Lance once and
    // exits in <35ms with 0 network calls and 0 TruffleHog spawns whenever all scoped embedded
    // chunks are already accounted for within the 30-minute `.verified` TTL.
    let mut preopened_local: Option<(Dataset, HashSet<String>)> = None;
    let mut preopened_remote: Option<Option<Dataset>> = None;

    if scope.if_ahead && !compact {
        let local_ds = match Memory::local().state().await? {
            MemoryState::Ready(ds) => ds,
            _ => {
                return Ok(format!(
                    "{}: nothing indexed on this machine yet — nothing to publish\n",
                    target.label()
                )
                .into());
            }
        };
        enforce_unfiltered_repo_guard(
            &cfg,
            &local_ds,
            &uri,
            &target,
            repo_filter,
            sessions,
            scope.all_repos,
            &repo_map,
        )
        .await?;

        let publishable = dataset::embedded_ids_for_scope(&local_ds, repo_filter, sessions, &repo_map).await?;
        if publishable.is_empty() {
            return Ok(format!("{}: already up to date (0 local chunks)\n", target.label()).into());
        }

        let pushed_ids = receipt::load(&uri).unwrap_or_default();
        let held_ids = receipt::load_held(&uri).unwrap_or_default();
        let unpushed: Vec<&String> = publishable.iter().filter(|id| !pushed_ids.contains(*id)).collect();
        let unaccounted = unpushed.iter().filter(|id| !held_ids.contains(**id)).count();

        if unaccounted == 0 {
            if unpushed.len() == publishable.len() && !unpushed.is_empty() {
                return Ok(Pushed {
                    report: format!(
                        "{}: nothing published — held back {} row(s) with secrets (quarantined); run `funes scrub`, then push again\n",
                        target.label(),
                        unpushed.len()
                    ),
                    blocked: true,
                });
            }
            let prev_verified = receipt::load_verified(&uri);
            if prev_verified.is_some_and(|v| v.is_fresh()) {
                let held_note = if unpushed.is_empty() {
                    String::new()
                } else {
                    format!(
                        "⚠ held back {} row(s) containing secrets (quarantined) — run `funes scrub` to redact them, then push again\n",
                        unpushed.len()
                    )
                };
                return Ok(format!("{}: already up to date (local receipt)\n{held_note}", target.label()).into());
            }

            // 30m TTL expired (or no `.verified` stamp yet): inspect remote manifest once (0 fragment scans).
            let state = target.state_with_timeout(probe_timeout).await.map_err(|e| {
                e.context(format!(
                    "{} exists but can't be read — refusing to treat it as empty",
                    target.label()
                ))
            })?;
            match state {
                MemoryState::Offline => return Err(target.offline_error()),
                MemoryState::Missing => return Err(target.missing_error()),
                MemoryState::Unauthorized => return Err(target.unauthorized_error()),
                MemoryState::Empty => {
                    // Remote was wiped to empty since our receipt was recorded: clear stale local
                    // receipt/verified stamps and proceed to re-publish.
                    receipt::clear(&uri)?;
                    receipt::clear_verified(&uri)?;
                    preopened_remote = Some(None);
                }
                MemoryState::Ready(remote_ds) => {
                    same_model(&local_ds, &remote_ds, &target.label())?;
                    let (ver, rows) = dataset::version_and_rows(&remote_ds).await?;
                    let wiped_or_rolled_back = rows == 0
                        || prev_verified.is_some_and(|prev| ver < prev.remote_version || rows < prev.row_count);
                    if !wiped_or_rolled_back && prev_verified.is_some() {
                        receipt::record_verified(&uri, ver, rows)?;
                        let held_note = if unpushed.is_empty() {
                            String::new()
                        } else {
                            format!(
                                "⚠ held back {} row(s) containing secrets (quarantined) — run `funes scrub` to redact them, then push again\n",
                                unpushed.len()
                            )
                        };
                        return Ok(
                            format!("{}: already up to date (verified v{ver})\n{held_note}", target.label()).into(),
                        );
                    }
                    preopened_remote = Some(Some(remote_ds));
                }
            }
        }
        preopened_local = Some((local_ds, publishable));
    }

    // 1. What the remote *is*, and what's on it — asked before any local build or scan on regular
    // runs so an unreachable or missing remote fails fast. An unreadable dataset (a `check_compat`
    // rejection included) is a hard error, never "empty": treating it as a first publish would
    // commit a fresh dataset's files into a repo that already holds one.
    let remote = match preopened_remote {
        Some(already) => already,
        None => {
            let state = target.state_with_timeout(probe_timeout).await.map_err(|e| {
                e.context(format!(
                    "{} exists but can't be read — refusing to treat it as empty",
                    target.label()
                ))
            })?;
            match state {
                MemoryState::Offline => return Err(target.offline_error()),
                MemoryState::Missing => return Err(target.missing_error()),
                MemoryState::Unauthorized => return Err(target.unauthorized_error()),
                MemoryState::Empty => None,
                MemoryState::Ready(ds) => Some(ds),
            }
        }
    };

    let (local, precomputed_publishable) = match preopened_local {
        Some((ds, pub_ids)) => (Some(ds), Some(pub_ids)),
        None => {
            let ds = match Memory::local().state().await? {
                MemoryState::Ready(ds) => Some(ds),
                MemoryState::Empty if remote.is_none() => Memory::local().dataset().await?,
                _ => None,
            };
            (ds, None)
        }
    };
    let Some(local) = local else {
        return Ok(format!(
            "{}: nothing indexed on this machine yet — nothing to publish\n",
            target.label()
        )
        .into());
    };
    if let Some(ds) = &remote {
        same_model(&local, ds, &target.label())?;
    }

    if precomputed_publishable.is_none() {
        enforce_unfiltered_repo_guard(
            &cfg,
            &local,
            &uri,
            &target,
            repo_filter,
            sessions,
            scope.all_repos,
            &repo_map,
        )
        .await?;
    }

    eprintln!("comparing local and remote indexes…");
    let (remote_ids, remote_ver, remote_rows) = match &remote {
        Some(ds) => {
            let (ver, rows) = dataset::version_and_rows(ds).await?;
            (dataset::ids(ds, None).await?, ver, rows)
        }
        None => (HashSet::new(), 0, 0),
    };
    let first_publish = remote.is_none();

    // 2. The local side: single-pass embedded IDs scoped to `--repo` (with authoritative-`origin`
    // disambiguation on multi-remote rows) and/or `--sessions`.
    if !sessions.is_empty() {
        eprintln!("publishing {} named session(s)", sessions.len());
    }
    if let Some(repo) = repo_filter {
        eprintln!("filtering local chunks to repository {repo}");
    }
    let publishable = match precomputed_publishable {
        Some(ids) => ids,
        None => dataset::embedded_ids_for_scope(&local, repo_filter, sessions, &repo_map).await?,
    };
    let to_push: HashSet<String> = publishable.difference(&remote_ids).cloned().collect();

    // Read before any receipt write below. On repo-scoped pushes to a shared remote, `known_host`
    // triggers `Unexplained` when either (a) the remote lost ALL previously recorded chunks from
    // this host (`prev.is_disjoint(&remote_ids)`), OR (b) this host previously pushed chunks of
    // this repository (`!publishable.is_disjoint(prev)`) that vanished from the remote.
    let prev_receipt = receipt::load(&uri).filter(|s| !s.is_empty());
    let known_host = prev_receipt.as_ref().is_some_and(|pushed| match repo_filter {
        None => true,
        Some(_) => pushed.is_disjoint(&remote_ids) || !publishable.is_disjoint(pushed),
    });

    let sync_local_receipt_with_remote = || -> Result<()> {
        if remote.is_some() {
            let rolled_back = receipt::load_verified(&uri)
                .is_some_and(|prev| remote_ver < prev.remote_version || remote_rows < prev.row_count);
            if rolled_back {
                if let Some(prev) = &prev_receipt {
                    let surviving: Vec<&String> = prev.intersection(&remote_ids).collect();
                    receipt::replace(&uri, surviving)?;
                }
            }
            receipt::record(&uri, publishable.intersection(&remote_ids))?;
        }
        Ok(())
    };

    // Nothing to push => every publishable chunk is already on `remote_ids`, so `disjoint` cannot
    // apply; refresh the local receipt + `.verified` stamp and finish (unless first publish or compact).
    if to_push.is_empty() && !first_publish && !compact {
        sync_local_receipt_with_remote()?;
        receipt::record_verified(&uri, remote_ver, remote_rows)?;
        return Ok(format!("{}: already up to date ({} chunks)\n", target.label(), remote_ids.len()).into());
    }

    let is_repo_scoped = repo_filter.is_some() || cfg.repo_for_remote(&uri).is_some();
    if !to_push.is_empty() && is_repo_scoped && !scope.allow_anonymous && author.is_none() {
        bail!(
            "cannot resolve author identity for repository-scoped push to {} — set `FUNES_AUTHOR`, \
             run `funes config set-author <email>`, configure `git config user.email`, or pass \
             `--allow-anonymous`",
            target.label()
        );
    }

    // 2. The write handle. Resolved before the confirmation, so a bad URI or a missing token fails
    // before we prompt for one.
    let w = remote::writable(&uri)?;

    // Ask/check confirmation BEFORE mutating the local receipt so an aborted push (such as
    // `Disjoint::Unexplained` on a rolled-back or repointed remote) never erases `known_host`
    // before the next retry.
    if let Some(why) = disjoint(
        publishable.len(),
        to_push.len(),
        sessions.len(),
        repo_filter,
        remote_ids.len(),
        known_host,
    ) {
        if !confirm.proceed(&target.label(), to_push.len(), why) {
            bail!("push aborted");
        }
    }

    sync_local_receipt_with_remote()?;

    // 3. Forced compaction with no new data: just compact the remote and stop.
    if to_push.is_empty() && !first_publish {
        eprintln!("compacting the remote…");
        let note = compact::compact_remote(&w, "funes push: compact").await?;
        return Ok(format!("{}: up to date ({} chunks)\n{note}", target.label(), remote_ids.len()).into());
    }

    // 4. Rows, then redact the secrets they hold.
    let model = dataset::embedding_model(&local)?;
    // Only an unfiltered first publish ships the whole memory; any `--sessions` or `--repo`
    // selection MUST take strictly `to_push` so unrelated repos never leak into a new remote.
    let batches = if first_publish && sessions.is_empty() && repo_filter.is_none() {
        all_rows(&local).await?
    } else {
        rows_with_ids(&local, &to_push).await?
    };

    // Redact the secrets the rows hold, and hold back the blocks that can't be redacted in place
    // rather than block the whole push: `funes scrub` redacts or drops them in the local memory,
    // and the next push ships what it leaves.
    let n_scanning: usize = batches.iter().map(|b| b.num_rows()).sum();
    eprintln!("scanning {n_scanning} chunk(s) for secrets…");
    let gated = gate(&batches)?;
    let batches = gated_rows(batches, &gated, model, |texts| {
        eprintln!("re-embedding {} redacted chunk(s)…", texts.len());
        let mut embedder = inference::embedder(model)?;
        embed_batched(embedder.as_mut(), texts, |_| {})
    })?;
    let Gated {
        held,
        held_ids,
        redacted,
        ..
    } = gated;
    if !held_ids.is_empty() {
        receipt::record_held(&uri, &held_ids)?;
    }
    let n_chunks: usize = batches.iter().map(|b| b.num_rows()).sum();
    if n_chunks == 0 && held.rows > 0 {
        // Everything was held back: nothing reached the Hub. Mark `blocked` so the CLI exits non-zero
        // — automation must not read this as a successful publish.
        return Ok(Pushed {
            report: format!(
                "{}: nothing published — held back {} row(s) with secrets ({}); run `funes scrub`, then push again\n",
                target.label(),
                held.rows,
                held.summary
            ),
            blocked: true,
        });
    }
    let batches = dataset::stamp_pushed_by(model, batches, author.as_deref())?;
    let pushed_ids = dataset::ids_in(&batches);

    // The dataset card rides the data commit on HF Hub repos (root stores only). GCS buckets do
    // not render Hugging Face dataset cards, so nothing extra is written there.
    let (card_body, card_note) = if let Some(hf) = w.hf().filter(|hf| hf.prefix.is_empty()) {
        let date = Utc::now().format("%Y-%m-%d").to_string();
        let ctx = CardCtx {
            repo: &hf.repo_id,
            chunks: remote_ids.len() as u64 + n_chunks as u64,
            embedding_model: model.id(),
            date: &date,
        };
        card_file(remote::fetch_readme(&hf.repo, &hf.rev).await, &ctx)
    } else {
        (None, String::new())
    };

    let mut batches = batches;
    let mut n_chunks = n_chunks;
    let mut remote_row_base = remote_rows;
    let mut remote_ver_base = remote_ver;
    let message = format!("funes push: +{n_chunks} chunks");
    // The dataset card rides the same commit as the data, on a first publish or an append.
    let extra: BTreeMap<String, Bytes> = card_body
        .map(|body| BTreeMap::from([("README.md".to_string(), Bytes::from(body))]))
        .unwrap_or_default();

    // 5. First publish: build/write the dataset (data + indexes) and publish it; the card rides
    // along on HF Hub. If another teammate raced us onto the empty remote (`FirstPublished::Conflict`),
    // refresh `remote_ids`, deduplicate, and fall right into step 6 (`append_to`).
    if first_publish {
        eprintln!("building the dataset to publish…");
        match remote::first_publish_to(&w, batches.clone(), model, message.clone(), &extra, ui::index_progress).await? {
            FirstPublished::Committed(None) => {
                return Ok(format!("{}: nothing new to upload\n", target.label()).into());
            }
            FirstPublished::Committed(Some(oid)) => {
                receipt::record(&uri, &pushed_ids)?;
                receipt::remove_held(&uri, &pushed_ids)?;
                let ver = oid.strip_prefix('v').and_then(|s| s.parse().ok()).unwrap_or(1);
                receipt::record_verified(&uri, ver, n_chunks as u64)?;
                let pushed = match n_chunks {
                    0 => format!("created with {}, no chunks yet", model.id()),
                    n => format!("pushed {n} chunks"),
                };
                return Ok(format!(
                    "{}: {pushed} (commit {oid})\n{card_note}{}{}",
                    target.label(),
                    redacted.note(),
                    held.warning()
                )
                .into());
            }
            FirstPublished::Conflict => match target.state_with_timeout(probe_timeout).await {
                Ok(MemoryState::Ready(fresh)) => {
                    same_model(&local, &fresh, &target.label())?;
                    let (ver, rows) = dataset::version_and_rows(&fresh).await?;
                    let fresh_ids = dataset::ids(&fresh, None).await?;
                    remote_ver_base = ver;
                    remote_row_base = rows;
                    batches = dataset::filter_out_ids(batches, &fresh_ids)?;
                    n_chunks = batches.iter().map(|b| b.num_rows()).sum();
                    if n_chunks == 0 {
                        receipt::record(&uri, &pushed_ids)?;
                        receipt::remove_held(&uri, &pushed_ids)?;
                        receipt::record_verified(&uri, ver, remote_row_base)?;
                        return Ok(format!(
                            "{}: already up to date ({} chunks)\n{}{}",
                            target.label(),
                            fresh_ids.len(),
                            redacted.note(),
                            held.warning()
                        )
                        .into());
                    }
                }
                Ok(_) => {
                    bail!(
                        "remote {} became unavailable while recovering from concurrent initial publish — re-run push",
                        target.label()
                    );
                }
                Err(e) => {
                    return Err(e.context(format!(
                        "refreshing {} after concurrent initial publish conflict",
                        target.label()
                    )));
                }
            },
        }
    }

    // 6. Append the data and commit it, retrying against a fresh head with jittered backoff if a
    // concurrent push moved it. On conflict, refresh remote ids and drop any rows another teammate
    // already committed so retries never create duplicate chunk ids.
    let mut pending_batches = batches;
    let mut pending_chunks = n_chunks;
    let mut pending_message = format!("funes push: +{pending_chunks} chunks");
    eprintln!("uploading {pending_chunks} chunk(s) to {}…", target.label());
    let mut attempts = 0u32;
    let (oid, unindexed, text_indexed) = loop {
        let attempt = remote::append_to(&w, pending_batches.clone(), model, pending_message.clone(), &extra).await?;
        match attempt {
            Appended::Committed {
                oid,
                unindexed,
                text_indexed,
            } => break (oid, unindexed, text_indexed),
            Appended::Conflict => {
                attempts += 1;
                if attempts > remote::MAX_COMMIT_RETRIES {
                    bail!(
                        "data commit kept conflicting after {} retries; re-run push",
                        remote::MAX_COMMIT_RETRIES
                    );
                }
                tokio::time::sleep(conflict_backoff_delay(attempts)).await;
                match target.state_with_timeout(probe_timeout).await {
                    Ok(MemoryState::Ready(fresh)) => {
                        let (ver, rows) = dataset::version_and_rows(&fresh).await?;
                        let fresh_ids = dataset::ids(&fresh, None).await?;
                        remote_ver_base = ver;
                        remote_row_base = rows;
                        pending_batches = dataset::filter_out_ids(pending_batches, &fresh_ids)?;
                        pending_chunks = pending_batches.iter().map(|b| b.num_rows()).sum();
                        if pending_chunks == 0 {
                            receipt::record(&uri, &pushed_ids)?;
                            receipt::remove_held(&uri, &pushed_ids)?;
                            receipt::record_verified(&uri, ver, remote_row_base)?;
                            return Ok(format!(
                                "{}: already up to date ({} chunks)\n{}{}",
                                target.label(),
                                fresh_ids.len(),
                                redacted.note(),
                                held.warning()
                            )
                            .into());
                        }
                        pending_message = format!("funes push: +{pending_chunks} chunks");
                    }
                    Ok(_) => {
                        bail!(
                            "remote {} became unavailable while refreshing ids after commit conflict; \
                             refusing to retry without deduplicating — re-run push",
                            target.label()
                        );
                    }
                    Err(e) => {
                        return Err(e.context(format!(
                            "refreshing {} after commit conflict; refusing to retry without deduplicating",
                            target.label()
                        )));
                    }
                }
            }
        }
    };
    receipt::record(&uri, &pushed_ids)?;
    receipt::remove_held(&uri, &pushed_ids)?;
    let committed_ver = oid
        .strip_prefix('v')
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| remote_ver_base.saturating_add(1));
    receipt::record_verified(&uri, committed_ver, remote_row_base + pending_chunks as u64)?;
    let mut out = format!("{}: pushed {pending_chunks} chunks (commit {oid})\n", target.label());
    out.push_str(&card_note);

    // 7. Compact in separate commits: forced (retried until it lands), or best-effort (one shot,
    // warn on a conflict — the next push retries) past the threshold or when the remote has no text
    // index, which recall cannot do without.
    if compact {
        eprintln!("compacting the remote…");
        out.push_str(&compact::compact_remote(&w, "funes push: compact").await?);
    } else if unindexed >= COMPACT_THRESHOLD || !text_indexed {
        eprintln!("compacting the remote…");
        out.push_str(&compact_auto(&w).await);
    }
    out.push_str(&redacted.note());
    out.push_str(&held.warning());
    Ok(out.into())
}

/// What a push does about the dataset card, from the remote README fetch (`Err` = unreadable):
/// the content to commit as `README.md`, if any, and the report line. An unreadable README is
/// indistinguishable from a hand-written card, so it's left alone rather than risk clobbering
/// it — the next push retries.
fn card_file(remote_readme: Result<Option<String>>, ctx: &CardCtx) -> (Option<String>, String) {
    let existing = match remote_readme {
        Ok(existing) => existing,
        Err(e) => {
            return (
                None,
                format!("  note: dataset card left untouched (couldn't read the current one: {e})\n"),
            )
        }
    };
    match card::plan(existing.as_deref(), ctx) {
        CardAction::Create(text) => (Some(text), "  dataset card created\n".into()),
        CardAction::Refresh(text) => (Some(text), "  dataset card refreshed\n".into()),
        CardAction::LeaveAlone => (None, String::new()),
    }
}

/// Rows held back from a push: their block holds a secret the gate can't redact in place.
#[derive(Default)]
pub(crate) struct Skipped {
    pub rows: usize,
    /// Detectors that fired, e.g. `PrivateKey×1, AWS×2` — empty when nothing was held back.
    pub summary: String,
}

impl Skipped {
    /// A loud trailing line for the push output, or empty if nothing was held back.
    fn warning(&self) -> String {
        if self.rows == 0 {
            return String::new();
        }
        format!(
            "⚠ held back {} row(s) containing secrets ({}) — run `funes scrub` to redact them, then push again\n",
            self.rows, self.summary
        )
    }
}

/// Blocks a push redacted secrets from before publishing them.
#[derive(Default)]
struct Redacted {
    blocks: usize,
    /// Detectors that fired, e.g. `PrivateKey×1, AWS×2`.
    summary: String,
}

impl Redacted {
    /// A line for the push output, or empty if nothing was redacted.
    fn note(&self) -> String {
        if self.blocks == 0 {
            return String::new();
        }
        format!(
            "  redacted secrets in {} block(s) before publishing ({})\n",
            self.blocks, self.summary
        )
    }
}

/// Enforce cross-repository isolation before an unfiltered push when `[repo_remotes]` is
/// configured (`T5`): refuses both multi-repo local memories (`repos.len() > 1`) AND single-repo
/// local memories (`repos.len() == 1`) whose repository is mapped to a different remote in
/// `[repo_remotes]`.
#[allow(clippy::too_many_arguments)]
async fn enforce_unfiltered_repo_guard(
    cfg: &Config,
    local: &Dataset,
    uri: &str,
    target: &Memory,
    repo_filter: Option<&str>,
    sessions: &[String],
    all_repos: bool,
    repo_map: &RepoMap,
) -> Result<()> {
    if repo_filter.is_some() || !sessions.is_empty() || all_repos || cfg.repo_remotes.is_empty() {
        return Ok(());
    }
    let repos = dataset::distinct_repos_for_push(local, repo_map).await?;
    if repos.len() > 1 {
        bail!(
            "refusing unfiltered push: local memory holds embedded sessions from {} repositories \
             and `[repo_remotes]` is configured — pass `--repo <owner/name>`, `--current-repo`, \
             `--sessions`, or `--all-repos`",
            repos.len()
        );
    }
    let canonical_target = config::canonicalize_remote(uri);
    for r in &repos {
        if let Some(mapped_uri) = cfg.resolve_repo_remote(r) {
            if mapped_uri != canonical_target {
                bail!(
                    "refusing unfiltered push to {}: local memory holds embedded chunks for repository {r}, \
                     which is mapped to {mapped_uri} in `[repo_remotes]` — pass `--repo <owner/name>`, \
                     `--current-repo`, `--sessions`, or `--all-repos`",
                    target.label()
                );
            }
        }
    }
    Ok(())
}

/// Randomized exponential backoff in `100ms..=2000ms` between CAS conflict retries (`F7`).
fn conflict_backoff_delay(attempt: u32) -> Duration {
    let shift = attempt.saturating_sub(1).min(4);
    let base_ms = (100u64 << shift).min(1600);
    let jitter_ms = (Uuid::new_v4().as_u128() as u64) % 401;
    Duration::from_millis((base_ms + jitter_ms).min(2000))
}

/// What the secret gate makes of the rows a push would upload.
struct Gated {
    /// Per row, across the batches in order: its block held a secret, so the row is replaced or held
    /// back.
    dirty: Vec<bool>,
    /// The redacted blocks' pieces, each carrying the id of the row it replaces.
    replacements: Vec<chunk::Chunk>,
    /// Exact chunk ids held back because their block could not be safely redacted in place.
    held_ids: HashSet<String>,
    redacted: Redacted,
    held: Skipped,
}

/// Scan the to-push `batches` for secrets, a whole block at a time: a block's chunks are
/// reconstructed into their contiguous text (so a secret `split` cut across chunks is whole and
/// detectable), and every block is scanned in one pass. A block that holds a secret is redacted as
/// `funes scrub` does it: the secret excised from its text, the text re-split by the same chunker,
/// the result scanned again. Its pieces replace its rows only if they carry the same ids, the
/// block's coordinates, so the remote holds the ids the local memory does. Otherwise the whole
/// block is held back, its other chunks carrying the rest of the secret: a secret the scanner
/// decoded from an encoded region, a redaction that still scans dirty, one re-split into another
/// number of pieces. Fail-closed on the scanner: a push must scan before it uploads.
fn gate(batches: &[RecordBatch]) -> Result<Gated> {
    let mut gated = Gated {
        dirty: Vec::new(),
        replacements: Vec::new(),
        held_ids: HashSet::new(),
        redacted: Redacted::default(),
        held: Skipped::default(),
    };
    // Nothing to scan needs no scanner.
    if batches.iter().all(|b| b.num_rows() == 0) {
        return Ok(gated);
    }
    let scanner = scan::Trufflehog::find()?;
    // Row order across batches matches `chunks_from_batches`, so a chunk's index is its global row.
    let chunks = dataset::chunks(batches);
    let blocks = chunk::reconstruct_blocks(&chunks);
    let texts: Vec<&str> = blocks.iter().map(|(_, text)| text.as_str()).collect();
    let found = scan::scan_blocks(&texts, &scanner)?;
    gated.dirty = vec![false; chunks.len()];

    // One tally per (block, distinct detector), so a summary reads "PrivateKey×<blocks>".
    let (mut redacted, mut held) = (Vec::new(), Vec::new());
    let mut candidates = Vec::new();
    for ((idxs, text), findings) in blocks.iter().zip(&found) {
        if findings.is_empty() {
            continue;
        }
        for &i in idxs {
            gated.dirty[i] = true;
        }
        let r = scan::excise(text, findings);
        let tool_name = chunks[idxs[0]]
            .tool_name
            .as_deref()
            .map(|n| scan::excise(n, findings).text);
        let pieces = chunk::resplit(&chunks[idxs[0]], &r.text, tool_name);
        let same_ids = pieces.iter().map(|p| &p.id).eq(idxs.iter().map(|&i| &chunks[i].id));
        if r.fully_redacted && same_ids {
            candidates.push((idxs, findings, r.text, pieces));
        } else {
            gated.held.rows += idxs.len();
            gated.held_ids.extend(idxs.iter().map(|&i| chunks[i].id.clone()));
            held.extend(scan::detectors(findings));
        }
    }
    // Excising one match can expose another (removing one from a long base64 run re-aligns the
    // window the next is found in), so a redaction stands only if it scans clean.
    if !candidates.is_empty() {
        let rescan: Vec<&str> = candidates.iter().map(|(_, _, text, _)| text.as_str()).collect();
        let left = scan::scan_blocks(&rescan, &scanner)?;
        for ((idxs, findings, _, pieces), left) in candidates.into_iter().zip(&left) {
            if left.is_empty() {
                gated.replacements.extend(pieces);
                gated.redacted.blocks += 1;
                redacted.extend(scan::detectors(findings));
            } else {
                gated.held.rows += idxs.len();
                gated.held_ids.extend(idxs.iter().map(|&i| chunks[i].id.clone()));
                held.extend(scan::detectors(findings));
            }
        }
    }
    gated.redacted.summary = scan::summary(redacted.iter().map(String::as_str));
    gated.held.summary = scan::summary(held.iter().map(String::as_str));
    Ok(gated)
}

/// The rows a push uploads once gated: every row outside a dirty block as it stands, then the
/// redacted blocks' pieces under their rows' ids, embedded by `embed`, which only runs when a block
/// was redacted. The rows of a held-back block stay behind.
fn gated_rows(
    batches: Vec<RecordBatch>,
    gated: &Gated,
    model: EmbeddingModel,
    embed: impl FnOnce(&[&str]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<RecordBatch>> {
    if !gated.dirty.contains(&true) {
        return Ok(batches);
    }
    // Keep the rows of clean blocks batch by batch, mapping each global row index back via a running
    // offset.
    let mut out = Vec::with_capacity(batches.len() + 1);
    let mut base = 0usize;
    for b in &batches {
        out.push(dataset::keep_rows(b, |i| !gated.dirty[base + i])?);
        base += b.num_rows();
    }
    if !gated.replacements.is_empty() {
        let texts: Vec<&str> = gated.replacements.iter().map(|c| c.text.as_str()).collect();
        let vectors = embed(&texts)?;
        out.push(dataset::build_batch(model, &gated.replacements, Some(&vectors))?);
    }
    Ok(out)
}

/// Best-effort compaction during a normal push: one attempt, never retried. The data is already
/// committed, so any failure here is a warning — the next push past the threshold tries again.
async fn compact_auto(w: &remote::Writable) -> String {
    match remote::compact_writable(w, "funes push: compact".to_string(), ui::index_progress).await {
        Ok(Compacted::Committed(oid)) => format!("  compacted (commit {oid})\n"),
        Ok(Compacted::Uncleaned(oid, e)) => format!(
            "  compacted (commit {oid})\n  note: old versions not deleted ({e:#}); \
             will retry on a later push\n"
        ),
        Ok(Compacted::AlreadyCompact) => String::new(),
        Ok(Compacted::Conflict) => {
            "  note: not compacted (remote head moved); will retry on a later push\n".to_string()
        }
        Err(e) => format!("  note: not compacted ({e:#}); will retry on a later push\n"),
    }
}

fn same_model(local: &Dataset, remote: &Dataset, label: &str) -> Result<()> {
    let (here, there) = (dataset::embedding_model(local)?, dataset::embedding_model(remote)?);
    if here != there {
        bail!(
            "{label} is embedded with {}, and the local memory with {}: a memory takes one embedding model",
            there.id(),
            here.id()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{RecordBatchIterator, StringArray, UInt64Array};
    use lance::dataset::WriteParams;
    use std::sync::Arc;

    #[test]
    fn read_only_error_gives_gcs_and_hf_guidance() {
        let gcs = read_only_error("gs://readonly-bucket/mem").to_string();
        assert!(
            gcs.contains("roles/storage.objectUser") && gcs.contains("GCP credentials"),
            "{gcs}"
        );
        let hf = read_only_error("acme/kb").to_string();
        assert!(hf.contains("HF token") && !hf.contains("GCP"), "{hf}");
    }

    #[test]
    fn the_push_prompt_says_which_case_it_found() {
        let label = "hf://datasets/acme/memory";
        assert_eq!(
            disjoint_prompt(label, 1339, &Disjoint::Selection { sessions: 3 }),
            "hf://datasets/acme/memory holds none of the 1339 chunk(s) of the 3 named session(s). Publish them? [y/N] "
        );
        assert_eq!(
            disjoint_prompt(
                label,
                42,
                &Disjoint::Repo {
                    repo: "acme/app".to_string()
                }
            ),
            "hf://datasets/acme/memory holds none of the 42 chunk(s) for repository acme/app. Publish them? [y/N] "
        );
        assert_eq!(
            disjoint_prompt(label, 40, &Disjoint::FirstPublish),
            "hf://datasets/acme/memory is empty, so these 40 chunk(s) would be its first publish. Publish? [y/N] "
        );
        assert_eq!(
            disjoint_prompt(label, 40, &Disjoint::NewHost { remote_chunks: 67339 }),
            "hf://datasets/acme/memory holds 67339 chunk(s), none from this host: a new host of yours. Publish anyway? [y/N] "
        );
        assert_eq!(
            disjoint_prompt(label, 40, &Disjoint::Unexplained { remote_chunks: 67339 }),
            "hf://datasets/acme/memory holds 67339 chunk(s) and none of the 40 to publish, although it held chunks from this host before: check that it is the right memory. Publish anyway? [y/N] "
        );
        assert_eq!(
            disjoint_refusal(label, 1339, &Disjoint::Selection { sessions: 3 }),
            "refusing to push: hf://datasets/acme/memory holds none of the 1339 chunk(s) of the 3 named session(s). Re-run with `--yes` to confirm."
        );
    }

    #[test]
    fn a_push_asks_only_when_the_overlap_is_empty_and_there_is_work() {
        // Some overlap (fewer to push than there are to publish): no prompt, it's a memory you add to.
        assert_eq!(disjoint(5, 3, 0, None, 100, true), None);
        // Nothing to push (up to date, or a compaction-only run): never a prompt, even with no overlap.
        assert_eq!(disjoint(5, 0, 0, None, 0, false), None);
        assert_eq!(disjoint(0, 0, 0, None, 0, false), None);
        // Every chunk to publish is new to the remote: a prompt, whatever the case.
        assert!(disjoint(5, 5, 0, None, 0, false).is_some());
        assert!(disjoint(1, 1, 0, None, 100, true).is_some());
    }

    #[test]
    fn disjoint_names_the_case_the_comparison_found() {
        // Named sessions the remote lacks: the selection is the reason, whatever the remote holds.
        assert_eq!(
            disjoint(5, 5, 3, None, 100, true),
            Some(Disjoint::Selection { sessions: 3 })
        );
        assert_eq!(
            disjoint(5, 5, 1, None, 0, false),
            Some(Disjoint::Selection { sessions: 1 })
        );
        // Repo-filtered push on a fresh host: reports the repo selection cleanly.
        assert_eq!(
            disjoint(5, 5, 0, Some("acme/app"), 100, false),
            Some(Disjoint::Repo {
                repo: "acme/app".to_string()
            })
        );
        // Repo-filtered push when `known_host && remote_chunks > 0`: `Unexplained` MUST win over
        // `Repo` so a wiped or mispointed remote is never masked!
        assert_eq!(
            disjoint(5, 5, 0, Some("acme/app"), 100, true),
            Some(Disjoint::Unexplained { remote_chunks: 100 })
        );
        assert!(
            !Confirm::IfAhead {
                yes: true,
                trusted_repo_remote: true
            }
            .proceed("gs://b/m", 5, Disjoint::Unexplained { remote_chunks: 100 }),
            "`--if-ahead` always fails closed on Unexplained even with --yes"
        );
        assert!(
            Confirm::IfAhead {
                yes: false,
                trusted_repo_remote: true
            }
            .proceed(
                "gs://b/m",
                5,
                Disjoint::Repo {
                    repo: "acme/app".into()
                }
            ),
            "`--if-ahead` auto-confirms initial publish to trusted [repo_remotes]"
        );
        // An empty remote: a first publish.
        assert_eq!(disjoint(5, 5, 0, None, 0, false), Some(Disjoint::FirstPublish));
        assert_eq!(disjoint(5, 5, 0, None, 0, true), Some(Disjoint::FirstPublish));
        // A remote with rows this host never compared against: a new host.
        assert_eq!(
            disjoint(5, 5, 0, None, 100, false),
            Some(Disjoint::NewHost { remote_chunks: 100 })
        );
        // A remote with rows that held chunks from this host before, sharing nothing: the one to check.
        assert_eq!(
            disjoint(5, 5, 0, None, 100, true),
            Some(Disjoint::Unexplained { remote_chunks: 100 })
        );
    }

    /// Card context for the [`card_file`] tests.
    fn card_ctx(chunks: u64) -> CardCtx<'static> {
        CardCtx {
            repo: "acme/kb",
            chunks,
            embedding_model: "BAAI/bge-small-en-v1.5",
            date: "2026-07-16",
        }
    }

    #[test]
    fn card_file_creates_when_the_remote_has_none() {
        let (body, note) = card_file(Ok(None), &card_ctx(10));
        assert!(body.expect("a card").contains("--memory acme/kb"));
        assert_eq!(note, "  dataset card created\n");
    }

    #[test]
    fn card_file_refreshes_a_funes_card() {
        let CardAction::Create(current) = card::plan(None, &card_ctx(10)) else {
            panic!("expected Create");
        };
        let (body, note) = card_file(Ok(Some(current)), &card_ctx(999));
        assert!(body.expect("a refresh").contains("| Chunks | 999 |"));
        assert_eq!(note, "  dataset card refreshed\n");
    }

    #[test]
    fn card_file_never_touches_a_hand_written_card() {
        let (body, note) = card_file(Ok(Some("# my memory\n".into())), &card_ctx(10));
        assert!(body.is_none() && note.is_empty());
    }

    #[test]
    fn card_file_skips_when_the_remote_readme_is_unreadable() {
        let (body, note) = card_file(Err(anyhow::anyhow!("504")), &card_ctx(10));
        assert!(body.is_none());
        assert!(note.contains("left untouched"), "note: {note}");
    }

    use crate::traces::{Block, Turn, FORMAT_VERSION};
    use std::process::Command;

    /// Mint a throwaway key (never committed, so funes ships no secret) of the given type, or None
    /// if keygen is unavailable.
    fn keygen(args: &[&str]) -> Option<String> {
        let dir = tempfile::tempdir().unwrap();
        let kf = dir.path().join("k");
        let ok = Command::new("ssh-keygen")
            .args(args)
            .args(["-N", "", "-q", "-f"])
            .arg(&kf)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        ok.then(|| std::fs::read_to_string(&kf).unwrap())
    }

    /// One turn per text, each text its own block — so distinct texts land in distinct blocks.
    fn turn(idx: i64, block_text: &str) -> Turn {
        Turn {
            format: FORMAT_VERSION,
            session_id: "sess".into(),
            cwd: None,
            workdir: "proj".into(),
            turn_uuid: format!("turn{idx}"),
            parent_uuid: None,
            seq: idx,
            ts: "2026-01-01T00:00:00Z".into(),
            role: "assistant".into(),
            model: None,
            blocks: vec![Block {
                block_type: "text".into(),
                text: block_text.into(),
                tool_name: None,
                tool_use_id: None,
                is_error: None,
            }],
            source_path: "/x.jsonl".into(),
            harness: "claude_code".into(),
        }
    }

    /// Like [`turn`], but in a named session — for exercising a session-level selection.
    fn turn_sess(session: &str, idx: i64, block_text: &str) -> Turn {
        Turn {
            session_id: session.into(),
            ..turn(idx, block_text)
        }
    }

    /// Build a to-push batch the way the memory stores it: chunk the turns, stamp zero vectors.
    fn batch(turns: &[Turn]) -> (RecordBatch, Vec<chunk::Chunk>) {
        let chunks = chunk::chunks_from_turns(turns, true);
        let vectors = vec![vec![0.0f32; dataset::DIM as usize]; chunks.len()];
        (
            dataset::build_batch(dataset::model::ENGLISH, &chunks, Some(&vectors)).unwrap(),
            chunks,
        )
    }

    /// Zero vectors in place of an embedder, for the rows a gate redacted.
    fn zero_vectors(texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(vec![vec![0.0f32; dataset::DIM as usize]; texts.len()])
    }

    #[test]
    fn a_redacted_block_ships_under_its_rows_ids() {
        if scan::Trufflehog::find().is_err() {
            eprintln!("skip: trufflehog not found");
            return;
        }
        let Some(key) = keygen(&["-t", "ed25519"]) else {
            eprintln!("skip: ssh-keygen unavailable");
            return;
        };
        let (b, chunks) = batch(&[turn(0, "clean note"), turn(1, &format!("deploy key: {key}"))]);
        assert_eq!(chunks.len(), 2, "precondition: one chunk per turn");
        let ids = dataset::ids_in(std::slice::from_ref(&b));

        let gated = gate(std::slice::from_ref(&b)).unwrap();
        assert_eq!(
            gated.held.rows, 0,
            "a key whose redaction keeps the block's pieces is redacted, not held"
        );
        assert_eq!(gated.redacted.blocks, 1);
        assert!(
            gated.redacted.summary.contains("PrivateKey"),
            "summary: {}",
            gated.redacted.summary
        );

        let shipped = gated_rows(vec![b], &gated, dataset::model::ENGLISH, zero_vectors).unwrap();
        assert_eq!(dataset::ids_in(&shipped), ids, "the redacted row keeps its id");
        let row = dataset::chunks(&shipped)
            .into_iter()
            .find(|c| c.id == chunks[1].id)
            .unwrap();
        assert!(row.text.contains("[REDACTED:PrivateKey]"), "text: {}", row.text);
        let body = key.lines().nth(1).unwrap();
        assert!(!row.text.contains(body), "no line of the key ships");
    }

    #[test]
    fn a_secret_in_a_tool_name_ships_in_neither_the_text_nor_the_column() {
        if scan::Trufflehog::find().is_err() {
            eprintln!("skip: trufflehog not found");
            return;
        }
        let Some(key) = keygen(&["-t", "ed25519"]) else {
            eprintln!("skip: ssh-keygen unavailable");
            return;
        };
        // The block's text renders its tool name, which is also stored in a column of its own.
        let mut call = turn(1, "{}");
        call.blocks[0].block_type = "tool_use".into();
        call.blocks[0].tool_name = Some(key.clone());
        let (b, _) = batch(&[turn(0, "clean note"), call]);

        let gated = gate(std::slice::from_ref(&b)).unwrap();
        assert_eq!(gated.redacted.blocks, 1, "the block is redacted in place");
        let shipped = gated_rows(vec![b], &gated, dataset::model::ENGLISH, zero_vectors).unwrap();
        let body = key.lines().nth(1).unwrap();
        for row in dataset::chunks(&shipped) {
            assert!(!row.text.contains(body), "text: {}", row.text);
            let name = row.tool_name.unwrap_or_default();
            assert!(!name.contains(body), "tool_name: {name}");
        }
    }

    #[test]
    fn an_escaped_key_is_redacted_not_pushed() {
        // A key stored with escaped `\n` (literal backslash-n), as a JSON-encoded transcript or a
        // logged blob would hold it. trufflehog detects it, but its canonical `raw` (real newlines)
        // is not a substring of the stored bytes, so the gate must find its escaped form to redact
        // it.
        if scan::Trufflehog::find().is_err() {
            eprintln!("skip: trufflehog not found");
            return;
        }
        let Some(key) = keygen(&["-t", "ed25519"]) else {
            eprintln!("skip: ssh-keygen unavailable");
            return;
        };
        let escaped = key.replace('\n', "\\n"); // literal backslash-n, no real newline
        assert!(!escaped.contains('\n'), "precondition: no real newlines remain");
        let (b, _) = batch(&[turn(0, "clean note"), turn(1, &format!("deploy key: {escaped}"))]);

        let gated = gate(std::slice::from_ref(&b)).unwrap();
        assert_eq!(gated.held.rows, 0, "the escaped key is redacted, not held");
        let shipped = gated_rows(vec![b], &gated, dataset::model::ENGLISH, zero_vectors).unwrap();
        assert_eq!(shipped.iter().map(|b| b.num_rows()).sum::<usize>(), 2, "both rows ship");
        let body = key.lines().nth(1).unwrap();
        for row in dataset::chunks(&shipped) {
            assert!(!row.text.contains(body), "no line of the key ships: {}", row.text);
        }
    }

    /// A two-session local dataset for the selection tests.
    async fn two_session_ds(dir: &std::path::Path) -> Dataset {
        let (b, _) = batch(&[
            turn_sess("reviewed", 0, "a decision we can share"),
            turn_sess("private", 1, "an internal discussion"),
        ]);
        let uri = dataset::table_uri(dir);
        let schema = b.schema();
        let reader = RecordBatchIterator::new(vec![Ok(b)], schema);
        Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        dataset::open(&uri, HashMap::new()).await.unwrap()
    }

    #[tokio::test]
    async fn a_memory_embedded_with_another_model_is_refused() {
        let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let bge = two_session_ds(dir.path()).await;
        let e5_model = crate::inference::EmbeddingModel::MultilingualE5Small;
        let chunks = chunk::chunks_from_turns(&[turn_sess("s", 0, "un passage")], true);
        let b = dataset::build_batch(e5_model, &chunks, None).unwrap();
        let uri = dataset::table_uri(other.path());
        let e5 = Dataset::write(
            RecordBatchIterator::new(vec![Ok(b)], dataset::schema(e5_model)),
            &uri,
            None,
        )
        .await
        .unwrap();

        assert!(same_model(&bge, &bge, "acme/kb").is_ok());
        let err = same_model(&bge, &e5, "acme/kb").unwrap_err().to_string();
        assert!(
            err.contains(e5_model.id()) && err.contains(dataset::model::ENGLISH.id()),
            "{err}"
        );
    }

    #[tokio::test]
    async fn only_embedded_rows_can_publish() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = chunk::chunks_from_turns(
            &[
                turn_sess("s", 0, "embedded"),
                turn_sess("s", 1, "still awaiting embedding"),
            ],
            true,
        );
        let reader = RecordBatchIterator::new(
            vec![Ok(dataset::build_batch(dataset::model::ENGLISH, &chunks, None).unwrap())],
            dataset::schema(dataset::model::ENGLISH),
        );
        let uri = dataset::table_uri(dir.path());
        let ds = Dataset::write(reader, &uri, None).await.unwrap();
        let ds = dataset::fill_vectors(&ds, &[&chunks[0].id], &[vec![1.0; dataset::DIM as usize]])
            .await
            .unwrap();

        let embedded = HashSet::from([chunks[0].id.clone()]);
        assert_eq!(embedded_ids(&ds).await.unwrap(), embedded);
        assert_eq!(
            dataset::ids_in(&all_rows(&ds).await.unwrap()),
            embedded,
            "a first publish ships no nulls"
        );
    }

    #[test]
    fn push_coverage_requires_every_current_chunk_of_a_session() {
        let ids = |ids: &[&str]| ids.iter().map(|id| id.to_string()).collect::<Vec<_>>();
        let by_session = HashMap::from([
            ("pushed".to_string(), ids(&["a", "b"])),
            ("partly".to_string(), ids(&["c", "d"])),
            ("local".to_string(), ids(&["e"])),
        ]);
        let pushed: HashSet<String> = ids(&["a", "b", "c"]).into_iter().collect();
        let coverage = push_coverage(&by_session, &pushed);
        assert_eq!(coverage.total, 3);
        assert_eq!(coverage.pending, 2, "a session pushed in part is still owed");
    }

    #[tokio::test]
    async fn held_among_reports_the_pending_rows_a_push_would_hold() {
        if scan::Trufflehog::find().is_err() {
            eprintln!("skip: trufflehog not found");
            return;
        }
        // A key that is the whole of a block spanning several chunks: its redaction re-splits into
        // fewer pieces, so a push holds the block back rather than redact it in place.
        let Some(key) = keygen(&["-t", "rsa", "-b", "4096"]) else {
            eprintln!("skip: ssh-keygen unavailable");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (b, _) = batch(&[turn_sess("clean", 0, "notes on parsers"), turn_sess("dirty", 1, &key)]);
        assert!(b.num_rows() > 2, "the secret must span multiple chunks");
        let uri = dataset::table_uri(dir.path());
        let schema = b.schema();
        let reader = RecordBatchIterator::new(vec![Ok(b)], schema);
        Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        let ds = dataset::open(&uri, HashMap::new()).await.unwrap();
        let by_session = dataset::ids_by_session(&ds).await.unwrap();

        let all: HashSet<String> = by_session.values().flatten().cloned().collect();
        let held = held_among(&ds, &all)
            .await
            .expect("the dirty pending block should be reported");
        assert_eq!(held.rows, by_session["dirty"].len());
        assert!(held.summary.contains("PrivateKey"), "summary: {}", held.summary);

        let clean_only: HashSet<String> = by_session["clean"].iter().cloned().collect();
        assert!(
            held_among(&ds, &clean_only).await.is_none(),
            "clean pending rows are not held"
        );
        assert!(
            held_among(&ds, &HashSet::new()).await.is_none(),
            "nothing pending, nothing scanned"
        );
    }

    #[tokio::test]
    async fn selected_rows_still_pass_through_the_secret_gate() {
        if scan::Trufflehog::find().is_err() {
            eprintln!("skip: trufflehog not found");
            return;
        }
        let Some(key) = keygen(&["-t", "rsa", "-b", "4096"]) else {
            eprintln!("skip: ssh-keygen unavailable");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (b, _) = batch(&[turn_sess("clean", 0, "notes on parsers"), turn_sess("dirty", 1, &key)]);
        assert!(b.num_rows() > 2, "the secret must span multiple chunks");
        let uri = dataset::table_uri(dir.path());
        let schema = b.schema();
        let reader = RecordBatchIterator::new(vec![Ok(b.slice(0, 1))], schema.clone());
        let mut ds = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        // One row per fragment, so the key's chunks come back from different take calls and the
        // gate must still see the whole key.
        for i in 1..b.num_rows() {
            ds.append(RecordBatchIterator::new(vec![Ok(b.slice(i, 1))], schema.clone()), None)
                .await
                .unwrap();
        }
        let by_session = dataset::ids_by_session(&ds).await.unwrap();

        let all: HashSet<String> = by_session.values().flatten().cloned().collect();
        let rows = rows_with_ids(&ds, &all).await.unwrap();
        let gated = gate(&rows).unwrap();
        // The key is the block's whole text, so its redaction re-splits into fewer pieces than the
        // rows it would replace: held back whole.
        assert_eq!(gated.held.rows, by_session["dirty"].len(), "every secret split is held");
        assert!(
            gated.held.summary.contains("PrivateKey"),
            "summary: {}",
            gated.held.summary
        );
        let clean = gated_rows(rows, &gated, dataset::model::ENGLISH, |_| {
            unreachable!("nothing redacted")
        })
        .unwrap();

        let clean_only: HashSet<String> = by_session["clean"].iter().cloned().collect();
        assert_eq!(dataset::ids_in(&clean), clean_only, "unrelated clean rows survive");
        let rows = rows_with_ids(&ds, &clean_only).await.unwrap();
        assert_eq!(gate(&rows).unwrap().held.rows, 0, "clean rows are not held");
    }

    #[tokio::test]
    async fn large_selection_across_many_fragments_preserves_rows() {
        use arrow_schema::{DataType, Field, Schema};

        // Many fragments and many ids: the shape whose `id IN (…)` filter blew up, so the selection
        // must stay correct where it matters most.
        let dir = tempfile::tempdir().unwrap();
        let uri = dataset::table_uri(dir.path());
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("payload", DataType::UInt64, false),
        ]));
        let fragments = 256;
        let per_fragment = 512;
        let reader = |range: std::ops::Range<u64>| {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from_iter_values(
                        range.clone().map(|n| format!("{n:016x}")),
                    )),
                    Arc::new(UInt64Array::from_iter_values(range)),
                ],
            )
            .unwrap();
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone())
        };
        let mut ds = Dataset::write(reader(0..per_fragment), &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        for fragment in 1..fragments {
            let start = fragment * per_fragment;
            ds.append(reader(start..start + per_fragment), None).await.unwrap();
        }
        assert_eq!(ds.get_fragments().len(), fragments as usize);
        // Repeated IDs are valid input. Selection must preserve each stored occurrence.
        ds.append(reader(1..2), None).await.unwrap();
        let wanted: HashSet<_> = (0..fragments * per_fragment)
            .filter(|n| n % 3 != 0)
            .map(|n| format!("{n:016x}"))
            .collect();
        let rows = rows_with_ids(&ds, &wanted).await.unwrap();
        assert_eq!(rows.iter().map(|b| b.num_rows()).sum::<usize>(), wanted.len() + 1);
        assert_eq!(dataset::ids_in(&rows), wanted);
        for batch in rows {
            assert_eq!(batch.schema().fields(), schema.fields());
            let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let values = batch.column(1).as_any().downcast_ref::<UInt64Array>().unwrap();
            for i in 0..batch.num_rows() {
                assert_eq!(ids.value(i), format!("{:016x}", values.value(i)));
                assert_ne!(values.value(i) % 3, 0);
            }
        }
        assert!(rows_with_ids(&ds, &HashSet::new()).await.unwrap().is_empty());
        let absent = HashSet::from(["not-present".to_string()]);
        assert!(rows_with_ids(&ds, &absent).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn named_sessions_are_the_selection() {
        // Naming a session publishes exactly its rows — the sibling stays local.
        let dir = tempfile::tempdir().unwrap();
        let ds = two_session_ds(dir.path()).await;
        let by_session = dataset::ids_by_session(&ds).await.unwrap();

        let selected = named_ids(&by_session, &["reviewed".to_string()]).unwrap();
        let reviewed: HashSet<String> = by_session["reviewed"].iter().cloned().collect();
        assert_eq!(selected, reviewed, "exactly the named session's chunks");
        assert!(
            by_session["private"].iter().all(|id| !selected.contains(id)),
            "the session that wasn't named stays local"
        );

        // Both named: the union, order-independent.
        let both = named_ids(&by_session, &["private".to_string(), "reviewed".to_string()]).unwrap();
        assert_eq!(both.len(), by_session["reviewed"].len() + by_session["private"].len());
    }

    #[tokio::test]
    async fn a_mistyped_session_fails_the_push() {
        // Silently publishing the subset that did resolve would be the worst outcome here: the
        // caller would read success and never learn what stayed behind.
        let dir = tempfile::tempdir().unwrap();
        let ds = two_session_ds(dir.path()).await;
        let by_session = dataset::ids_by_session(&ds).await.unwrap();
        let err = named_ids(&by_session, &["reviewed".to_string(), "reviewd".to_string()])
            .expect_err("an unknown session id must be an error");
        let msg = format!("{err}");
        assert!(msg.contains("reviewd"), "names the unknown id: {msg}");
        assert!(!msg.contains("reviewed,"), "doesn't blame the id that resolved: {msg}");
    }
}
