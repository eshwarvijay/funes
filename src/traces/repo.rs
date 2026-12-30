//! Resolve the source repository a session belongs to: the `owner/name` of its checkout's git
//! remotes, from the working directory its transcript recorded or (fail-closed) from local
//! filesystem paths its `tool_use` blocks touched.

use anyhow::{anyhow, Result};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

/// Maximum unique live directories probed per session during `tool_use` path attribution.
pub const MAX_TOOL_DIR_PROBES: usize = 32;

/// Validate a strict `owner/name` repository identifier for config keys and push filters.
/// Rejects SQL/LIKE metacharacters, whitespace, path traversal segments (`.`/`..`), and extra `/`.
pub fn validate_repo(s: &str) -> Result<&str> {
    let trimmed = s.trim();
    let valid_seg = |seg: &str| {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    match trimmed.split_once('/') {
        Some((owner, name)) if valid_seg(owner) && valid_seg(name) && !name.contains('/') => Ok(trimmed),
        _ => Err(anyhow!(
            "{s:?} is not a valid repo: expected owner/name using ASCII letters, digits, `.`, `_`, or `-`"
        )),
    }
}

/// Whether `stored` (space-joined `owner/name` identities on a chunk) contains `target` as an exact
/// word, compared case-insensitively.
pub fn matches_repo(stored: &str, target: &str) -> bool {
    let target = target.trim();
    !target.is_empty() && stored.split_whitespace().any(|r| r.eq_ignore_ascii_case(target))
}

/// Authoritative repository match for outbound `push` selection and push coverage.
///
/// Single-token `stored` values (`"corp/app"`) match `target` directly (case-insensitively).
/// Multi-token `stored` values (such as `"corp/private-fork oss/public-lib"` stamped by [`of_cwd`]
/// on a fork checkout with both `origin` and `upstream`) ONLY match `target` when the checkout's
/// authoritative `origin` — resolved from `cwd` via live [`origin_of_cwd`] or deleted-worktree
/// [`crate::repo_map::RepoMap`] — equals `target`. Multi-token rows without a verifiable `origin`
/// fail closed (`false`) so private fork sessions never leak onto an `upstream` remote.
pub fn matches_push_repo(
    stored: &str,
    cwd: Option<&str>,
    target: &str,
    repo_map: &crate::repo_map::RepoMap,
    origin_cache: &mut HashMap<String, Option<String>>,
) -> bool {
    let target = target.trim();
    if target.is_empty() {
        return false;
    }
    let mut tokens = stored.split_whitespace();
    let Some(first) = tokens.next() else {
        return false;
    };
    if tokens.next().is_none() {
        return first.eq_ignore_ascii_case(target);
    }
    if !matches_repo(stored, target) {
        return false;
    }
    let Some(cwd_str) = cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let resolved_origin = if let Some(cached) = origin_cache.get(cwd_str) {
        cached.clone()
    } else {
        let p = Path::new(cwd_str);
        let orig = if p.is_dir() {
            origin_of_cwd(cwd_str).filter(|r| validate_repo(r).is_ok())
        } else if !p.exists() {
            repo_map.resolve_deleted(cwd_str)
        } else {
            None
        };
        origin_cache.insert(cwd_str.to_string(), orig.clone());
        orig
    };
    resolved_origin.is_some_and(|orig| orig.eq_ignore_ascii_case(target) && matches_repo(stored, &orig))
}

/// Strip Windows's `\\?\<Drive>:\…` verbatim disk prefix so canonicalized paths match normal
/// drive-letter paths recorded in transcripts and `git rev-parse --show-toplevel`, while leaving
/// `\\?\UNC\…`, `\\.\…`, and volume GUID paths untouched (so UNC/device checks reject them).
fn strip_windows_verbatim_disk(resolved: PathBuf) -> PathBuf {
    match resolved.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest)
            if rest.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
                && rest.as_bytes().get(1) == Some(&b':')
                && matches!(rest.as_bytes().get(2), Some(b'\\' | b'/')) =>
        {
            PathBuf::from(rest)
        }
        _ => resolved,
    }
}

/// Canonicalize a local filesystem path, stripping Windows's `\\?\<Drive>:\` verbatim disk prefix
/// (`Prefix::VerbatimDisk` -> `C:\…`) while never stripping `\\?\UNC\…`.
pub fn canonicalize_local(path: &Path) -> std::io::Result<PathBuf> {
    std::fs::canonicalize(path).map(strip_windows_verbatim_disk)
}

/// Whether `s` is a clean local absolute path: starts at a local filesystem root (not `-`,
/// relative, or a `//`, `/\`, or `\\` UNC/device share), contains no control characters or
/// `.` / `..` traversal segments, and names at least one normal path component below root.
pub fn is_clean_local_abs_path(s: &str) -> bool {
    if s.is_empty()
        || s.starts_with('-')
        || s.starts_with("//")
        || s.starts_with("/\\")
        || s.starts_with('\\')
        || s.chars().any(|c| c.is_control())
    {
        return false;
    }
    let path = Path::new(s);
    if !path.is_absolute() {
        return false;
    }
    let mut normal_count = 0usize;
    for comp in path.components() {
        match comp {
            Component::RootDir => {}
            #[cfg(windows)]
            Component::Prefix(prefix) => {
                if !matches!(prefix.kind(), std::path::Prefix::Disk(_)) {
                    return false;
                }
            }
            #[cfg(not(windows))]
            Component::Prefix(_) => return false,
            Component::Normal(_) => normal_count += 1,
            Component::CurDir | Component::ParentDir => return false,
        }
    }
    normal_count > 0
}

/// The raw working directory a transcript recorded — top-level `cwd` (Claude, pi) or `payload.cwd`
/// (Codex) — from the first record that carries one. `None` if none does.
pub fn cwd_of_transcript(path: &Path) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if let Some(cwd) = v
            .get("cwd")
            .or_else(|| v.pointer("/payload/cwd"))
            .and_then(|c| c.as_str())
        {
            return Some(cwd.to_string());
        }
    }
    None
}

/// Normalize a git remote URL to its validated `owner/name` identity — scheme, host, and a
/// trailing `.git` stripped, taking the last two path segments. Rejects query strings (`?`),
/// fragments (`#`), backslashes, whitespace, control characters, percent-encoded segments,
/// `.` / `..` path traversal segments, and userinfo/authority spoofing.
pub(crate) fn identity(url: &str) -> Option<String> {
    let u = url.trim();
    if u.is_empty() || u.contains(['?', '#', '\\']) || u.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return None;
    }
    let raw_path = if let Some((scheme, rest)) = u.split_once("://") {
        let valid_scheme = !scheme.is_empty()
            && scheme.as_bytes()[0].is_ascii_alphabetic()
            && !scheme.eq_ignore_ascii_case("file")
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
        if !valid_scheme {
            return None;
        }
        let (authority, path) = rest.split_once('/')?;
        if authority.is_empty() || path.contains('@') {
            return None;
        }
        let host = match authority.split_once('@') {
            Some((userinfo, host)) => {
                if userinfo.is_empty() || host.contains('@') {
                    return None;
                }
                host
            }
            None => authority,
        };
        if host.is_empty() || host.starts_with('-') {
            return None;
        }
        path
    } else if let Some((left, right)) = u.split_once(':') {
        if left.is_empty() || left.contains('/') || right.contains(['@', ':']) {
            return None;
        }
        let host = match left.split_once('@') {
            Some((user, host)) => {
                if user.is_empty() || host.contains('@') {
                    return None;
                }
                host
            }
            None => left,
        };
        if host.is_empty() || host.starts_with('-') {
            return None;
        }
        right
    } else {
        return None;
    };

    if raw_path.contains('%') {
        return None;
    }
    // Trailing slashes first, then `.git` — a `…/name.git/` URL must still shed `.git`.
    let p = raw_path.trim_end_matches('/');
    let p = p.strip_suffix(".git").unwrap_or(p);
    let segs: Vec<&str> = p.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() < 2 || segs.iter().any(|&s| s == "." || s == "..") {
        return None;
    }
    let candidate = format!("{}/{}", segs[segs.len() - 2], segs[segs.len() - 1]);
    validate_repo(&candidate).ok()?;
    Some(candidate)
}

/// Build a hardened `git -C <cwd>` command: rejects relative, leading-`-`, UNC/device, or
/// control-char paths, disables `core.fsmonitor` and repository hooks (`core.hooksPath=/dev/null`),
/// and clears ambient hook-inherited `GIT_*` environment variables.
fn git_cmd(cwd: &str) -> Option<Command> {
    if cwd.is_empty()
        || cwd.starts_with('-')
        || cwd.starts_with("//")
        || cwd.starts_with("/\\")
        || cwd.starts_with('\\')
        || cwd.chars().any(|c| c.is_control())
    {
        return None;
    }
    let path = Path::new(cwd);
    if !path.is_absolute() {
        return None;
    }
    #[cfg(windows)]
    {
        let valid_disk_prefix = matches!(
            path.components().next(),
            Some(Component::Prefix(prefix)) if matches!(prefix.kind(), std::path::Prefix::Disk(_))
        );
        if !valid_disk_prefix {
            return None;
        }
    }
    let mut cmd = Command::new("git");
    cmd.args([
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=/dev/null",
        "-C",
        cwd,
    ])
    .env("GIT_TERMINAL_PROMPT", "0")
    .env_remove("GIT_DIR")
    .env_remove("GIT_WORK_TREE")
    .env_remove("GIT_INDEX_FILE")
    .env_remove("GIT_COMMON_DIR")
    .env_remove("GIT_CONFIG_PARAMETERS")
    .env_remove("GIT_CONFIG_COUNT");
    Some(cmd)
}

/// The `owner/name` identities every git remote of the checkout at `cwd` names — space-joined,
/// deduped, sorted. Any remote counts, so a fork's `upstream` is included alongside its `origin`.
/// Empty when `cwd` isn't a resolvable git checkout (gone, relative, not a repo, or git unavailable).
pub fn of_cwd(cwd: &str) -> String {
    if !Path::new(cwd).is_dir() {
        return String::new();
    }
    let Some(mut cmd) = git_cmd(cwd) else {
        return String::new();
    };
    let Ok(out) = cmd.args(["remote", "-v"]).output() else {
        return String::new();
    };
    if !out.status.success() {
        return String::new();
    }
    let mut ids: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_whitespace().nth(1)) // "<name>\t<url> (fetch|push)"
        .filter_map(identity)
        .collect();
    ids.sort();
    ids.dedup();
    ids.join(" ")
}

/// The single authoritative `owner/name` identity of the checkout at `cwd`: prefers the `origin`
/// remote so a fork (`origin` + `upstream`) never misroutes to `upstream`. Falls back to the sole
/// unique remote identity only when `origin` is absent and all remotes name one repository.
/// Returns `None` outside git, with no remotes, or with multiple remotes and no `origin`.
pub fn origin_of_cwd(cwd: &str) -> Option<String> {
    if !Path::new(cwd).is_dir() {
        return None;
    }
    let mut cmd = git_cmd(cwd)?;
    if let Ok(out) = cmd.args(["remote", "get-url", "origin"]).output() {
        if out.status.success() {
            if let Some(id) = identity(&String::from_utf8_lossy(&out.stdout)) {
                return Some(id);
            }
        }
    }
    let all = of_cwd(cwd);
    let mut tokens = all.split_whitespace();
    let first = tokens.next()?;
    tokens.next().is_none().then(|| first.to_string())
}

/// The top-level working tree directory of the git checkout containing `cwd`. Works for both
/// primary clones and linked worktrees. Returns `None` outside a git working tree.
pub fn top_level_of_cwd(cwd: &str) -> Option<PathBuf> {
    if !Path::new(cwd).is_dir() {
        return None;
    }
    let out = git_cmd(cwd)?.args(["rev-parse", "--show-toplevel"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let trimmed = String::from_utf8_lossy(&out.stdout)
        .trim_end_matches(['\r', '\n'])
        .to_string();
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    (p.is_absolute() && p.is_dir()).then_some(p)
}

/// All non-bare working tree directories registered with the git repository at `cwd` (primary
/// checkout plus linked worktrees), parsed from `git worktree list --porcelain -z`.
pub fn worktrees_of_cwd(cwd: &str) -> Vec<PathBuf> {
    if !Path::new(cwd).is_dir() {
        return Vec::new();
    }
    let Some(mut cmd) = git_cmd(cwd) else {
        return Vec::new();
    };
    let Ok(out) = cmd.args(["worktree", "list", "--porcelain", "-z"]).output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_worktree_porcelain_z(&out.stdout)
}

fn parse_worktree_porcelain_z(stdout: &[u8]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut current_path: Option<PathBuf> = None;
    let mut is_bare = false;

    for field in stdout.split(|&b| b == 0) {
        if field.is_empty() {
            if let Some(p) = current_path.take() {
                if !is_bare {
                    out.push(p);
                }
            }
            is_bare = false;
            continue;
        }
        if let Some(raw) = field.strip_prefix(b"worktree ") {
            // Flush any previous stanza if git omitted a blank separator.
            if let Some(prev) = current_path.take() {
                if !is_bare {
                    out.push(prev);
                }
            }
            is_bare = false;
            if let Ok(s) = std::str::from_utf8(raw) {
                if is_clean_local_abs_path(s) {
                    current_path = Some(PathBuf::from(s));
                }
            }
        } else if field == b"bare" {
            is_bare = true;
        }
    }
    if let Some(p) = current_path {
        if !is_bare {
            out.push(p);
        }
    }
    out
}

/// Outcome of probing a local directory or deleted path during `tool_use` repository attribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeOutcome {
    /// Unambiguously resolved `owner/name` repository.
    Repo(String),
    /// Live git working tree (`top_level_of_cwd.is_some()`) with no unambiguous `origin` remote,
    /// OR a deleted path whose parent directory is also missing and not matched in `RepoMap`.
    UnattributableRepo,
    /// Live non-git path (e.g. `/tmp/build.log`) or a missing file inside a live non-git directory.
    NonRepo,
    /// `MAX_TOOL_DIR_PROBES` (32) reached on an uncached live directory.
    CapExceeded,
}

/// Probe a live local directory `dir` for `tool_use` attribution, distinguishing an unambiguous
/// `origin` git repo (`ProbeOutcome::Repo`), a remote-less/ambiguous git checkout
/// (`ProbeOutcome::UnattributableRepo`), and a plain non-git directory (`ProbeOutcome::NonRepo`).
pub fn probe_live_directory(dir: &Path) -> ProbeOutcome {
    let Some(dir_str) = dir.to_str() else {
        return ProbeOutcome::NonRepo;
    };
    if let Some(origin) = origin_of_cwd(dir_str) {
        if validate_repo(&origin).is_ok() {
            return ProbeOutcome::Repo(origin);
        }
        return ProbeOutcome::UnattributableRepo;
    }
    if top_level_of_cwd(dir_str).is_some() {
        ProbeOutcome::UnattributableRepo
    } else {
        ProbeOutcome::NonRepo
    }
}

/// Minimal block view for `tool_use` repository attribution.
#[derive(Debug, Clone, Copy)]
pub struct AttributionBlock<'a> {
    pub block_type: &'a str,
    pub text: &'a str,
}

/// Minimal turn view for session-level `tool_use` repository attribution.
#[derive(Debug, Clone)]
pub struct AttributionTurn<'a> {
    pub role: &'a str,
    /// Authoritative `owner/name` already resolved from `turn.cwd` (or stored `repo`), if any.
    pub resolved_repo: Option<&'a str>,
    /// Set when a turn's checkout or stored multi-remote `repo` was a git checkout whose single
    /// authoritative `origin` could not be disambiguated — taints its turn-group and session.
    pub tainted: bool,
    pub blocks: Vec<AttributionBlock<'a>>,
}

/// Extract clean local absolute filesystem paths from a `tool_use` JSON payload:
/// - Direct path fields: `Path`, `path`, `TargetFile`, `file_path`, `DirectoryPath`, `SearchPath`, `cwd`
/// - Anchored `git -C <abs_path>` global options inside `CommandLine` / `command`.
///
/// Rejects relative paths, leading `-`, `//` / `/\` / `\\` UNC/device shares, control chars, and `.`/`..`.
pub fn extract_tool_use_paths(block_text: &str) -> Vec<String> {
    let trimmed = block_text.trim();
    let payload = match trimmed.strip_prefix("[tool_use ") {
        Some(rest) => match rest.find(']') {
            Some(pos) => rest[pos + 1..].trim_start(),
            None => trimmed,
        },
        None => trimmed,
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
        return Vec::new();
    };
    let mut raw_candidates = Vec::new();
    collect_tool_json_candidates(&val, 0, &mut raw_candidates);
    let mut out = Vec::new();
    for cand in raw_candidates {
        if is_clean_local_abs_path(&cand) && !out.contains(&cand) {
            out.push(cand);
        }
    }
    out
}

fn collect_tool_json_candidates(val: &serde_json::Value, depth: usize, out: &mut Vec<String>) {
    if depth > 2 {
        return;
    }
    let serde_json::Value::Object(map) = val else {
        return;
    };
    for (k, v) in map {
        match (k.as_str(), v) {
            (
                "Path" | "path" | "TargetFile" | "file_path" | "DirectoryPath" | "SearchPath" | "cwd",
                serde_json::Value::String(s),
            ) => {
                out.push(s.clone());
            }
            ("CommandLine" | "command", serde_json::Value::String(cmd)) => {
                extract_git_c_paths(cmd, out);
            }
            (_, serde_json::Value::Object(_)) => {
                collect_tool_json_candidates(v, depth + 1, out);
            }
            _ => {}
        }
    }
}

#[derive(Debug)]
enum ShellPiece {
    Word { text: String, has_expansion: bool },
    Sep,
}

fn tokenize_shell(cmd: &str) -> Option<Vec<ShellPiece>> {
    let mut pieces = Vec::new();
    let mut cur = String::new();
    let mut in_word = false;
    let mut has_expansion = false;
    let mut chars = cmd.chars().peekable();

    let flush = |pieces: &mut Vec<ShellPiece>, cur: &mut String, in_word: &mut bool, has_exp: &mut bool| {
        if *in_word {
            pieces.push(ShellPiece::Word {
                text: std::mem::take(cur),
                has_expansion: *has_exp,
            });
            *in_word = false;
            *has_exp = false;
        }
    };

    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' | '\r' => {
                flush(&mut pieces, &mut cur, &mut in_word, &mut has_expansion);
            }
            '\n' | ';' | '(' | ')' => {
                flush(&mut pieces, &mut cur, &mut in_word, &mut has_expansion);
                pieces.push(ShellPiece::Sep);
            }
            '&' | '|' => {
                flush(&mut pieces, &mut cur, &mut in_word, &mut has_expansion);
                while chars.peek().is_some_and(|&next| next == c) {
                    chars.next();
                }
                pieces.push(ShellPiece::Sep);
            }
            '\'' => {
                in_word = true;
                let mut closed = false;
                for sc in chars.by_ref() {
                    if sc == '\'' {
                        closed = true;
                        break;
                    }
                    cur.push(sc);
                }
                if !closed {
                    return None;
                }
            }
            '"' => {
                in_word = true;
                let mut closed = false;
                while let Some(dc) = chars.next() {
                    match dc {
                        '"' => {
                            closed = true;
                            break;
                        }
                        '\\' => {
                            let esc = chars.next()?;
                            if matches!(esc, '$' | '`' | '"' | '\\' | '\n') {
                                cur.push(esc);
                            } else {
                                cur.push('\\');
                                cur.push(esc);
                            }
                        }
                        '$' | '`' => {
                            has_expansion = true;
                            cur.push(dc);
                        }
                        _ => cur.push(dc),
                    }
                }
                if !closed {
                    return None;
                }
            }
            '\\' => {
                in_word = true;
                let esc = chars.next()?;
                cur.push(esc);
            }
            '$' | '`' => {
                in_word = true;
                has_expansion = true;
                cur.push(c);
            }
            _ => {
                in_word = true;
                cur.push(c);
            }
        }
    }
    flush(&mut pieces, &mut cur, &mut in_word, &mut has_expansion);
    Some(pieces)
}

fn is_env_assignment(s: &str) -> bool {
    let Some((name, _)) = s.split_once('=') else {
        return false;
    };
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_') && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Extract `-C <path>` arguments from anchored `git` invocations in `cmd`.
fn extract_git_c_paths(cmd: &str, out: &mut Vec<String>) {
    let Some(pieces) = tokenize_shell(cmd) else {
        return;
    };
    for subcmd in pieces.split(|p| matches!(p, ShellPiece::Sep)) {
        let words: Vec<(&str, bool)> = subcmd
            .iter()
            .filter_map(|p| match p {
                ShellPiece::Word { text, has_expansion } => Some((text.as_str(), *has_expansion)),
                ShellPiece::Sep => None,
            })
            .collect();
        let mut idx = 0usize;
        while idx < words.len() && is_env_assignment(words[idx].0) {
            idx += 1;
        }
        let Some(&(bin, bin_exp)) = words.get(idx) else {
            continue;
        };
        if bin_exp || !(bin == "git" || bin.ends_with("/git")) {
            continue;
        }
        idx += 1;
        while idx < words.len() {
            let (tok, exp) = words[idx];
            if tok == "--" {
                break;
            }
            if tok == "-C" {
                if let Some(&(arg, arg_exp)) = words.get(idx + 1) {
                    if !arg_exp {
                        out.push(arg.to_string());
                    }
                }
                idx += 2;
                continue;
            }
            if let Some(rest) = tok.strip_prefix("-C") {
                if !rest.is_empty() && !exp {
                    out.push(rest.to_string());
                }
                idx += 1;
                continue;
            }
            if matches!(
                tok,
                "-c" | "--git-dir" | "--work-tree" | "--namespace" | "--super-prefix" | "--config-env" | "--exec-path"
            ) {
                idx += 2;
                continue;
            }
            if tok.starts_with('-') {
                idx += 1;
                continue;
            }
            // Reached the git subcommand (e.g. `commit`, `status`, `log`): stop before positional args.
            break;
        }
    }
}

/// Whether `turn` begins a new human/user prompt group (excluding Claude-style tool-result carrier
/// turns whose blocks are all `tool_result`).
fn starts_user_group(turn: &AttributionTurn<'_>) -> bool {
    turn.role == "user" && (turn.blocks.is_empty() || turn.blocks.iter().any(|b| b.block_type != "tool_result"))
}

/// Infer authoritative `owner/name` repository attributions for unresolved turns in a single
/// session from `tool_use` filesystem paths, enforcing strict cross-repo isolation:
///
/// - Caps unique live directory probes at [`MAX_TOOL_DIR_PROBES`] (32) per session; zero-cost
///   in-memory `RepoMap` lookups on deleted paths do not consume live probe budget.
/// - Does not spend probe budget on turns whose `resolved_repo` is already `Some`.
/// - Marks a turn-group and session tainted whenever any path hits `UnattributableRepo` (live git
///   checkout lacking unambiguous `origin`, or deleted path with missing parent not in `RepoMap`)
///   or `CapExceeded`. Tainted groups always fail closed (`None`).
/// - In single-repo untainted sessions, inherits the sole repo only for groups that resolved to
///   that repo or had zero extracted `tool_use` paths (groups that only touched external `NonRepo`
///   paths fail closed).
/// - In multi-repo or tainted sessions, attributes only untainted turn-groups resolving to
///   **exactly 1** repo; all other groups fail closed (`None` -> `""`, local-only).
pub fn infer_turn_repos_from_tool_use(
    turns: &[AttributionTurn<'_>],
    mut resolve_live_dir: impl FnMut(&Path) -> ProbeOutcome,
    mut resolve_deleted_path: impl FnMut(&Path) -> Option<String>,
) -> Vec<Option<String>> {
    let mut result = vec![None; turns.len()];
    if turns.is_empty() || turns.iter().all(|t| t.resolved_repo.is_some() || t.tainted) {
        return result;
    }

    // Partition turns into user-initiated turn-groups (leading non-user turns form group 0).
    let mut group_of_turn = Vec::with_capacity(turns.len());
    let mut current_group = 0usize;
    let mut started = false;
    for turn in turns {
        if starts_user_group(turn) {
            if started {
                current_group += 1;
            } else {
                started = true;
            }
        } else {
            started = true;
        }
        group_of_turn.push(current_group);
    }
    let num_groups = current_group + 1;

    // Distinct repos keyed by lowercase `owner/name` -> canonical validated string.
    let mut session_repos: BTreeMap<String, String> = BTreeMap::new();
    let mut group_repos: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); num_groups];
    let mut session_tainted = false;
    let mut group_tainted = vec![false; num_groups];
    let mut group_touched_nonrepo = vec![false; num_groups];
    let mut any_tool_use_resolved = false;
    let mut live_probed: HashMap<PathBuf, ProbeOutcome> = HashMap::new();

    let record_repo = |repo: &str,
                       grp: usize,
                       session_repos: &mut BTreeMap<String, String>,
                       group_repos: &mut [BTreeMap<String, String>]| {
        for token in repo.split_whitespace() {
            if let Ok(valid) = validate_repo(token) {
                let lower = valid.to_ascii_lowercase();
                session_repos.entry(lower.clone()).or_insert_with(|| valid.to_string());
                group_repos[grp].entry(lower).or_insert_with(|| valid.to_string());
            }
        }
    };

    for (idx, turn) in turns.iter().enumerate() {
        let grp = group_of_turn[idx];
        if turn.tainted {
            group_tainted[grp] = true;
            session_tainted = true;
            continue;
        }
        if let Some(existing) = turn.resolved_repo {
            if !existing.trim().is_empty() {
                record_repo(existing, grp, &mut session_repos, &mut group_repos);
                continue;
            }
        }
        for block in &turn.blocks {
            if block.block_type != "tool_use" {
                continue;
            }
            for raw_path in extract_tool_use_paths(block.text) {
                let p = Path::new(&raw_path);
                match probe_extracted_path(p, &mut live_probed, &mut resolve_live_dir, &mut resolve_deleted_path) {
                    ProbeOutcome::Repo(repo) => {
                        if validate_repo(&repo).is_ok() {
                            any_tool_use_resolved = true;
                            record_repo(&repo, grp, &mut session_repos, &mut group_repos);
                        } else {
                            group_tainted[grp] = true;
                            session_tainted = true;
                        }
                    }
                    ProbeOutcome::UnattributableRepo | ProbeOutcome::CapExceeded => {
                        group_tainted[grp] = true;
                        session_tainted = true;
                    }
                    ProbeOutcome::NonRepo => {
                        group_touched_nonrepo[grp] = true;
                    }
                }
            }
        }
    }

    if !any_tool_use_resolved {
        return result;
    }

    if session_repos.len() == 1 && !session_tainted {
        let sole_repo = session_repos.values().next().expect("len == 1").clone();
        for (idx, turn) in turns.iter().enumerate() {
            if !turn.tainted && turn.resolved_repo.is_none_or(|r| r.trim().is_empty()) {
                let grp = group_of_turn[idx];
                if !group_tainted[grp] && (!group_repos[grp].is_empty() || !group_touched_nonrepo[grp]) {
                    result[idx] = Some(sole_repo.clone());
                }
            }
        }
    } else if session_repos.len() > 1 || session_tainted {
        for (idx, turn) in turns.iter().enumerate() {
            if !turn.tainted && turn.resolved_repo.is_none_or(|r| r.trim().is_empty()) {
                let grp = group_of_turn[idx];
                if !group_tainted[grp] && group_repos[grp].len() == 1 {
                    let grp_repo = group_repos[grp].values().next().expect("len == 1").clone();
                    result[idx] = Some(grp_repo);
                }
            }
        }
    }

    result
}

fn probe_cached_live_dir(
    dir: &Path,
    live_probed: &mut HashMap<PathBuf, ProbeOutcome>,
    resolve_live_dir: &mut impl FnMut(&Path) -> ProbeOutcome,
) -> ProbeOutcome {
    if let Some(cached) = live_probed.get(dir) {
        return cached.clone();
    }
    if live_probed.len() >= MAX_TOOL_DIR_PROBES {
        return ProbeOutcome::CapExceeded;
    }
    let out = resolve_live_dir(dir);
    live_probed.insert(dir.to_path_buf(), out.clone());
    out
}

fn probe_extracted_path(
    p: &Path,
    live_probed: &mut HashMap<PathBuf, ProbeOutcome>,
    resolve_live_dir: &mut impl FnMut(&Path) -> ProbeOutcome,
    resolve_deleted_path: &mut impl FnMut(&Path) -> Option<String>,
) -> ProbeOutcome {
    if p.exists() {
        let Some(dir) = (if p.is_dir() { Some(p) } else { p.parent() }) else {
            return ProbeOutcome::NonRepo;
        };
        return probe_cached_live_dir(dir, live_probed, resolve_live_dir);
    }

    let Some(parent) = p.parent() else {
        return ProbeOutcome::NonRepo;
    };
    if parent.is_dir() {
        // Parent exists on disk: check whether `parent` itself is inside a live git repository
        // before consulting `RepoMap` for `p` (e.g. `p` was a removed worktree root under `/tmp`).
        match probe_cached_live_dir(parent, live_probed, resolve_live_dir) {
            ProbeOutcome::Repo(r) => ProbeOutcome::Repo(r),
            ProbeOutcome::UnattributableRepo => ProbeOutcome::UnattributableRepo,
            ProbeOutcome::CapExceeded => ProbeOutcome::CapExceeded,
            ProbeOutcome::NonRepo => match resolve_deleted_path(p) {
                Some(r) => ProbeOutcome::Repo(r),
                None => ProbeOutcome::NonRepo,
            },
        }
    } else {
        // `parent` is also missing on disk (e.g. `/tmp/batch-9/wt-a` after `/tmp/batch-9` was
        // removed, or a file inside a removed worktree): always pass `p` itself to `RepoMap`!
        match resolve_deleted_path(p) {
            Some(r) => ProbeOutcome::Repo(r),
            None => ProbeOutcome::UnattributableRepo,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_normalizes_ssh_https_and_hf() {
        assert_eq!(
            identity("git@github.com:huggingface/funes.git").as_deref(),
            Some("huggingface/funes")
        );
        assert_eq!(
            identity("https://github.com/huggingface/funes").as_deref(),
            Some("huggingface/funes")
        );
        assert_eq!(
            identity("https://huggingface.co/datasets/acme/kb").as_deref(),
            Some("acme/kb"),
            "the HF datasets/ segment is dropped — identity is owner/name"
        );
        assert_eq!(
            identity("https://github.com/huggingface/funes.git/").as_deref(),
            Some("huggingface/funes"),
            "a trailing slash after .git must still shed .git"
        );
        assert_eq!(
            identity("ssh://git@github.com:22/acme/widget.git").as_deref(),
            Some("acme/widget")
        );
        assert_eq!(
            identity("https://x-access-token:tok@github.com/acme/widget.git").as_deref(),
            Some("acme/widget")
        );
        assert_eq!(identity("garbage"), None);
    }

    #[test]
    fn identity_rejects_query_fragment_traversal_and_userinfo_spoofing() {
        for malicious in [
            "https://attacker.example/x#/org/trusted",
            "https://attacker.example/a/b?x=/org/trusted",
            "https://github.com/../etc/passwd",
            "https://github.com/./org/trusted",
            "https://github.com/org/trusted/..",
            "git@github.com:../etc/passwd",
            "https://org/trusted@attacker.example",
            "https://a/org/trusted@attacker.example/x/y",
            "https://a@b@github.com/org/trusted",
            "https://user@/org/trusted",
            "https://@github.com/org/trusted",
            "git@attacker.example/org/trusted:foo",
            "git@github.com:org/trusted@evil",
            "https://attacker.example\\@github.com/org/trusted",
            "https://github.com/%2e%2e/org/trusted",
            "https://github.com/org/bad repo",
            "https://github.com/org/trusted\nspoof",
            "https://github.com/org/trusted\u{001b}[2K",
            "file:///tmp/org/trusted",
            "https://-evil.example/org/trusted",
            "git@-evil.example:org/trusted.git",
        ] {
            assert_eq!(identity(malicious), None, "must reject {malicious:?}");
        }
    }

    #[test]
    fn windows_verbatim_disk_stripping_and_unc_device_rejection() {
        assert_eq!(
            strip_windows_verbatim_disk(PathBuf::from(r"\\?\C:\Users\dev\repo")),
            PathBuf::from(r"C:\Users\dev\repo")
        );
        assert_eq!(
            strip_windows_verbatim_disk(PathBuf::from(r"\\?\d:\wt\app-1")),
            PathBuf::from(r"d:\wt\app-1")
        );
        // Never strip `\\?\UNC\…`, `\\.\…`, volume GUIDs, or drive-relative `\\?\C:rel`!
        for keep in [
            r"\\?\UNC\attacker.example\share\repo",
            r"\\.\pipe\funes",
            r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\repo",
            r"\\?\C:relative",
        ] {
            assert_eq!(
                strip_windows_verbatim_disk(PathBuf::from(keep)),
                PathBuf::from(keep),
                "must not strip {keep:?}"
            );
        }

        for bad in [
            "",
            ".",
            "relative/repo",
            "-oProxyCommand=evil",
            "--upload-pack=evil",
            "//attacker.example/share/repo",
            r"/\attacker.example\share\repo",
            r"/\.\pipe\foo",
            r"\\attacker.example\share\repo",
            r"\\?\UNC\attacker.example\share\repo",
            r"\\.\pipe\foo",
            "/tmp/bad\npath",
            "/tmp/bad\0path",
        ] {
            assert!(
                !is_clean_local_abs_path(bad),
                "is_clean_local_abs_path must reject {bad:?}"
            );
            assert!(git_cmd(bad).is_none(), "git_cmd must reject {bad:?}");
        }
        let tmp = tempfile::tempdir().unwrap();
        let clean = tmp.path().join("clean-repo");
        assert!(is_clean_local_abs_path(clean.to_str().unwrap()));
        assert!(git_cmd(clean.to_str().unwrap()).is_some());
    }

    #[test]
    fn cwd_reads_claude_top_level_and_codex_payload() {
        let dir = tempfile::tempdir().unwrap();
        let claude = dir.path().join("c.jsonl");
        std::fs::write(&claude, "{\"cwd\":\"/w/claude\"}\n{\"cwd\":\"/other\"}\n").unwrap();
        assert_eq!(cwd_of_transcript(&claude).as_deref(), Some("/w/claude"));

        let codex = dir.path().join("x.jsonl");
        std::fs::write(
            &codex,
            "{\"type\":\"session_meta\",\"payload\":{\"cwd\":\"/w/codex\"}}\n",
        )
        .unwrap();
        assert_eq!(cwd_of_transcript(&codex).as_deref(), Some("/w/codex"));

        assert_eq!(cwd_of_transcript(&dir.path().join("missing.jsonl")), None);
    }

    #[test]
    fn of_cwd_lists_all_remotes_and_empty_when_not_git() {
        let dir = tempfile::tempdir().unwrap();
        let git = |args: &[&str]| {
            Command::new("git")
                .args(["-C", dir.path().to_str().unwrap()])
                .args(args)
                .output()
                .unwrap();
        };
        // Not a git checkout yet.
        assert_eq!(of_cwd(dir.path().to_str().unwrap()), "");
        git(&["init", "-q"]);
        git(&["remote", "add", "origin", "git@github.com:acme/widget.git"]);
        git(&["remote", "add", "upstream", "https://github.com/upstream/widget.git"]);
        assert_eq!(of_cwd(dir.path().to_str().unwrap()), "acme/widget upstream/widget");
        // A gone directory resolves to nothing, never an error.
        assert_eq!(of_cwd("/no/such/dir/anywhere"), "");
        // A relative path resolves to nothing even if it exists.
        assert_eq!(of_cwd("."), "");
    }

    #[test]
    fn origin_of_cwd_prefers_origin_on_forks_and_refuses_ambiguous_multi_remotes() {
        let dir = tempfile::tempdir().unwrap();
        let git = |args: &[&str]| {
            Command::new("git")
                .args(["-C", dir.path().to_str().unwrap()])
                .args(args)
                .output()
                .unwrap();
        };
        git(&["init", "-q"]);
        // Remote-less git checkout is classified as UnattributableRepo by probe_live_directory.
        assert_eq!(probe_live_directory(dir.path()), ProbeOutcome::UnattributableRepo);

        git(&["remote", "add", "upstream", "https://github.com/huggingface/funes.git"]);
        // Single remote without `origin` resolves cleanly.
        assert_eq!(
            origin_of_cwd(dir.path().to_str().unwrap()).as_deref(),
            Some("huggingface/funes")
        );
        // Two non-origin remotes are ambiguous -> None / UnattributableRepo (fail closed).
        git(&["remote", "add", "mirror", "https://github.com/acme/funes.git"]);
        assert_eq!(origin_of_cwd(dir.path().to_str().unwrap()), None);
        assert_eq!(probe_live_directory(dir.path()), ProbeOutcome::UnattributableRepo);

        // Adding `origin` resolves unambiguously to `origin`, never `upstream`.
        git(&["remote", "add", "origin", "git@github.com:zdev/funes.git"]);
        assert_eq!(
            origin_of_cwd(dir.path().to_str().unwrap()).as_deref(),
            Some("zdev/funes")
        );
        let sub = dir.path().join("nested").join("dir");
        std::fs::create_dir_all(&sub).unwrap();
        let top = top_level_of_cwd(sub.to_str().unwrap()).unwrap();
        assert_eq!(
            canonicalize_local(&top).unwrap(),
            canonicalize_local(dir.path()).unwrap()
        );
    }

    #[test]
    fn worktrees_of_cwd_lists_primary_and_linked_worktrees() {
        let tmp = tempfile::tempdir().unwrap();
        let primary = tmp.path().join("primary");
        let linked = tmp.path().join("linked wt");
        std::fs::create_dir_all(&primary).unwrap();
        let git = |args: &[&str]| {
            let st = Command::new("git")
                .args([
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "-C",
                    primary.to_str().unwrap(),
                ])
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_INDEX_FILE")
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?}");
        };
        git(&["init", "-q"]);
        std::fs::write(primary.join("README.md"), "init\n").unwrap();
        git(&["add", "README.md"]);
        git(&["commit", "-q", "-m", "init"]);
        git(&["worktree", "add", "-q", "-b", "feat/wt", linked.to_str().unwrap()]);

        let wts: Vec<PathBuf> = worktrees_of_cwd(primary.to_str().unwrap())
            .into_iter()
            .map(|p| canonicalize_local(&p).unwrap())
            .collect();
        assert!(wts.contains(&canonicalize_local(&primary).unwrap()), "{wts:?}");
        assert!(wts.contains(&canonicalize_local(&linked).unwrap()), "{wts:?}");
    }

    #[test]
    fn extract_tool_use_paths_parses_anchored_git_and_rejects_unsafe_paths() {
        #[cfg(unix)]
        let work = "/work";
        #[cfg(windows)]
        let work = "C:/work";

        let path_a = format!("{work}/repo-a/src/lib.rs");
        let path_b = format!("{work}/repo b");
        let search_escaped = format!("{work}/repo-a/../escaped");
        let cmd_line = format!(
            "echo 'git -C {work}/ignored status' && PATH=/bin git -c core.hooksPath=/dev/null -C '{path_b}' commit -m 'from git -C {work}/msg-ignored'"
        );
        let json = serde_json::json!({
            "Path": path_a,
            "TargetFile": "//evil.example/share/a.rs",
            "file_path": r"/\evil.example\share\b.rs",
            "DirectoryPath": "relative/dir",
            "SearchPath": search_escaped,
            "CommandLine": cmd_line,
        })
        .to_string();
        let got = extract_tool_use_paths(&json);
        assert_eq!(got, vec![path_a, path_b]);
    }

    #[test]
    fn infer_turn_repos_isolates_multi_repo_tainted_and_capped_sessions() {
        let tmp = tempfile::tempdir().unwrap();
        let dir_a = tmp.path().join("repo-a");
        let dir_b = tmp.path().join("repo-b");
        let dir_remoteless = tmp.path().join("repo-local-only");
        let dir_scratch = tmp.path().join("scratch");
        for d in [&dir_a, &dir_b, &dir_remoteless, &dir_scratch] {
            std::fs::create_dir_all(d).unwrap();
        }
        let file_a = dir_a.join("a.rs");
        let file_b = dir_b.join("b.rs");
        let file_local = dir_remoteless.join("secret.rs");
        let file_scratch = dir_scratch.join("notes.txt");
        for f in [&file_a, &file_b, &file_local, &file_scratch] {
            std::fs::write(f, "x").unwrap();
        }

        let resolve_live = |p: &Path| -> ProbeOutcome {
            if p.starts_with(&dir_a) {
                ProbeOutcome::Repo("acme/repo-a".into())
            } else if p.starts_with(&dir_b) {
                ProbeOutcome::Repo("acme/repo-b".into())
            } else if p.starts_with(&dir_remoteless) {
                ProbeOutcome::UnattributableRepo
            } else {
                ProbeOutcome::NonRepo
            }
        };

        // 1. Single-repo session: pathless follow-up inherits sole repo, while a group that ONLY
        //    touched external `NonRepo` (`/tmp/scratch/notes.txt`) fails closed (`None`)!
        let tool_a = serde_json::json!({"Path": file_a.to_str().unwrap()}).to_string();
        let tool_scratch = serde_json::json!({"Path": file_scratch.to_str().unwrap()}).to_string();
        let single = vec![
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "fix repo-a",
                }],
            },
            AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &tool_a,
                }],
            },
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "looks good, thanks",
                }],
            },
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "now read my external scratch notes",
                }],
            },
            AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &tool_scratch,
                }],
            },
        ];
        assert_eq!(
            infer_turn_repos_from_tool_use(&single, resolve_live, |_| None),
            vec![
                Some("acme/repo-a".into()),
                Some("acme/repo-a".into()),
                Some("acme/repo-a".into()),
                None,
                None,
            ]
        );

        // 2. Mixed session touching Repo A + remote-less local `git init` Repo B:
        //    - Group 0 (only Repo A) -> `Some("acme/repo-a")`
        //    - Group 1 (Repo A + remote-less Repo B in same group) -> `None` (tainted!)
        //    - Group 2 (only remote-less Repo B) -> `None` (tainted!)
        //    - Group 3 (pathless summary) -> `None` (session is tainted!)
        let tool_local = serde_json::json!({"Path": file_local.to_str().unwrap()}).to_string();
        let mixed_unattr = vec![
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &tool_a,
                }],
            },
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![
                    AttributionBlock {
                        block_type: "tool_use",
                        text: &tool_a,
                    },
                    AttributionBlock {
                        block_type: "tool_use",
                        text: &tool_local,
                    },
                ],
            },
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &tool_local,
                }],
            },
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "summary",
                }],
            },
        ];
        assert_eq!(
            infer_turn_repos_from_tool_use(&mixed_unattr, resolve_live, |_| None),
            vec![Some("acme/repo-a".into()), None, None, None]
        );

        // 3. 33rd live subdir hitting `MAX_TOOL_DIR_PROBES` (32) fails closed instead of stamping
        //    Repo A onto Private Repo B! Also verifies resolved turns spend ZERO live probe budget.
        let mut sub_blocks = Vec::new();
        for i in 0..MAX_TOOL_DIR_PROBES {
            let sub = dir_a.join(format!("mod-{i}"));
            std::fs::create_dir_all(&sub).unwrap();
            let f = sub.join("lib.rs");
            std::fs::write(&f, "x").unwrap();
            sub_blocks.push(serde_json::json!({"Path": f.to_str().unwrap()}).to_string());
        }
        let tool_b = serde_json::json!({"Path": file_b.to_str().unwrap()}).to_string();
        let already_resolved_tool = serde_json::json!({"DirectoryPath": dir_scratch.to_str().unwrap()}).to_string();

        let mut probe_calls = 0usize;
        let capped_turns = vec![
            // Turn 0: already resolved -> must spend ZERO probes!
            AttributionTurn {
                role: "user",
                resolved_repo: Some("acme/repo-a"),
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &already_resolved_tool,
                }],
            },
            // Group 1: 32 unique subdirs in Repo A -> consumes all 32 probes cleanly.
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: sub_blocks
                    .iter()
                    .map(|t| AttributionBlock {
                        block_type: "tool_use",
                        text: t.as_str(),
                    })
                    .collect(),
            },
            // Group 2: 33rd live dir (Private Repo B) hits CapExceeded -> MUST fail closed (`None`),
            // NEVER stamped as `acme/repo-a`!
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &tool_b,
                }],
            },
            // Group 3: pathless follow-up in a cap-tainted session -> MUST fail closed (`None`)!
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "done",
                }],
            },
        ];
        let capped_res = infer_turn_repos_from_tool_use(
            &capped_turns,
            |d| {
                probe_calls += 1;
                resolve_live(d)
            },
            |_| None,
        );
        assert_eq!(probe_calls, MAX_TOOL_DIR_PROBES);
        assert_eq!(capped_res, vec![None, Some("acme/repo-a".into()), None, None]);

        // 4. Deleted worktree `/tmp/batch-9/wt-a` whose parent `/tmp/batch-9` is ALSO deleted:
        //    passes `p` itself to `resolve_deleted_path` and consumes ZERO live probe budget!
        let batch_wt = tmp.path().join("gone-batch-9").join("wt-a");
        let git_wt_cmd = serde_json::json!({
            "CommandLine": format!("git -C '{}' status", batch_wt.display())
        })
        .to_string();
        let mut live_calls_for_deleted = 0usize;
        let del_res = infer_turn_repos_from_tool_use(
            &[AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                tainted: false,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &git_wt_cmd,
                }],
            }],
            |_| {
                live_calls_for_deleted += 1;
                ProbeOutcome::NonRepo
            },
            |del| del.starts_with(&batch_wt).then(|| "acme/batch-svc".into()),
        );
        assert_eq!(live_calls_for_deleted, 0, "deleted parent must cost 0 live probes");
        assert_eq!(del_res, vec![Some("acme/batch-svc".into())]);
    }

    #[test]
    fn validate_repo_rejects_injection_and_matches_case_insensitively() {
        assert_eq!(validate_repo("acme/widget-1.0").unwrap(), "acme/widget-1.0");
        for bad in [
            "",
            "acme",
            "/widget",
            "acme/",
            "a/b/c",
            "../widget",
            "acme/..",
            "./widget",
            "'a/b'OR'1'='1",
            "%/%",
            "acme/widget;drop",
            "acme/widget upstream/widget",
        ] {
            assert!(validate_repo(bad).is_err(), "{bad:?}");
        }
        assert!(matches_repo("Acme/Widget upstream/widget", "acme/widget"));
        assert!(!matches_repo("acme/widget2", "acme/widget"));
        assert!(!matches_repo("", "acme/widget"));
    }
}
