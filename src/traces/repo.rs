//! Resolve the source repository a session belongs to: the `owner/name` of its checkout's git
//! remotes, from the working directory its transcript recorded or (fail-closed) from local
//! filesystem paths its `tool_use` blocks touched.

use anyhow::{anyhow, Result};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

/// Maximum unique directories probed per session during `tool_use` path attribution.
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

/// Whether `s` is a clean local absolute path: starts at the filesystem root (not `-`, relative,
/// or a `//` / `\\` UNC network share), contains no control characters or `.` / `..` traversal
/// segments, and names at least one normal path component below root.
pub fn is_clean_local_abs_path(s: &str) -> bool {
    if s.is_empty()
        || s.starts_with('-')
        || s.starts_with("//")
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
                if prefix.kind().is_unc() {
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

/// Build a hardened `git -C <cwd>` command: rejects relative, leading-`-`, UNC, or control-char
/// paths, disables `core.fsmonitor` and repository hooks (`core.hooksPath=/dev/null`), and clears
/// ambient hook-inherited `GIT_*` environment variables.
fn git_cmd(cwd: &str) -> Option<Command> {
    if cwd.is_empty()
        || cwd.starts_with('-')
        || cwd.starts_with("//")
        || cwd.starts_with('\\')
        || cwd.chars().any(|c| c.is_control())
        || !Path::new(cwd).is_absolute()
    {
        return None;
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
    .env_remove("GIT_COMMON_DIR");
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
    pub blocks: Vec<AttributionBlock<'a>>,
}

/// Extract clean local absolute filesystem paths from a `tool_use` JSON payload:
/// - Direct path fields: `Path`, `path`, `TargetFile`, `file_path`, `DirectoryPath`, `SearchPath`, `cwd`
/// - Anchored `git -C <abs_path>` global options inside `CommandLine` / `command`.
///
/// Rejects relative paths, leading `-`, `//` or `\\` UNC/network shares, control chars, and `.`/`..`.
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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ProbeKey {
    LiveDir(PathBuf),
    DeletedPath(PathBuf),
}

/// Infer authoritative `owner/name` repository attributions for unresolved turns in a single
/// session from `tool_use` filesystem paths, enforcing strict cross-repo isolation:
///
/// - Caps unique directory probes at [`MAX_TOOL_DIR_PROBES`] (32) per session.
/// - If no `tool_use` path resolves to a repository, attributes nothing (returns all `None`).
/// - If across the entire session (combining any already-resolved turn repos + `tool_use` repos)
///   all resolved paths map to **exactly 1** distinct repo `R`, every unresolved turn gets `Some(R)`.
/// - If the session touches **>1** distinct repos, each user turn-group is evaluated independently:
///   groups resolving to **exactly 1** repo `R_i` attribute their unresolved turns to `Some(R_i)`;
///   groups resolving to `0` or `>1` repos fail closed (`None` -> `""`, local-only).
pub fn infer_turn_repos_from_tool_use(
    turns: &[AttributionTurn<'_>],
    resolve_live_dir: impl FnMut(&Path) -> Option<String>,
    resolve_deleted_path: impl FnMut(&Path) -> Option<String>,
) -> Vec<Option<String>> {
    infer_turn_repos_from_tool_use_with_prior(turns, &[], resolve_live_dir, resolve_deleted_path)
}

/// Like [`infer_turn_repos_from_tool_use`], also seeding `prior_session_repos` (already-stored
/// repository tokens from other turns of the same session) into the session-wide distinct repo set
/// so multi-repo sessions stay isolated during partial repair.
pub fn infer_turn_repos_from_tool_use_with_prior(
    turns: &[AttributionTurn<'_>],
    prior_session_repos: &[String],
    mut resolve_live_dir: impl FnMut(&Path) -> Option<String>,
    mut resolve_deleted_path: impl FnMut(&Path) -> Option<String>,
) -> Vec<Option<String>> {
    let mut result = vec![None; turns.len()];
    if turns.is_empty() || turns.iter().all(|t| t.resolved_repo.is_some()) {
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
    for prior in prior_session_repos {
        for token in prior.split_whitespace() {
            if let Ok(valid) = validate_repo(token) {
                session_repos
                    .entry(valid.to_ascii_lowercase())
                    .or_insert_with(|| valid.to_string());
            }
        }
    }
    let mut group_repos: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); num_groups];
    let mut any_tool_use_resolved = false;
    let mut probed: HashMap<ProbeKey, Option<String>> = HashMap::new();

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
        if let Some(existing) = turn.resolved_repo {
            if !existing.trim().is_empty() {
                record_repo(existing, grp, &mut session_repos, &mut group_repos);
            }
        }
        for block in &turn.blocks {
            if block.block_type != "tool_use" {
                continue;
            }
            for raw_path in extract_tool_use_paths(block.text) {
                let p = Path::new(&raw_path);
                let resolved = probe_extracted_path(p, &mut probed, &mut resolve_live_dir, &mut resolve_deleted_path);
                if let Some(repo) = resolved {
                    if validate_repo(&repo).is_ok() {
                        any_tool_use_resolved = true;
                        record_repo(&repo, grp, &mut session_repos, &mut group_repos);
                    }
                }
            }
        }
    }

    if !any_tool_use_resolved {
        return result;
    }

    if session_repos.len() == 1 {
        let sole_repo = session_repos.values().next().expect("len == 1").clone();
        for (idx, turn) in turns.iter().enumerate() {
            if turn.resolved_repo.is_none_or(|r| r.trim().is_empty()) {
                result[idx] = Some(sole_repo.clone());
            }
        }
    } else if session_repos.len() > 1 {
        for (idx, turn) in turns.iter().enumerate() {
            if turn.resolved_repo.is_none_or(|r| r.trim().is_empty()) {
                let grp = group_of_turn[idx];
                if group_repos[grp].len() == 1 {
                    let grp_repo = group_repos[grp].values().next().expect("len == 1").clone();
                    result[idx] = Some(grp_repo);
                }
                // 0 or >1 repos in this turn-group -> fail closed (`None` -> `""`).
            }
        }
    }

    result
}

fn probe_extracted_path(
    p: &Path,
    probed: &mut HashMap<ProbeKey, Option<String>>,
    resolve_live_dir: &mut impl FnMut(&Path) -> Option<String>,
    resolve_deleted_path: &mut impl FnMut(&Path) -> Option<String>,
) -> Option<String> {
    if p.exists() {
        let dir = if p.is_dir() { p } else { p.parent()? };
        let key = ProbeKey::LiveDir(dir.to_path_buf());
        if let Some(cached) = probed.get(&key) {
            return cached.clone();
        }
        if probed.len() >= MAX_TOOL_DIR_PROBES {
            return None;
        }
        let res = resolve_live_dir(dir);
        probed.insert(key, res.clone());
        return res;
    }

    let parent = p.parent()?;
    if parent.is_dir() {
        // Parent exists on disk: either `p` was a deleted file inside a live git checkout, or `p`
        // itself was the root of a deleted worktree inside a non-git parent directory.
        let parent_key = ProbeKey::LiveDir(parent.to_path_buf());
        let live_res = if let Some(cached) = probed.get(&parent_key) {
            cached.clone()
        } else if probed.len() < MAX_TOOL_DIR_PROBES {
            let r = resolve_live_dir(parent);
            probed.insert(parent_key, r.clone());
            r
        } else {
            None
        };
        if live_res.is_some() {
            return live_res;
        }

        let del_key = ProbeKey::DeletedPath(p.to_path_buf());
        if let Some(cached) = probed.get(&del_key) {
            return cached.clone();
        }
        if probed.len() >= MAX_TOOL_DIR_PROBES {
            return None;
        }
        let res = resolve_deleted_path(p);
        probed.insert(del_key, res.clone());
        return res;
    }

    // `parent` itself is deleted, so multiple sibling files collapse onto one deleted directory probe.
    let del_dir_key = ProbeKey::DeletedPath(parent.to_path_buf());
    if let Some(cached) = probed.get(&del_dir_key) {
        return cached.clone();
    }
    if probed.len() >= MAX_TOOL_DIR_PROBES {
        return None;
    }
    let res = resolve_deleted_path(parent);
    probed.insert(del_dir_key, res.clone());
    res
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
    fn git_cmd_rejects_relative_dash_unc_and_control_paths() {
        for bad in [
            "",
            ".",
            "relative/repo",
            "-oProxyCommand=evil",
            "--upload-pack=evil",
            "//attacker.example/share/repo",
            "\\\\attacker.example\\share\\repo",
            "/tmp/bad\npath",
            "/tmp/bad\0path",
        ] {
            assert!(git_cmd(bad).is_none(), "git_cmd must reject {bad:?}");
        }
        assert!(git_cmd("/tmp/clean-repo").is_some());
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
        git(&["remote", "add", "upstream", "https://github.com/huggingface/funes.git"]);
        // Single remote without `origin` resolves cleanly.
        assert_eq!(
            origin_of_cwd(dir.path().to_str().unwrap()).as_deref(),
            Some("huggingface/funes")
        );
        // Two non-origin remotes are ambiguous -> None (fail closed).
        git(&["remote", "add", "mirror", "https://github.com/acme/funes.git"]);
        assert_eq!(origin_of_cwd(dir.path().to_str().unwrap()), None);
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
            std::fs::canonicalize(top).unwrap(),
            std::fs::canonicalize(dir.path()).unwrap()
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
            .map(|p| std::fs::canonicalize(p).unwrap())
            .collect();
        assert!(wts.contains(&std::fs::canonicalize(&primary).unwrap()), "{wts:?}");
        assert!(wts.contains(&std::fs::canonicalize(&linked).unwrap()), "{wts:?}");
    }

    #[test]
    fn extract_tool_use_paths_parses_anchored_git_and_rejects_unsafe_paths() {
        let json = serde_json::json!({
            "Path": "/work/repo-a/src/lib.rs",
            "TargetFile": "//evil.example/share/a.rs",
            "DirectoryPath": "relative/dir",
            "SearchPath": "/work/repo-a/../escaped",
            "CommandLine": "echo 'git -C /work/ignored status' && PATH=/bin git -c core.hooksPath=/dev/null -C '/work/repo b' commit -m 'from git -C /work/msg-ignored'",
        })
        .to_string();
        let got = extract_tool_use_paths(&json);
        assert_eq!(
            got,
            vec!["/work/repo-a/src/lib.rs".to_string(), "/work/repo b".to_string()]
        );
    }

    #[test]
    fn infer_turn_repos_isolates_multi_repo_sessions_and_caps_probes() {
        let tmp = tempfile::tempdir().unwrap();
        let dir_a = tmp.path().join("repo-a");
        let dir_b = tmp.path().join("repo-b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        let file_a = dir_a.join("a.rs");
        let file_b = dir_b.join("b.rs");
        std::fs::write(&file_a, "fn a() {}").unwrap();
        std::fs::write(&file_b, "fn b() {}").unwrap();

        let a_str = dir_a.clone();
        let b_str = dir_b.clone();
        let resolve_live = |p: &Path| -> Option<String> {
            if p.starts_with(&a_str) {
                Some("acme/repo-a".into())
            } else if p.starts_with(&b_str) {
                Some("acme/repo-b".into())
            } else {
                None
            }
        };

        // 1. Single-repo session: pathless follow-up turns inherit the sole resolved repo.
        let tool_a = serde_json::json!({"Path": file_a.to_str().unwrap()}).to_string();
        let single = vec![
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "fix repo-a",
                }],
            },
            AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &tool_a,
                }],
            },
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "looks good, thanks",
                }],
            },
        ];
        assert_eq!(
            infer_turn_repos_from_tool_use(&single, resolve_live, |_| None),
            vec![
                Some("acme/repo-a".into()),
                Some("acme/repo-a".into()),
                Some("acme/repo-a".into()),
            ]
        );

        // 2. Multi-repo session: Group 0 -> repo-a (including Claude-style user tool_result!),
        //    Group 1 -> repo-b, Group 2 (touches both) -> None, Group 3 (0 paths) -> None.
        let tool_b = serde_json::json!({"TargetFile": file_b.to_str().unwrap()}).to_string();
        let multi = vec![
            // Group 0: repo-a + Claude-style role="user" tool_result + assistant reply
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "inspect repo-a",
                }],
            },
            AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &tool_a,
                }],
            },
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "tool_result",
                    text: "fn a() {}",
                }],
            },
            AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "inspected repo-a",
                }],
            },
            // Group 1: repo-b
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "inspect repo-b",
                }],
            },
            AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "tool_use",
                    text: &tool_b,
                }],
            },
            // Group 2: mixed (touches both repo-a and repo-b) -> MUST fail closed!
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "compare both",
                }],
            },
            AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                blocks: vec![
                    AttributionBlock {
                        block_type: "tool_use",
                        text: &tool_a,
                    },
                    AttributionBlock {
                        block_type: "tool_use",
                        text: &tool_b,
                    },
                ],
            },
            // Group 3: 0 paths -> MUST fail closed!
            AttributionTurn {
                role: "user",
                resolved_repo: None,
                blocks: vec![AttributionBlock {
                    block_type: "text",
                    text: "summarize",
                }],
            },
        ];
        assert_eq!(
            infer_turn_repos_from_tool_use(&multi, resolve_live, |_| None),
            vec![
                Some("acme/repo-a".into()),
                Some("acme/repo-a".into()),
                Some("acme/repo-a".into()),
                Some("acme/repo-a".into()),
                Some("acme/repo-b".into()),
                Some("acme/repo-b".into()),
                None,
                None,
                None,
            ]
        );

        // 3. Unique directory probes capped at MAX_TOOL_DIR_PROBES (32).
        let mut tool_blocks_text = Vec::new();
        for i in 0..45 {
            let sub = tmp.path().join(format!("non-git-{i}"));
            std::fs::create_dir_all(&sub).unwrap();
            tool_blocks_text.push(serde_json::json!({"DirectoryPath": sub.to_str().unwrap()}).to_string());
        }
        let blocks: Vec<AttributionBlock<'_>> = tool_blocks_text
            .iter()
            .map(|t| AttributionBlock {
                block_type: "tool_use",
                text: t.as_str(),
            })
            .collect();
        let mut probe_calls = 0usize;
        let _ = infer_turn_repos_from_tool_use(
            &[AttributionTurn {
                role: "assistant",
                resolved_repo: None,
                blocks,
            }],
            |_| {
                probe_calls += 1;
                None
            },
            |_| None,
        );
        assert_eq!(probe_calls, MAX_TOOL_DIR_PROBES);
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
