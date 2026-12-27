//! Resolve the source repository a session belongs to: the `owner/name` of its checkout's git
//! remotes, from the working directory its transcript recorded.

use anyhow::{anyhow, Result};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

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

/// Normalize a git remote URL to its `owner/name` identity — scheme, host, and a trailing `.git`
/// stripped, taking the last two path segments. Handles ssh (`git@host:owner/name.git`) and https
/// (`https://host/owner/name`, `https://host/datasets/owner/name`). `None` without a path.
fn identity(url: &str) -> Option<String> {
    // Trailing slashes first, then `.git` — a `…/name.git/` URL must still shed `.git`.
    let u = url.trim().trim_end_matches('/');
    let u = u.strip_suffix(".git").unwrap_or(u);
    let path = if let Some((_, rest)) = u.split_once("://") {
        rest.split_once('/').map(|(_, p)| p)? // host/owner/name… → owner/name…
    } else if let Some((_, rest)) = u.split_once(':') {
        rest // ssh host:owner/name → owner/name
    } else {
        return None;
    };
    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    (segs.len() >= 2).then(|| format!("{}/{}", segs[segs.len() - 2], segs[segs.len() - 1]))
}

/// Build a `git -C <cwd>` command with hook-inherited `GIT_DIR` / `GIT_WORK_TREE` /
/// `GIT_INDEX_FILE` cleared so explicit paths always query that checkout rather than an ambient
/// git hook's repo.
fn git_cmd(cwd: &str) -> Command {
    let mut cmd = Command::new("git");
    cmd.args(["-C", cwd])
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE");
    cmd
}

/// The `owner/name` identities every git remote of the checkout at `cwd` names — space-joined,
/// deduped, sorted. Any remote counts, so a fork's `upstream` is included alongside its `origin`.
/// Empty when `cwd` isn't a resolvable git checkout (gone, not a repo, or git unavailable).
pub fn of_cwd(cwd: &str) -> String {
    if !Path::new(cwd).is_dir() {
        return String::new();
    }
    let Ok(out) = git_cmd(cwd).args(["remote", "-v"]).output() else {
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
    if let Ok(out) = git_cmd(cwd).args(["remote", "get-url", "origin"]).output() {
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
    let out = git_cmd(cwd).args(["rev-parse", "--show-toplevel"]).output().ok()?;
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
    p.is_dir().then_some(p)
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
        assert_eq!(identity("garbage"), None);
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
