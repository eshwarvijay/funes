//! What this host pushed to each remote memory: the chunk ids it has seen there, one receipt per
//! remote under funes's home, alongside quarantined secret-held chunk ids (`.held/`) and bounded-TTL
//! manifest verification stamps (`.verified/`). Kept on this host only: a shared remote's rows from
//! other hosts say nothing about what this host still owes it.

use super::{dataset, lock};
use super::{Memory, MemoryState};
use crate::repo_map::RepoMap;
use crate::{config, home};
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

/// Time-to-live (30 minutes) for a `.verified/<uri>` stamp before `--if-ahead` re-checks the
/// remote manifest version.
pub(crate) const VERIFIED_TTL_SECS: i64 = 30 * 60;

/// Bounded-TTL manifest verification stamp confirming `memory_uri` still holds its expected state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct VerifiedStamp {
    pub remote_version: u64,
    pub row_count: u64,
    pub verified_at_epoch_secs: i64,
}

impl VerifiedStamp {
    /// Whether this stamp is still within [`VERIFIED_TTL_SECS`] at `now_epoch_secs` (failing
    /// closed on future timestamps from clock rollback or integer overflow).
    pub(crate) fn is_fresh_at(&self, now_epoch_secs: i64) -> bool {
        now_epoch_secs
            .checked_sub(self.verified_at_epoch_secs)
            .is_some_and(|elapsed| (0..=VERIFIED_TTL_SECS).contains(&elapsed))
    }

    /// Whether this stamp is currently fresh against `Utc::now()`.
    pub(crate) fn is_fresh(&self) -> bool {
        self.is_fresh_at(Utc::now().timestamp())
    }
}

/// The receipt for `memory_uri`.
fn path(memory_uri: &str) -> PathBuf {
    home::pushed_dir().join(sanitize(memory_uri))
}

/// The held-secret quarantine set for `memory_uri`.
fn held_path(memory_uri: &str) -> PathBuf {
    home::pushed_held_dir().join(sanitize(memory_uri))
}

/// The manifest verification stamp for `memory_uri`.
fn verified_path(memory_uri: &str) -> PathBuf {
    home::pushed_verified_dir().join(sanitize(memory_uri))
}

/// The file a push to `memory_uri` locks for its whole run — not the receipt's lock, which
/// [`record`] takes per write.
pub(crate) fn push_lock_path(memory_uri: &str) -> PathBuf {
    home::pushed_dir()
        .join(".locks")
        .join(format!("{}.push", sanitize(memory_uri)))
}

pub(crate) fn read_regular_string_no_follow(path: &Path) -> Result<Option<String>> {
    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::OpenOptionsExt as _;
        match File::options()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                bail!("refusing symlink receipt file {}", path.display());
            }
            Err(e) => return Err(e).with_context(|| format!("opening {}", path.display())),
        }
    };
    #[cfg(not(unix))]
    let mut file = {
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                bail!("refusing symlink receipt file {}", path.display());
            }
            Ok(meta) if !meta.file_type().is_file() => {
                bail!("refusing non-regular receipt file {}", path.display());
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e).with_context(|| format!("inspecting {}", path.display())),
        }
        File::open(path).with_context(|| format!("opening {}", path.display()))?
    };
    let meta = file.metadata().with_context(|| format!("stat {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("refusing non-regular receipt file {}", path.display());
    }
    let mut text = String::new();
    file.read_to_string(&mut text)
        .with_context(|| format!("reading {}", path.display()))?;
    Ok(Some(text))
}

fn ensure_not_symlink_or_non_regular(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            bail!("refusing symlink receipt file {}", path.display());
        }
        Ok(meta) if !meta.file_type().is_file() => {
            bail!("refusing non-regular receipt file {}", path.display());
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("inspecting {}", path.display())),
    }
}

fn load_from(path: &Path) -> Option<HashSet<String>> {
    let text = read_regular_string_no_follow(path).ok()??;
    Some(
        text.lines()
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect(),
    )
}

/// The chunk ids this host has seen on `memory_uri`; `None` when it never pushed there.
pub(crate) fn load(memory_uri: &str) -> Option<HashSet<String>> {
    load_from(&path(memory_uri))
}

/// The chunk ids held back by the secret gate on `memory_uri`; `None` when none are quarantined.
pub(crate) fn load_held(memory_uri: &str) -> Option<HashSet<String>> {
    load_from(&held_path(memory_uri))
}

/// [`held_before`], from the receipt at `path`.
fn held_before_at(path: &Path) -> bool {
    load_from(path).is_some_and(|pushed| !pushed.is_empty())
}

/// Whether `memory_uri` has held chunks from this host before: its receipt exists and is not empty.
pub(crate) fn held_before(memory_uri: &str) -> bool {
    held_before_at(&path(memory_uri))
}

fn lock_sibling_for(path: &Path) -> Result<lock::FileLock> {
    let dir = path.parent().context("push receipt has no parent directory")?;
    let home_root = home::dir();
    let home_existed = home_root.exists();
    let pushed_root = home::pushed_dir();
    let pushed_existed = pushed_root.exists();
    std::fs::create_dir_all(dir).context("creating the push receipt directory")?;
    if dir.starts_with(&home_root) && !home_existed {
        config::set_private_dir_perms(&home_root);
    }
    if dir.starts_with(&pushed_root) && !pushed_existed {
        config::set_private_dir_perms(&pushed_root);
    }
    config::set_private_dir_perms(dir);

    let lock_dir = dir.join(".locks");
    std::fs::create_dir_all(&lock_dir).context("creating the push receipt lock directory")?;
    config::set_private_dir_perms(&lock_dir);
    let lock_path = lock_dir.join(path.file_name().context("push receipt has no file name")?);
    lock::lock_regular_file_no_follow(&lock_path)
}

fn write_sorted_set(path: &Path, set: HashSet<String>) -> Result<()> {
    ensure_not_symlink_or_non_regular(path)?;
    let dir = path.parent().context("push receipt has no parent directory")?;
    let mut ids: Vec<_> = set.into_iter().collect();
    ids.sort_unstable();
    let mut temp = tempfile::NamedTempFile::new_in(dir).context("creating a push receipt")?;
    for id in ids {
        writeln!(temp, "{id}").context("writing the push receipt")?;
    }
    temp.flush().context("flushing the push receipt")?;
    config::set_private_file_perms(temp.path());
    temp.persist(path)
        .map_err(|e| anyhow::Error::new(e.error).context("saving the push receipt"))?;
    Ok(())
}

fn record_at<'a>(path: &Path, ids: impl IntoIterator<Item = &'a String>) -> Result<()> {
    let _lock = lock_sibling_for(path)?;
    ensure_not_symlink_or_non_regular(path)?;
    let mut pushed = match read_regular_string_no_follow(path)? {
        Some(text) => text
            .lines()
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect::<HashSet<_>>(),
        None => HashSet::new(),
    };
    let before = pushed.len();
    pushed.extend(ids.into_iter().cloned());
    if pushed.len() == before && path.is_file() {
        return Ok(());
    }
    write_sorted_set(path, pushed)
}

fn replace_at<'a>(path: &Path, ids: impl IntoIterator<Item = &'a String>) -> Result<()> {
    let _lock = lock_sibling_for(path)?;
    let next: HashSet<String> = ids.into_iter().cloned().collect();
    write_sorted_set(path, next)
}

fn remove_from_at<'a>(path: &Path, ids: impl IntoIterator<Item = &'a String>) -> Result<()> {
    if !path.exists() && std::fs::symlink_metadata(path).is_err() {
        return Ok(());
    }
    let _lock = lock_sibling_for(path)?;
    ensure_not_symlink_or_non_regular(path)?;
    let Some(text) = read_regular_string_no_follow(path)? else {
        return Ok(());
    };
    let mut current: HashSet<String> = text.lines().filter(|l| !l.is_empty()).map(str::to_string).collect();
    let before = current.len();
    for id in ids {
        current.remove(id);
    }
    if current.is_empty() {
        match std::fs::remove_file(path) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e).with_context(|| format!("removing {}", path.display())),
        }
    }
    if current.len() == before {
        return Ok(());
    }
    write_sorted_set(path, current)
}

fn clear_at(path: &Path) -> Result<()> {
    if std::fs::symlink_metadata(path).is_err() {
        return Ok(());
    }
    let _lock = lock_sibling_for(path)?;
    ensure_not_symlink_or_non_regular(path)?;
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("removing {}", path.display())),
    }
}

/// Add `ids` to the receipt of `memory_uri`.
pub(crate) fn record<'a>(memory_uri: &str, ids: impl IntoIterator<Item = &'a String>) -> Result<()> {
    record_at(&path(memory_uri), ids)
}

/// Replace the receipt of `memory_uri` with `ids` (used when refreshing a rolled-back remote).
pub(crate) fn replace<'a>(memory_uri: &str, ids: impl IntoIterator<Item = &'a String>) -> Result<()> {
    replace_at(&path(memory_uri), ids)
}

/// Clear the receipt of `memory_uri` (used when a remote was wiped to empty).
pub(crate) fn clear(memory_uri: &str) -> Result<()> {
    clear_at(&path(memory_uri))
}

/// Record `ids` in the secret-held quarantine set of `memory_uri`.
pub(crate) fn record_held<'a>(memory_uri: &str, ids: impl IntoIterator<Item = &'a String>) -> Result<()> {
    record_at(&held_path(memory_uri), ids)
}

/// Remove `ids` from the secret-held quarantine set of `memory_uri` once they are pushed cleanly.
pub(crate) fn remove_held<'a>(memory_uri: &str, ids: impl IntoIterator<Item = &'a String>) -> Result<()> {
    remove_from_at(&held_path(memory_uri), ids)
}

/// Clear the secret-held quarantine set of `memory_uri`.
#[allow(dead_code)]
pub(crate) fn clear_held(memory_uri: &str) -> Result<()> {
    clear_at(&held_path(memory_uri))
}

/// Clear every remote's `.held` quarantine set (called after `funes scrub` rewrites or verifies
/// the local memory).
pub(crate) fn clear_all_held() -> Result<()> {
    let dir = home::pushed_held_dir();
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", dir.display())),
    };
    for entry in entries {
        let entry = entry.with_context(|| format!("iterating {}", dir.display()))?;
        let p = entry.path();
        let meta = std::fs::symlink_metadata(&p).with_context(|| format!("inspecting {}", p.display()))?;
        if meta.file_type().is_dir() {
            continue;
        }
        clear_at(&p)?;
    }
    Ok(())
}

fn load_verified_at(path: &Path) -> Option<VerifiedStamp> {
    let text = read_regular_string_no_follow(path).ok()??;
    serde_json::from_str(&text).ok()
}

fn record_verified_at(path: &Path, stamp: VerifiedStamp) -> Result<()> {
    let _lock = lock_sibling_for(path)?;
    ensure_not_symlink_or_non_regular(path)?;
    let dir = path.parent().context("verified stamp has no parent directory")?;
    let mut temp = tempfile::NamedTempFile::new_in(dir).context("creating verified stamp")?;
    let body = serde_json::to_string(&stamp).context("serializing verified stamp")?;
    writeln!(temp, "{body}").context("writing verified stamp")?;
    temp.flush().context("flushing verified stamp")?;
    config::set_private_file_perms(temp.path());
    temp.persist(path)
        .map_err(|e| anyhow::Error::new(e.error).context("saving verified stamp"))?;
    Ok(())
}

/// Load the `.verified/<uri>` manifest stamp for `memory_uri`, if present and valid.
pub(crate) fn load_verified(memory_uri: &str) -> Option<VerifiedStamp> {
    load_verified_at(&verified_path(memory_uri))
}

/// Record a fresh `.verified/<uri>` stamp for `memory_uri`.
pub(crate) fn record_verified(memory_uri: &str, remote_version: u64, row_count: u64) -> Result<()> {
    record_verified_at(
        &verified_path(memory_uri),
        VerifiedStamp {
            remote_version,
            row_count,
            verified_at_epoch_secs: Utc::now().timestamp(),
        },
    )
}

/// Clear the `.verified/<uri>` stamp for `memory_uri`.
pub(crate) fn clear_verified(memory_uri: &str) -> Result<()> {
    clear_at(&verified_path(memory_uri))
}

/// The local sessions holding rows `memory_uri` lacks, by this host's receipt.
/// When `repo` is `Some`, only local sessions carrying chunks whose authoritative push repository
/// matches `repo` are considered owed.
/// Empty when nothing is owed, including when this host never pushed there or has nothing indexed.
pub(crate) async fn owed_sessions_for(memory_uri: &str, repo: Option<&str>) -> Result<HashSet<String>> {
    let Some(pushed_ids) = load(memory_uri) else {
        return Ok(HashSet::new());
    };
    let MemoryState::Ready(local) = Memory::local().state().await? else {
        return Ok(HashSet::new());
    };
    let repo_map = RepoMap::load().unwrap_or_default();
    let by_session = match repo {
        Some(r) => dataset::ids_by_session_for_push_repo(&local, r, &repo_map).await?,
        None => dataset::ids_by_session(&local).await?,
    };
    Ok(by_session
        .into_iter()
        .filter(|(_, ids)| ids.iter().any(|id| !pushed_ids.contains(id)))
        .map(|(session, _)| session)
        .collect())
}

/// The local sessions holding rows `memory_uri` lacks, by this host's receipt.
/// Empty when nothing is owed, including when this host never pushed there or has nothing indexed.
#[allow(dead_code)]
pub(crate) async fn owed_sessions(memory_uri: &str) -> Result<HashSet<String>> {
    owed_sessions_for(memory_uri, None).await
}

/// Whether this host still owes `memory_uri` rows of `session_id` — reads that one session's ids,
/// not the whole local memory. When `repo` is `Some`, only rows belonging to `repo` count.
pub(crate) async fn owes_session_for(memory_uri: &str, session_id: &str, repo: Option<&str>) -> Result<bool> {
    let Some(pushed_ids) = load(memory_uri) else {
        return Ok(false);
    };
    let MemoryState::Ready(local) = Memory::local().state().await? else {
        return Ok(false);
    };
    let repo_map = RepoMap::load().unwrap_or_default();
    let ids = match repo {
        Some(r) => dataset::ids_for_session_and_push_repo(&local, session_id, r, &repo_map).await?,
        None => dataset::ids(&local, Some(&dataset::eq("session_id", session_id))).await?,
    };
    Ok(!ids.is_subset(&pushed_ids))
}

/// Whether this host still owes `memory_uri` rows of `session_id`.
#[allow(dead_code)]
pub(crate) async fn owes_session(memory_uri: &str, session_id: &str) -> Result<bool> {
    owes_session_for(memory_uri, session_id, None).await
}

/// A memory URI as one path-safe file name.
fn sanitize(uri: &str) -> String {
    uri.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_receipt_is_an_atomic_growing_set() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("receipt");
        let first = ["b".to_string(), "a".to_string()];
        record_at(&path, &first).unwrap();
        let second = ["b".to_string(), "c".to_string()];
        record_at(&path, &second).unwrap();
        assert_eq!(
            load_from(&path).unwrap(),
            ["a", "b", "c"].into_iter().map(str::to_string).collect()
        );
        assert_eq!(std::fs::read_to_string(path).unwrap(), "a\nb\nc\n");
    }

    #[test]
    fn an_empty_receipt_does_not_make_a_known_host() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("receipt");
        assert!(!held_before_at(&path));
        // The receipt bootstrap of a push that then stops at the prompt writes an empty file.
        record_at(&path, std::iter::empty()).unwrap();
        assert!(path.is_file());
        assert!(!held_before_at(&path));
        record_at(&path, &["a".to_string()]).unwrap();
        assert!(held_before_at(&path));
    }

    #[test]
    fn concurrent_push_receipt_updates_do_not_lose_ids() {
        use std::sync::{Arc, Barrier};

        let dir = tempfile::tempdir().unwrap();
        let path = Arc::new(dir.path().join("receipt"));
        let writers = 16;
        let barrier = Arc::new(Barrier::new(writers));
        let threads: Vec<_> = (0..writers)
            .map(|i| {
                let path = Arc::clone(&path);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let id = format!("id-{i}");
                    barrier.wait();
                    record_at(&path, [&id]).unwrap();
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }

        let expected: HashSet<_> = (0..writers).map(|i| format!("id-{i}")).collect();
        assert_eq!(load_from(&path).unwrap(), expected);
    }

    #[test]
    fn a_push_locks_its_own_file_per_remote() {
        let uri = "hf://datasets/acme/kb";
        let receipt = path(uri);
        let receipt_lock = receipt.parent().unwrap().join(".locks").join(sanitize(uri));
        assert_ne!(push_lock_path(uri), receipt);
        assert_ne!(push_lock_path(uri), receipt_lock);
        assert_ne!(push_lock_path(uri), push_lock_path("hf://datasets/acme/other"));
    }

    #[test]
    fn verified_stamp_enforces_thirty_minute_ttl_and_clock_skew() {
        let dir = tempfile::tempdir().unwrap();
        let vp = dir.path().join("verified");
        let stamp = VerifiedStamp {
            remote_version: 7,
            row_count: 120,
            verified_at_epoch_secs: 10_000,
        };
        record_verified_at(&vp, stamp).unwrap();
        let loaded = load_verified_at(&vp).unwrap();
        assert_eq!(loaded, stamp);
        assert!(loaded.is_fresh_at(10_000));
        assert!(loaded.is_fresh_at(10_000 + VERIFIED_TTL_SECS));
        assert!(!loaded.is_fresh_at(10_000 + VERIFIED_TTL_SECS + 1));
        assert!(!loaded.is_fresh_at(9_999), "clock rollback fails closed");
    }

    #[test]
    fn held_set_supports_record_remove_and_clear() {
        let dir = tempfile::tempdir().unwrap();
        let hp = dir.path().join("held");
        record_at(&hp, [&"h1".to_string(), &"h2".to_string()]).unwrap();
        assert_eq!(
            load_from(&hp).unwrap(),
            ["h1", "h2"].into_iter().map(str::to_string).collect()
        );
        remove_from_at(&hp, [&"h1".to_string()]).unwrap();
        assert_eq!(load_from(&hp).unwrap(), ["h2".to_string()].into_iter().collect());
        remove_from_at(&hp, [&"h2".to_string()]).unwrap();
        assert!(load_from(&hp).is_none());
    }
}
