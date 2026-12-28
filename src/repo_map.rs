//! Durable host-local worktree lease map at `$FUNES_HOME/repo-map.json`.
//!
//! Ephemeral git worktrees are often deleted before background agent hooks drain their spools,
//! turning `repo::of_cwd` on a dead path into `""`. Recording each live checkout's authoritative
//! `origin_of_cwd` under `$FUNES_HOME/repo-map.json` (guarded by `$FUNES_HOME/repo-map.lock` with
//! zero `MemoryLock` dependency) lets `funes` attribute deleted worktree paths safely without
//! altering the `.funes.jsonl` wire schema.

use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};

use crate::config;
use crate::home;
use crate::memory::lock::{self, FileLock};
use crate::traces::repo;

/// Schema version of `$FUNES_HOME/repo-map.json`.
pub const FORMAT_VERSION: u32 = 1;

/// Maximum entries retained in `$FUNES_HOME/repo-map.json` before LRU eviction by `updated_at`.
pub const MAX_ENTRIES: usize = 10_000;

/// Hard upper bound on `$FUNES_HOME/repo-map.json` size (4 MiB).
const MAX_REPO_MAP_BYTES: u64 = 4 * 1024 * 1024;

/// Bounded wait for `$FUNES_HOME/repo-map.lock` (micro-lock held only during local JSON I/O).
const LOCK_WAIT: Duration = Duration::from_millis(500);

/// Single worktree lease entry in `$FUNES_HOME/repo-map.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoMapEntry {
    pub repo: String,
    pub created_at: String,
    pub updated_at: String,
}

/// Serialized `$FUNES_HOME/repo-map.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoMap {
    pub version: u32,
    #[serde(default)]
    pub entries: BTreeMap<String, RepoMapEntry>,
}

impl Default for RepoMap {
    fn default() -> Self {
        Self {
            version: FORMAT_VERSION,
            entries: BTreeMap::new(),
        }
    }
}

/// Normalize a clean local absolute path into its canonical key string (without trailing slashes).
pub fn normalize_abs_key(path: &Path) -> Result<String> {
    let raw = path
        .to_str()
        .ok_or_else(|| anyhow!("worktree path is not valid UTF-8: {}", path.display()))?;
    if !repo::is_clean_local_abs_path(raw) {
        bail!(
            "refusing unsafe or non-absolute worktree path {:?}: expected a clean local absolute path",
            raw
        );
    }
    let normalized: PathBuf = path.components().collect();
    let key = normalized
        .to_str()
        .ok_or_else(|| anyhow!("worktree path is not valid UTF-8: {}", normalized.display()))?
        .to_string();
    if !repo::is_clean_local_abs_path(&key) {
        bail!("refusing unsafe worktree path {:?}", key);
    }
    Ok(key)
}

/// Derive the logical worktree root path corresponding to `canonical_top` when `probed_path`
/// enters through a symlinked parent prefix (such as macOS `/var/folders/…` -> `/private/var/folders/…`).
pub fn logical_top_level(probed_path: &Path, canonical_top: &Path) -> Option<PathBuf> {
    if !probed_path.is_absolute() {
        return None;
    }
    let canonical_probed = repo::canonicalize_local(probed_path).ok()?;
    let rel = canonical_probed.strip_prefix(canonical_top).ok()?;
    let depth = rel.components().filter(|c| matches!(c, Component::Normal(_))).count();
    let mut logical = PathBuf::new();
    for comp in probed_path.components() {
        logical.push(comp.as_os_str());
    }
    for _ in 0..depth {
        if !logical.pop() {
            return None;
        }
    }
    let logical_str = logical.to_str()?;
    if !repo::is_clean_local_abs_path(logical_str) {
        return None;
    }
    (repo::canonicalize_local(&logical).ok().as_deref() == Some(canonical_top)).then_some(logical)
}

impl RepoMap {
    /// Load `$FUNES_HOME/repo-map.json` under `$FUNES_HOME/repo-map.lock` (returning an empty map
    /// if the file does not exist yet). Invalid entries are dropped on read.
    pub fn load() -> Result<Self> {
        Self::load_at(&home::repo_map_file(), &home::repo_map_lock_file())
    }

    /// Load `map_path` guarded by `lock_path`.
    pub fn load_at(map_path: &Path, lock_path: &Path) -> Result<Self> {
        if !map_path.exists() {
            // Still check symlink_metadata in case `map_path` is a dangling symlink!
            if let Ok(meta) = std::fs::symlink_metadata(map_path) {
                if meta.file_type().is_symlink() {
                    bail!("refusing symlink repo map {}", map_path.display());
                }
            }
            return Ok(Self::default());
        }
        let _guard = acquire_map_lock(lock_path)?;
        read_unlocked(map_path)
    }

    /// Record one or more pre-verified worktree root `paths` mapped to authoritative `repo`
    /// (`origin_of_cwd`), atomically overwriting `repo`, `created_at`, and `updated_at` on path
    /// reuse and evicting the oldest `updated_at` entries past [`MAX_ENTRIES`].
    pub fn record_paths(paths: &[PathBuf], repo_id: &str) -> Result<usize> {
        Self::record_paths_at(&home::repo_map_file(), &home::repo_map_lock_file(), paths, repo_id)
    }

    /// Record `paths` into `map_path` guarded by `lock_path`.
    pub fn record_paths_at(map_path: &Path, lock_path: &Path, paths: &[PathBuf], repo_id: &str) -> Result<usize> {
        let validated_repo = repo::validate_repo(repo_id)?.to_string();
        let mut keys = Vec::new();
        for p in paths {
            let k = normalize_abs_key(p)?;
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        if keys.is_empty() {
            return Ok(0);
        }

        let _guard = acquire_map_lock(lock_path)?;
        let mut map = read_unlocked(map_path)?;
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        map.apply_keys(&keys, &validated_repo, &now);
        write_unlocked(map_path, &map)?;
        Ok(keys.len())
    }

    /// Update an in-memory `RepoMap` with the same overwrite and LRU rules as [`Self::record_paths`].
    pub fn insert_in_memory(&mut self, paths: &[PathBuf], repo_id: &str) -> Result<()> {
        let validated_repo = repo::validate_repo(repo_id)?.to_string();
        let mut keys = Vec::new();
        for p in paths {
            let k = normalize_abs_key(p)?;
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        self.apply_keys(&keys, &validated_repo, &now);
        Ok(())
    }

    fn apply_keys(&mut self, keys: &[String], validated_repo: &str, now: &str) {
        for key in keys {
            self.entries.insert(
                key.clone(),
                RepoMapEntry {
                    repo: validated_repo.to_string(),
                    created_at: now.to_string(),
                    updated_at: now.to_string(),
                },
            );
        }
        self.evict_lru();
    }

    fn evict_lru(&mut self) {
        if self.entries.len() <= MAX_ENTRIES {
            return;
        }
        let excess = self.entries.len() - MAX_ENTRIES;
        let mut by_age: Vec<(Option<DateTime<Utc>>, String, String)> = self
            .entries
            .iter()
            .map(|(k, v)| {
                let parsed = DateTime::parse_from_rfc3339(&v.updated_at)
                    .ok()
                    .map(|dt| dt.with_timezone(&Utc));
                (parsed, v.updated_at.clone(), k.clone())
            })
            .collect();
        by_age.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
        for (_, _, key) in by_age.into_iter().take(excess) {
            self.entries.remove(&key);
        }
    }

    /// Resolve a deleted working directory `cwd` against recorded worktree leases.
    ///
    /// Returns `None` if `cwd` still exists on disk, is not a clean local absolute path, or does
    /// not fall inside any recorded key by strict path-component boundary (`Path::starts_with`).
    /// Picks the longest matching key (`key.components().count()`). Never uses string prefix
    /// matching and never walks parent directories above a recorded key.
    pub fn resolve_deleted(&self, cwd: &str) -> Option<String> {
        if !repo::is_clean_local_abs_path(cwd) {
            return None;
        }
        let cwd_path = Path::new(cwd);
        if cwd_path.exists() {
            return None;
        }
        let mut best: Option<(usize, &str)> = None;
        for (key, entry) in &self.entries {
            if !repo::is_clean_local_abs_path(key) {
                continue;
            }
            let Ok(valid_repo) = repo::validate_repo(&entry.repo) else {
                continue;
            };
            let key_path = Path::new(key);
            if cwd_path.starts_with(key_path) {
                let depth = key_path.components().count();
                if best.is_none_or(|(best_depth, _)| depth > best_depth) {
                    best = Some((depth, valid_repo));
                }
            }
        }
        best.map(|(_, r)| r.to_string())
    }
}

/// Verify `checkout_dir` is a live git working tree with an unambiguous `origin` remote and
/// collect its canonical top-level, logical top-level, and linked worktree paths.
pub fn verified_live_checkout(checkout_dir: &Path) -> Result<(String, PathBuf, Vec<PathBuf>)> {
    if !checkout_dir.is_absolute() {
        bail!("worktree path must be absolute: {}", checkout_dir.display());
    }
    if !checkout_dir.is_dir() {
        bail!("{} is not an existing directory", checkout_dir.display());
    }
    let cwd_str = checkout_dir
        .to_str()
        .ok_or_else(|| anyhow!("path is not valid UTF-8: {}", checkout_dir.display()))?;
    let top = repo::top_level_of_cwd(cwd_str)
        .ok_or_else(|| anyhow!("{} is not inside a git working tree", checkout_dir.display()))?;
    let canonical_top =
        repo::canonicalize_local(&top).with_context(|| format!("canonicalizing git root {}", top.display()))?;
    let canonical_str = canonical_top
        .to_str()
        .ok_or_else(|| anyhow!("git root is not valid UTF-8: {}", canonical_top.display()))?;
    let origin = repo::origin_of_cwd(canonical_str).ok_or_else(|| {
        anyhow!(
            "{} has no `origin` git remote (or unambiguous single remote)",
            checkout_dir.display()
        )
    })?;
    let origin = repo::validate_repo(&origin)?.to_string();

    let mut paths = vec![canonical_top.clone()];
    if top != canonical_top {
        paths.push(top);
    }
    if let Some(logical) = logical_top_level(checkout_dir, &canonical_top) {
        if !paths.contains(&logical) {
            paths.push(logical);
        }
    }
    Ok((origin, canonical_top, paths))
}

fn acquire_map_lock(lock_path: &Path) -> Result<FileLock> {
    if let Some(parent) = lock_path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        config::set_private_dir_perms(parent);
    }
    match std::fs::symlink_metadata(lock_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            bail!("refusing symlink lock file {}", lock_path.display());
        }
        Ok(meta) if !meta.file_type().is_file() => {
            bail!("refusing non-regular lock file {}", lock_path.display());
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(anyhow!(e).context(format!("inspecting {}", lock_path.display()))),
    }
    let deadline = Instant::now() + LOCK_WAIT;
    loop {
        if let Some(guard) = lock::try_lock_regular_file_no_follow(lock_path)? {
            config::set_private_file_perms(lock_path);
            return Ok(guard);
        }
        if Instant::now() >= deadline {
            bail!("timed out waiting for {}", lock_path.display());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn open_repo_map_no_follow(path: &Path) -> Result<Option<std::fs::File>> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
        {
            Ok(f) => Ok(Some(f)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                bail!("refusing symlink repo map {}", path.display())
            }
            Err(e) => Err(anyhow!(e).context(format!("opening {}", path.display()))),
        }
    }
    #[cfg(not(unix))]
    {
        let meta = match std::fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(anyhow!(e).context(format!("inspecting {}", path.display()))),
        };
        if meta.file_type().is_symlink() {
            bail!("refusing symlink repo map {}", path.display());
        }
        if !meta.file_type().is_file() {
            bail!("refusing non-regular repo map {}", path.display());
        }
        std::fs::File::open(path)
            .map(Some)
            .with_context(|| format!("opening {}", path.display()))
    }
}

fn read_unlocked(path: &Path) -> Result<RepoMap> {
    let Some(file) = open_repo_map_no_follow(path)? else {
        return Ok(RepoMap::default());
    };
    let meta = file.metadata().with_context(|| format!("stat {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("refusing non-regular repo map {}", path.display());
    }
    if meta.len() > MAX_REPO_MAP_BYTES {
        bail!(
            "refusing oversized repo map {} (exceeds {} bytes)",
            path.display(),
            MAX_REPO_MAP_BYTES
        );
    }
    let mut buf = Vec::new();
    file.take(MAX_REPO_MAP_BYTES + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("reading {}", path.display()))?;
    if buf.len() as u64 > MAX_REPO_MAP_BYTES {
        bail!(
            "refusing oversized repo map {} (exceeds {} bytes)",
            path.display(),
            MAX_REPO_MAP_BYTES
        );
    }
    let text = String::from_utf8(buf).with_context(|| format!("{} must be valid UTF-8", path.display()))?;
    let mut parsed: RepoMap = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    if parsed.version != FORMAT_VERSION {
        bail!(
            "unsupported repo-map version {} in {} (expected {})",
            parsed.version,
            path.display(),
            FORMAT_VERSION
        );
    }
    // Sanitize on read: drop any entry with an unsafe key or invalid repo identifier.
    parsed
        .entries
        .retain(|key, entry| repo::is_clean_local_abs_path(key) && repo::validate_repo(&entry.repo).is_ok());
    Ok(parsed)
}

fn write_unlocked(path: &Path, map: &RepoMap) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        config::set_private_dir_perms(parent);
    }
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            bail!("refusing symlink repo map {}", path.display());
        }
        Ok(meta) if !meta.file_type().is_file() => {
            bail!("refusing non-regular repo map {}", path.display());
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(anyhow!(e).context(format!("inspecting {}", path.display()))),
    }

    let mut body = serde_json::to_string_pretty(map).context("serializing repo-map.json")?;
    body.push('\n');
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or_else(|| Path::new(".")))
        .context("creating temporary repo-map file")?;
    tmp.write_all(body.as_bytes())
        .context("writing temporary repo-map file")?;
    tmp.flush().context("flushing temporary repo-map file")?;
    config::set_private_file_perms(tmp.path());
    tmp.persist(path)
        .map_err(|e| anyhow!(e.error).context(format!("saving {}", path.display())))?;
    config::set_private_file_perms(path);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_component_boundary_longest_match_and_live_dir_exclusion() {
        let tmp = tempfile::tempdir().unwrap();
        let map_path = tmp.path().join("repo-map.json");
        let lock_path = tmp.path().join("repo-map.lock");

        let wt1 = tmp.path().join("wt").join("app-1");
        let wt10 = tmp.path().join("wt").join("app-10");
        let nested = wt1.join("submod");

        RepoMap::record_paths_at(&map_path, &lock_path, std::slice::from_ref(&wt1), "acme/app-one").unwrap();
        RepoMap::record_paths_at(&map_path, &lock_path, std::slice::from_ref(&nested), "acme/submod").unwrap();

        let loaded = RepoMap::load_at(&map_path, &lock_path).unwrap();
        // Exact match & subdirectory match on deleted path.
        assert_eq!(
            loaded.resolve_deleted(wt1.to_str().unwrap()).as_deref(),
            Some("acme/app-one")
        );
        assert_eq!(
            loaded
                .resolve_deleted(wt1.join("src/main.rs").to_str().unwrap())
                .as_deref(),
            Some("acme/app-one")
        );
        // Longest component match wins on nested keys.
        assert_eq!(
            loaded
                .resolve_deleted(nested.join("lib.rs").to_str().unwrap())
                .as_deref(),
            Some("acme/submod")
        );
        // Sibling `/wt/app-10` MUST NEVER match `/wt/app-1`!
        assert_eq!(loaded.resolve_deleted(wt10.to_str().unwrap()), None);
        // Parent `/wt` MUST NEVER match `/wt/app-1`!
        assert_eq!(loaded.resolve_deleted(tmp.path().join("wt").to_str().unwrap()), None);
        // Path traversal `/wt/app-1/../other` MUST NEVER match!
        let traversal = format!("{}/../other", wt1.display());
        assert_eq!(loaded.resolve_deleted(&traversal), None);

        // If the directory currently exists on disk, `resolve_deleted` MUST return `None`.
        std::fs::create_dir_all(&wt1).unwrap();
        assert_eq!(loaded.resolve_deleted(wt1.to_str().unwrap()), None);
    }

    #[test]
    fn rerecording_overwrites_repo_and_timestamps_and_stays_independent_of_memory_lock() {
        let tmp = tempfile::tempdir().unwrap();
        let mem_dir = tmp.path().join("memory");
        let map_path = tmp.path().join("repo-map.json");
        let lock_path = tmp.path().join("repo-map.lock");
        let slot = tmp.path().join("worktrees").join("slot-0");

        // Hold `store.lock` via `MemoryLock` while recording and reading `repo-map.json`.
        let _held_store_lock = crate::memory::lock::MemoryLock::acquire_in(&mem_dir).unwrap();

        let bad_traversal = format!("{}/../key", tmp.path().display());
        let bad_repo_key = tmp.path().join("clean-bad-repo");
        std::fs::write(
            &map_path,
            serde_json::json!({
                "version": 1,
                "entries": {
                    slot.to_str().unwrap(): {
                        "repo": "acme/old-service",
                        "created_at": "2020-01-01T00:00:00Z",
                        "updated_at": "2020-01-01T00:00:00Z"
                    },
                    bad_traversal: {
                        "repo": "acme/ok",
                        "created_at": "2020-01-01T00:00:00Z",
                        "updated_at": "2020-01-01T00:00:00Z"
                    },
                    bad_repo_key.to_str().unwrap(): {
                        "repo": "acme/bad repo",
                        "created_at": "2020-01-01T00:00:00Z",
                        "updated_at": "2020-01-01T00:00:00Z"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();

        let t0 = Instant::now();
        RepoMap::record_paths_at(&map_path, &lock_path, std::slice::from_ref(&slot), "acme/new-service").unwrap();
        assert!(t0.elapsed() < Duration::from_millis(200));

        let loaded = RepoMap::load_at(&map_path, &lock_path).unwrap();
        // Poisoned keys/repos were dropped on read/write.
        assert_eq!(loaded.entries.len(), 1);
        let entry = &loaded.entries[slot.to_str().unwrap()];
        assert_eq!(entry.repo, "acme/new-service");
        assert_ne!(entry.created_at, "2020-01-01T00:00:00Z");
        assert_eq!(entry.created_at, entry.updated_at);
    }

    #[test]
    fn rejects_invalid_repos_relative_paths_symlinks_and_evicts_lru_beyond_cap() {
        let tmp = tempfile::tempdir().unwrap();
        let map_path = tmp.path().join("repo-map.json");
        let lock_path = tmp.path().join("repo-map.lock");

        // Reject relative paths, filesystem roots (`/` and `C:\`), and space-joined multi-remotes.
        assert!(RepoMap::record_paths_at(&map_path, &lock_path, &[PathBuf::from("relative/wt")], "acme/app").is_err());
        assert!(RepoMap::record_paths_at(&map_path, &lock_path, &[PathBuf::from("/")], "acme/app").is_err());
        assert!(RepoMap::record_paths_at(&map_path, &lock_path, &[PathBuf::from(r"C:\")], "acme/app").is_err());
        assert!(RepoMap::record_paths_at(
            &map_path,
            &lock_path,
            &[tmp.path().join("wt")],
            "acme/fork upstream/orig"
        )
        .is_err());

        // LRU eviction beyond 10,000 entries drops the oldest `updated_at`.
        let mut map = RepoMap::default();
        map.entries.insert(
            "/wt/oldest".into(),
            RepoMapEntry {
                repo: "acme/oldest".into(),
                created_at: "2021-01-01T00:00:00Z".into(),
                updated_at: "2021-01-01T00:00:00Z".into(),
            },
        );
        for i in 0..MAX_ENTRIES {
            map.entries.insert(
                format!("/wt/recent-{i}"),
                RepoMapEntry {
                    repo: "acme/recent".into(),
                    created_at: "2026-06-01T00:00:00Z".into(),
                    updated_at: "2026-06-01T00:00:00Z".into(),
                },
            );
        }
        map.evict_lru();
        assert_eq!(map.entries.len(), MAX_ENTRIES);
        assert!(!map.entries.contains_key("/wt/oldest"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            RepoMap::record_paths_at(&map_path, &lock_path, &[tmp.path().join("ok")], "acme/ok").unwrap();
            let mode = std::fs::metadata(&map_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "repo-map.json must be 0600 on Unix, got {mode:o}");

            // Symlinked repo-map.json is refused on both load and write.
            let real = tmp.path().join("real.json");
            std::fs::rename(&map_path, &real).unwrap();
            std::os::unix::fs::symlink(&real, &map_path).unwrap();
            let load_err = RepoMap::load_at(&map_path, &lock_path).unwrap_err();
            assert!(format!("{load_err:#}").contains("symlink"), "{load_err:#}");
            let write_err =
                RepoMap::record_paths_at(&map_path, &lock_path, &[tmp.path().join("ok2")], "acme/ok").unwrap_err();
            assert!(format!("{write_err:#}").contains("symlink"), "{write_err:#}");

            // Symlink or FIFO at `repo-map.lock` is refused immediately without hanging!
            std::fs::remove_file(&map_path).unwrap();
            std::fs::remove_file(&lock_path).unwrap();
            std::os::unix::fs::symlink(&real, &lock_path).unwrap();
            assert!(RepoMap::record_paths_at(&map_path, &lock_path, &[tmp.path().join("ok3")], "acme/ok").is_err());
            std::fs::remove_file(&lock_path).unwrap();

            let c_fifo = std::ffi::CString::new(lock_path.to_str().unwrap()).unwrap();
            assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
            let fifo_err =
                RepoMap::record_paths_at(&map_path, &lock_path, &[tmp.path().join("ok3")], "acme/ok").unwrap_err();
            assert!(format!("{fifo_err:#}").contains("non-regular"), "{fifo_err:#}");
        }
    }
}
