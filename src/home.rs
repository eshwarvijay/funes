//! funes's home, `$FUNES_HOME` or `~/.funes`, and where it keeps each thing. The agent registry and
//! the install id live under `~/.funes` whatever the home, as their modules say.

use std::path::PathBuf;

/// The user's own home, the `~` of every path funes documents: `$HOME` on Unix, the user profile
/// on Windows, where `HOME` is a POSIX shell's convention rather than the system's and a process
/// started outside one would find another home, or none. `None` when the platform names none.
pub fn user() -> Option<PathBuf> {
    #[cfg(unix)]
    let home = std::env::var_os("HOME").map(PathBuf::from);
    #[cfg(windows)]
    let home = std::env::home_dir();
    home.filter(|home| !home.as_os_str().is_empty())
}

/// funes's home: `$FUNES_HOME`, else `~/.funes`.
pub fn dir() -> PathBuf {
    if let Ok(d) = std::env::var("FUNES_HOME") {
        return PathBuf::from(d);
    }
    user().unwrap_or_default().join(".funes")
}

/// The local memory. An earlier funes kept it at `<home>/store`, which is renamed here once, when
/// this path doesn't exist yet. Best-effort: a failed rename leaves the old memory unfound, which
/// reads as "no index yet".
pub fn memory_dir() -> PathBuf {
    let memory = dir().join("memory");
    let legacy = dir().join("store");
    if legacy.is_dir() && !memory.exists() {
        let _ = std::fs::rename(&legacy, &memory);
    }
    memory
}

/// Every integration's spool, one directory per integration id.
pub fn spool_root() -> PathBuf {
    dir().join("spool")
}

/// What this host pushed, one receipt per remote memory, and the locks of the pushes in flight.
pub fn pushed_dir() -> PathBuf {
    dir().join("pushed")
}

/// Chunk ids held back by the pre-publish secret gate per remote memory, cleared on `funes scrub`.
pub fn pushed_held_dir() -> PathBuf {
    pushed_dir().join(".held")
}

/// Bounded-TTL `(remote_version, row_count)` stamps confirming a remote still matches its receipt.
pub fn pushed_verified_dir() -> PathBuf {
    pushed_dir().join(".verified")
}

/// Background auto-sync state, single-flight locks, and rotated logs.
pub fn auto_sync_dir() -> PathBuf {
    dir().join("auto-sync")
}

/// The memory this host is bound to, as typed; absent when the host is local.
pub fn bound_file() -> PathBuf {
    dir().join("bound")
}

/// Optional per-host local configuration (`[gcs]`, `[remotes]`).
pub fn config_file() -> PathBuf {
    dir().join("config.toml")
}

/// Durable host-local map of worktree paths to their authoritative `owner/name` repository.
pub fn repo_map_file() -> PathBuf {
    dir().join("repo-map.json")
}

/// Advisory lock guarding concurrent reads and writes of `repo-map.json`.
pub fn repo_map_lock_file() -> PathBuf {
    dir().join("repo-map.lock")
}

/// Local read-through cache for immutable Lance files fetched from GCS (`gs://`).
pub fn gcs_cache_dir() -> PathBuf {
    dir().join("cache/gcs")
}

/// What indexing recorded of each source unit.
pub fn index_state_file() -> PathBuf {
    dir().join("state.json")
}

/// The source sessions the last indexing run left rows owed for.
pub fn index_coverage_file() -> PathBuf {
    dir().join("index-coverage.json")
}

/// The session sketches, cached.
pub fn sketch_cache_dir() -> PathBuf {
    dir().join("cache/session-sketch")
}

/// The lock a funes up to 1.6 takes on the local memory: in the home, not in the memory.
pub fn legacy_lock_file() -> PathBuf {
    dir().join("store.lock")
}
