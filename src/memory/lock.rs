//! Serializes writers to a local memory: concurrent writers can lose, duplicate, or orphan rows
//! (Lance's commit guard doesn't prevent it on a local dataset), so at most one mutates at a time. It
//! lives in the binary, not a launcher script, so the rule holds for every writer however it started.
//! An advisory `flock`, released on drop and on process death; contention fails loudly, never blocks.
//! Readers take no lock — Lance gives each a consistent snapshot. [`try_lock_file`] exposes the same
//! `flock` on any path, for the binary's other advisory locks.
//!
//! The lock lives in the memory it guards, so its writers exclude each other whichever funes home
//! they run from.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::{config, home};

/// An exclusive advisory lock on a local memory, released on drop (and on process death).
#[derive(Debug)]
pub struct MemoryLock(#[allow(dead_code)] FileLock);

/// An exclusive advisory lock on a file, released on drop.
#[derive(Debug)]
pub(crate) struct FileLock(File);

impl Drop for FileLock {
    fn drop(&mut self) {
        // A child spawned meanwhile shares the open file until it execs, so closing alone won't release it.
        let _ = self.0.unlock();
    }
}

/// Open a regular lock file at `path` without following symlinks or blocking on FIFOs, creating
/// its parent directory (`0700` when newly created or inside `$FUNES_HOME`) and the file (`0600`)
/// if needed. Refuses symlinks and non-regular files (FIFOs, sockets, directories, devices).
fn open_regular_lock_file_no_follow(path: &Path) -> Result<File> {
    if let Some(dir) = path.parent() {
        let existed = dir.exists();
        let home_root = home::dir();
        let home_existed = home_root.exists();
        let pushed_root = home::pushed_dir();
        let pushed_existed = pushed_root.exists();
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        if dir.starts_with(&home_root) {
            if !home_existed {
                config::set_private_dir_perms(&home_root);
            }
            if dir.starts_with(&pushed_root) && !pushed_existed {
                config::set_private_dir_perms(&pushed_root);
            }
            config::set_private_dir_perms(dir);
        } else if !existed {
            config::set_private_dir_perms(dir);
        }
    }
    #[cfg(unix)]
    let f = {
        use std::os::unix::fs::OpenOptionsExt as _;
        match File::options()
            .create(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
        {
            Ok(f) => f,
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                anyhow::bail!("refusing symlink lock file {}", path.display());
            }
            Err(e) => return Err(e).with_context(|| format!("opening the lock at {}", path.display())),
        }
    };
    #[cfg(not(unix))]
    let f = {
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                anyhow::bail!("refusing symlink lock file {}", path.display());
            }
            Ok(meta) if !meta.file_type().is_file() => {
                anyhow::bail!("refusing non-regular lock file {}", path.display());
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("inspecting {}", path.display())),
        }
        File::options()
            .create(true)
            .write(true)
            .truncate(false)
            .open(path)
            .with_context(|| format!("opening the lock at {}", path.display()))?
    };

    let meta = f
        .metadata()
        .with_context(|| format!("stat lock file {}", path.display()))?;
    if !meta.file_type().is_file() {
        anyhow::bail!("refusing non-regular lock file {}", path.display());
    }
    Ok(f)
}

/// Take an exclusive advisory lock on `path`, creating the file and its directory if needed. `None`
/// if another holder has it — including this process, which `flock` treats no differently. Never
/// blocks; refuses symlinks and non-regular files; released when the returned handle drops, and on
/// process death.
pub(crate) fn try_lock_file(path: &Path) -> Result<Option<FileLock>> {
    try_lock_regular_file_no_follow(path)
}

/// Take an exclusive advisory lock on `path` without following symlinks or blocking on FIFOs.
/// Refuses symlinks and non-regular files (FIFOs, sockets, directories, devices).
pub(crate) fn try_lock_regular_file_no_follow(path: &Path) -> Result<Option<FileLock>> {
    let f = open_regular_lock_file_no_follow(path)?;
    match f.try_lock() {
        Ok(()) => {
            config::set_private_file_perms(path);
            Ok(Some(FileLock(f)))
        }
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(e).with_context(|| format!("locking {}", path.display())),
    }
}

/// Take an exclusive blocking advisory lock on `path` without following symlinks or blocking on
/// FIFOs during open. Used for short-lived atomic file-update locks (such as push receipts).
pub(crate) fn lock_regular_file_no_follow(path: &Path) -> Result<FileLock> {
    let f = open_regular_lock_file_no_follow(path)?;
    f.lock().with_context(|| format!("locking {}", path.display()))?;
    config::set_private_file_perms(path);
    Ok(FileLock(f))
}

/// The lock of the memory at `memory_dir`: inside it, but outside its Lance dataset, so version
/// cleanup never reaps it.
fn lockfile_path(memory_dir: &Path) -> PathBuf {
    memory_dir.join("store.lock")
}

impl MemoryLock {
    /// Try to take the lock of the home's own memory without blocking: `Some` if acquired, `None` if
    /// another operation holds it. A caller that wants to wait retries this itself.
    pub fn try_acquire() -> Result<Option<Self>> {
        Ok(try_lock_file(&lockfile_path(&home::memory_dir()))?.map(Self))
    }

    /// Take the lock of the home's own memory, or fail if another memory operation holds it. Never
    /// blocks.
    pub fn acquire() -> Result<Self> {
        Self::try_acquire()?.ok_or_else(in_progress)
    }

    /// Take the lock of the memory at `memory_dir`, or fail if another memory operation holds it.
    /// Never blocks.
    pub fn acquire_in(memory_dir: &Path) -> Result<Self> {
        try_lock_file(&lockfile_path(memory_dir))?
            .map(Self)
            .ok_or_else(in_progress)
    }
}

fn in_progress() -> anyhow::Error {
    Busy.into()
}

/// Another memory operation holds the lock: a temporary failure, which the same call gets past
/// once that operation finishes.
#[derive(Debug)]
pub struct Busy;

impl std::fmt::Display for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("another funes memory operation is in progress; retry once it finishes")
    }
}

impl std::error::Error for Busy {}

/// Whether a funes up to 1.6 is writing the home's memory: those lock `store.lock` in the funes
/// home rather than in the memory.
pub(crate) fn older_writer_running() -> Result<bool> {
    let path = home::legacy_lock_file();
    Ok(path.exists() && try_lock_file(&path)?.is_none())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_locked_file_is_taken_until_its_holder_drops_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("a.lock");
        let held = try_lock_file(&path).unwrap().expect("a free lock is taken");
        assert!(try_lock_file(&path).unwrap().is_none());
        assert!(try_lock_file(&dir.path().join("b.lock")).unwrap().is_some());
        drop(held);
        assert!(try_lock_file(&path).unwrap().is_some());
    }

    #[test]
    fn a_dropped_lock_is_released_while_a_copy_of_its_file_is_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.lock");
        let held = try_lock_file(&path).unwrap().expect("a free lock is taken");
        // What a child spawned while the lock is held inherits until it execs.
        let inherited = held.0.try_clone().unwrap();
        drop(held);
        assert!(try_lock_file(&path).unwrap().is_some());
        drop(inherited);
    }

    #[test]
    fn a_memory_is_locked_under_any_spelling_of_its_path() {
        let dir = tempfile::tempdir().unwrap();
        let memory = dir.path().join("memory");
        let held = MemoryLock::acquire_in(&memory).unwrap();
        let other_spelling = memory.join("..").join("memory");
        assert!(MemoryLock::acquire_in(&other_spelling).is_err());
        drop(held);
        assert!(MemoryLock::acquire_in(&other_spelling).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_and_fifo_locks_are_refused_without_blocking() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::{symlink, PermissionsExt as _};

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real.lock");
        std::fs::write(&target, "").unwrap();
        let link = dir.path().join("sym.lock");
        symlink(&target, &link).unwrap();
        assert!(try_lock_regular_file_no_follow(&link).is_err());
        assert!(lock_regular_file_no_follow(&link).is_err());

        let fifo = dir.path().join("fifo.lock");
        let c_fifo = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
        assert!(try_lock_regular_file_no_follow(&fifo).is_err());
        assert!(lock_regular_file_no_follow(&fifo).is_err());

        let nested = dir.path().join("sub").join("good.lock");
        let guard = try_lock_regular_file_no_follow(&nested).unwrap().unwrap();
        let dir_mode = std::fs::metadata(nested.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let file_mode = std::fs::metadata(&nested).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(file_mode, 0o600);
        drop(guard);
    }
}
