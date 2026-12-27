//! `compact`: merge a memory's small fragments, add its unindexed rows to the search indexes and
//! delete its old versions, local or remote, without indexing or pushing anything.

use crate::memory::dataset;
use crate::memory::lock;
use crate::memory::remote::{self, Compacted};
use crate::memory::{Memory, MemoryState, RemoteBackend};
use crate::ui;
use anyhow::{anyhow, bail, Result};
use lance::Dataset;

/// Compact `target`, local or remote, and report the outcome.
pub async fn run(target: Memory) -> Result<String> {
    let label = target.label();
    let backend = target.remote_backend();
    compact(target).await.map_err(|e| {
        if remote::is_read_only(&e) {
            read_only_error(&label, backend)
        } else {
            e
        }
    })
}

/// The error for credentials the remote lets read `label` but not compact (write).
pub(crate) fn read_only_error(label: &str, backend: Option<RemoteBackend>) -> anyhow::Error {
    match backend {
        Some(RemoteBackend::Gcs) => anyhow!(
            "{label} is read-only for your GCP credentials — compacting it needs write \
             access (`roles/storage.objectUser`)"
        ),
        _ => anyhow!(
            "{label} is read-only for your token — compacting it needs write access \
             (check your HF token)"
        ),
    }
}

async fn compact(target: Memory) -> Result<String> {
    match target.state().await? {
        MemoryState::Offline => return Err(target.offline_error()),
        MemoryState::Missing => return Err(target.missing_error()),
        MemoryState::Unauthorized => return Err(target.unauthorized_error()),
        MemoryState::Empty => return Ok(format!("{}: nothing to compact\n", target.label())),
        MemoryState::Ready(_) => {}
    }
    let uri = match &target {
        Memory::Local { path } => {
            // A local compaction writes the memory, so it holds that memory's lock, as an index run
            // does, and reopens it under the lock to start from its latest version.
            let _lock = lock::MemoryLock::acquire_in(path)?;
            compact_local(&mut target.open().await?).await?;
            return Ok(format!("{}: compacted\n", target.label()));
        }
        Memory::Remote { uri } => uri,
    };

    let w = remote::writable(uri)?;
    eprintln!("compacting the remote…");
    let note = compact_remote(&w, "funes compact").await?;
    Ok(format!("{}:\n{note}", target.label()))
}

/// Forced compaction: ask [`remote::compact`] to compact and commit under `message`, retrying on a
/// head-moved conflict (it re-reads the head each call) until it lands or [`remote::MAX_COMMIT_RETRIES`] is
/// exceeded.
pub(crate) async fn compact_remote(w: &remote::Writable, message: &str) -> Result<String> {
    for _ in 0..=remote::MAX_COMMIT_RETRIES {
        match remote::compact_writable(w, message.to_string(), ui::index_progress).await? {
            Compacted::Committed(oid) => return Ok(format!("  compacted (commit {oid})\n")),
            Compacted::Uncleaned(oid, e) => {
                return Ok(format!(
                    "  compacted (commit {oid})\n  note: old versions not deleted ({e:#}); \
                     compact it again\n"
                ))
            }
            Compacted::AlreadyCompact => return Ok("  already compact\n".to_string()),
            Compacted::Conflict => continue,
        }
    }
    bail!(
        "compaction still conflicting after {} retries; compact it again",
        remote::MAX_COMMIT_RETRIES
    )
}

/// Compact a local memory: merge the fragments no index covers yet, refresh the indexes, and delete
/// the versions older than ten minutes, so a read in flight isn't cut off. The caller holds the
/// memory lock.
pub(crate) async fn compact_local(ds: &mut Dataset) -> Result<()> {
    eprintln!("compacting the memory…");
    dataset::compact_fragments(ds, ui::index_progress).await?;
    dataset::build_indexes(ds, ui::index_progress).await?;

    // Best-effort: a failed cleanup waits for the next compaction.
    match dataset::delete_versions_before(ds, chrono::Duration::minutes(10)).await {
        Ok(freed) if freed.bytes > 0 => eprintln!(
            "reclaimed {:.1} MB from {} old version(s)",
            freed.bytes as f64 / 1e6,
            freed.versions
        ),
        Ok(_) => {}
        Err(e) => eprintln!("note: version cleanup skipped — {e}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_error_gives_backend_specific_guidance() {
        let gcs = read_only_error("gs://readonly-bucket/mem", Some(RemoteBackend::Gcs)).to_string();
        assert!(gcs.contains("roles/storage.objectUser") && gcs.contains("GCP"), "{gcs}");
        let hf = read_only_error("hf://datasets/acme/kb", Some(RemoteBackend::HuggingFace)).to_string();
        assert!(hf.contains("HF token") && !hf.contains("GCP"), "{hf}");
    }
}
