//! The GCS side of a remote memory: native Lance reads (with local whole-file read-through
//! caching via [`FetchStore`]) and native Lance writes/compactions using GCS atomic conditional
//! puts (`If-None-Match` / `ifGenerationMatch=0`).
//!
//! Unlike the Hugging Face Hub backend, GCS does not turn each file `put` into a Git commit, so
//! writes go straight through Lance without [`CaptureStore`] or manual transaction replay.

use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use arrow_array::{RecordBatch, RecordBatchIterator};
use async_trait::async_trait;
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance::Error as LanceError;
use lance_io::object_store::{ObjectStoreParams, StorageOptionsAccessor, WrappingObjectStore};
use object_store::list::PaginatedListStore;
use object_store::path::Path as OPath;
use object_store::{GetOptions, ObjectStore as OSObjectStore};

use crate::config::Config;
use crate::gcs;
use crate::home;
use crate::inference::EmbeddingModel;
use crate::memory::dataset::{self, IndexBuildEvent};
use crate::memory::fetch_store::{FetchStore, FileFetcher};
use crate::memory::remote::{same_model, Appended, Compacted, FirstPublished};

/// Grace window before deleting superseded versions during remote GCS compaction, so concurrent
/// readers on teammates' machines are not cut off mid-recall.
const VERSION_CLEANUP_GRACE_MINUTES: i64 = 10;

/// A GCS remote memory prepared for writes or compaction.
pub(crate) struct GcsWritable {
    pub(crate) dataset_uri: String,
    pub(crate) opts: HashMap<String, String>,
    pub(crate) cache_root: Option<PathBuf>,
}

/// Build a write handle for `gs://<bucket>[/<prefix>]`, loading local `[gcs]` config overrides.
pub(crate) fn writable(uri: &str) -> Result<GcsWritable> {
    let (bucket, prefix) = gcs::parse_gcs(uri)?;
    let canonical = gcs::format_gcs(&bucket, &prefix);
    let cfg = Config::load()?;
    let opts = gcs::storage_options(&cfg.gcs);
    let cache_root = cfg.gcs.cache_enabled().then(|| cache_dir_for(&canonical)).transpose()?;
    Ok(GcsWritable {
        dataset_uri: dataset::table_uri(&canonical),
        opts,
        cache_root,
    })
}

/// Local cache directory for immutable Lance files fetched from `uri`.
fn cache_dir_for(uri: &str) -> Result<PathBuf> {
    Ok(home::gcs_cache_dir().join(gcs::cache_key(uri)?))
}

/// Build a [`GcsFetchWrapper`] caching immutable Lance files of `uri` under `$FUNES_HOME/cache/gcs`.
pub(crate) fn fetch_wrapper(uri: &str) -> Result<Arc<GcsFetchWrapper>> {
    Ok(Arc::new(GcsFetchWrapper {
        cache_root: cache_dir_for(uri)?,
    }))
}

/// Installs a [`FetchStore`] backed by a [`GcsFetcher`] around Lance's GCS object store.
///
/// Reuses `original` directly rather than building a second GCS client, so throttling, retries,
/// dynamic credentials, and Workload Identity configuration stay identical between cached and live
/// paths.
#[derive(Debug)]
pub(crate) struct GcsFetchWrapper {
    cache_root: PathBuf,
}

impl WrappingObjectStore for GcsFetchWrapper {
    fn wrap(&self, _prefix: &str, original: Arc<dyn OSObjectStore>) -> Arc<dyn OSObjectStore> {
        let fetcher = Arc::new(GcsFetcher {
            inner: original.clone(),
            cache_root: self.cache_root.clone(),
        });
        Arc::new(FetchStore::new(original, fetcher))
    }

    /// Listings bypass the cache so new teammate pushes in `_versions/` are always discovered live.
    fn wrap_paginated(
        &self,
        _prefix: &str,
        original: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>> {
        Some(original)
    }
}

/// Whole-file disk cache for immutable Lance objects fetched from GCS.
///
/// Mutable files (such as `_versions/latest_version_hint.json`) return an error from [`fetch`] so
/// [`FetchStore`] transparently falls back to a live read from `inner`.
#[derive(Debug)]
struct GcsFetcher {
    inner: Arc<dyn OSObjectStore>,
    cache_root: PathBuf,
}

#[async_trait]
impl FileFetcher for GcsFetcher {
    async fn fetch(&self, filename: &str) -> Result<PathBuf> {
        if !gcs::is_immutable_lance_path(filename) {
            bail!("bypass cache for mutable object {filename}");
        }
        let rel = gcs::safe_relative_path(filename)?;
        let target = self.cache_root.join(rel);
        if target.is_file() {
            return Ok(target);
        }

        let bytes = self
            .inner
            .get_opts(&OPath::from(filename), GetOptions::default())
            .await
            .with_context(|| format!("fetching {filename} from GCS"))?
            .bytes()
            .await
            .with_context(|| format!("reading {filename} body from GCS"))?;

        let parent = target
            .parent()
            .ok_or_else(|| anyhow!("cache path has no parent: {}", target.display()))?;
        std::fs::create_dir_all(parent).with_context(|| format!("creating cache dir {}", parent.display()))?;

        let mut tmp = tempfile::NamedTempFile::new_in(parent)
            .with_context(|| format!("creating temp cache file in {}", parent.display()))?;
        tmp.write_all(&bytes)
            .with_context(|| format!("writing cached copy of {filename}"))?;
        tmp.flush()?;
        match tmp.persist_noclobber(&target) {
            Ok(_) => Ok(target),
            // Another concurrent reader finished caching this immutable file first.
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => Ok(target),
            Err(e) => Err(anyhow!(e.error).context(format!("persisting {}", target.display()))),
        }
    }

    async fn discard(&self, path: &Path) -> Result<()> {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(anyhow!(e).context(format!("discarding {}", path.display()))),
        }
    }
}

/// Whether `err` is a Lance manifest commit conflict from a concurrent writer.
fn is_lance_conflict(err: &LanceError) -> bool {
    matches!(
        err,
        LanceError::CommitConflict { .. }
            | LanceError::RetryableCommitConflict { .. }
            | LanceError::TooMuchWriteContention { .. }
    )
}

/// Whether `err` wraps a Lance commit conflict anywhere in its chain.
fn is_conflict_anyhow(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.downcast_ref::<LanceError>().is_some_and(is_lance_conflict))
}

fn write_params(opts: HashMap<String, String>, mode: WriteMode) -> WriteParams {
    WriteParams {
        mode,
        store_params: Some(ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(opts))),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Build the initial dataset directly on GCS (data + language metadata + FTS/IVF indexes).
pub(crate) async fn first_publish(
    w: &GcsWritable,
    batches: Vec<RecordBatch>,
    model: EmbeddingModel,
    on_event: impl Fn(IndexBuildEvent),
) -> Result<FirstPublished> {
    first_publish_at(&w.dataset_uri, w.opts.clone(), batches, model, on_event).await
}

async fn first_publish_at(
    dataset_uri: &str,
    opts: HashMap<String, String>,
    batches: Vec<RecordBatch>,
    model: EmbeddingModel,
    on_event: impl Fn(IndexBuildEvent),
) -> Result<FirstPublished> {
    let schema = dataset::schema(model);
    let batches = dataset::restamped(&schema, batches)?;
    let mut languages = dataset::Languages::default();
    for batch in &batches {
        languages.add(batch);
    }
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let params = write_params(opts.clone(), WriteMode::Create);
    let mut ds = match Dataset::write(reader, dataset_uri, Some(params)).await {
        Ok(ds) => ds,
        Err(e) if is_lance_conflict(&e) || matches!(e, LanceError::DatasetAlreadyExists { .. }) => {
            return Ok(FirstPublished::Conflict);
        }
        Err(e) => return Err(anyhow!(e).context("writing initial dataset to GCS")),
    };
    // Best-effort language stamp and index build; if interrupted or conflicted mid-way, surface an
    // actionable `funes compact` recovery hint rather than leaving teammates guessing.
    let _ = dataset::stamp_languages(&mut ds, &languages).await;
    if let Err(e) = dataset::build_indexes(&mut ds, &on_event).await {
        if is_conflict_anyhow(&e) {
            let mut fresh = dataset::open(dataset_uri, opts).await?;
            dataset::build_indexes(&mut fresh, &on_event).await.with_context(|| {
                "building initial search indexes on GCS failed after conflict — run `funes compact <memory>` to finish indexing"
            })?;
            return Ok(FirstPublished::Committed(Some(format!("v{}", fresh.version().version))));
        }
        return Err(e.context(
            "initial data landed on GCS, but building search indexes failed — run `funes compact <memory>` to build them",
        ));
    }
    Ok(FirstPublished::Committed(Some(format!("v{}", ds.version().version))))
}

/// Append `batches` to the GCS Lance dataset using GCS native atomic conditional puts.
/// Returns [`Appended::Conflict`] if a concurrent teammate push moved the manifest first.
pub(crate) async fn append(w: &GcsWritable, batches: Vec<RecordBatch>, model: EmbeddingModel) -> Result<Appended> {
    append_at(&w.dataset_uri, w.opts.clone(), batches, model).await
}

async fn append_at(
    dataset_uri: &str,
    opts: HashMap<String, String>,
    batches: Vec<RecordBatch>,
    model: EmbeddingModel,
) -> Result<Appended> {
    let mut ds = dataset::open(dataset_uri, opts).await?;
    same_model(&ds, model)?;

    let schema = dataset::schema(model);
    let batches = dataset::restamped(&schema, batches)?;
    let rows = dataset::count_rows(&ds, None).await? as u64;
    let mut languages = dataset::languages(&ds).filter(|languages| languages.rows == rows);
    if let Some(languages) = &mut languages {
        for batch in &batches {
            languages.add(batch);
        }
    }

    if let Err(e) = dataset::ensure_columns(&mut ds, &schema).await {
        if is_conflict_anyhow(&e) {
            return Ok(Appended::Conflict);
        }
        return Err(e);
    }

    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    if let Err(e) = ds.append(reader, None).await {
        if is_lance_conflict(&e) {
            return Ok(Appended::Conflict);
        }
        return Err(anyhow!(e).context("appending to the GCS dataset"));
    }

    if let Some(languages) = &languages {
        // Best-effort: rows are already committed, so a metadata conflict here does not lose data.
        let _ = dataset::stamp_languages(&mut ds, languages).await;
    }

    let unindexed = dataset::max_unindexed_rows(&ds).await;
    let text_indexed = dataset::sub_index_counts(&ds).await?.contains_key(dataset::FTS_INDEX);
    Ok(Appended::Committed {
        oid: format!("v{}", ds.version().version),
        unindexed,
        text_indexed,
    })
}

/// Compact fragments, refresh FTS/IVF indexes, and reap old versions past the grace window on GCS.
pub(crate) async fn compact(w: &GcsWritable, on_event: impl Fn(IndexBuildEvent)) -> Result<Compacted> {
    let ds = match &w.cache_root {
        Some(cache_root) => {
            let wrapper = Arc::new(GcsFetchWrapper {
                cache_root: cache_root.clone(),
            });
            dataset::open_wrapped(&w.dataset_uri, w.opts.clone(), wrapper).await?
        }
        None => dataset::open(&w.dataset_uri, w.opts.clone()).await?,
    };
    compact_dataset(ds, chrono::Duration::minutes(VERSION_CLEANUP_GRACE_MINUTES), on_event).await
}

async fn compact_dataset(
    mut ds: Dataset,
    grace: chrono::Duration,
    on_event: impl Fn(IndexBuildEvent),
) -> Result<Compacted> {
    let start_version = ds.version().version;
    let has_fts = dataset::sub_index_counts(&ds).await?.contains_key(dataset::FTS_INDEX);
    let needs_work = dataset::fragments_to_compact(&ds).await? > 0
        || !has_fts
        || dataset::fts_needs_refresh(&ds).await?
        || dataset::fts_needs_rebuild(&ds).await?
        || dataset::max_unindexed_rows(&ds).await > 0;

    if needs_work {
        if let Err(e) = dataset::compact_fragments(&mut ds, &on_event).await {
            if is_conflict_anyhow(&e) {
                return Ok(Compacted::Conflict);
            }
            return Err(e);
        }
        if let Err(e) = dataset::build_indexes(&mut ds, &on_event).await {
            if is_conflict_anyhow(&e) {
                return Ok(Compacted::Conflict);
            }
            return Err(e);
        }
    }

    let version_changed = ds.version().version != start_version;
    let oid = format!("v{}", ds.version().version);
    match dataset::delete_versions_before(&ds, grace).await {
        Ok(freed) if version_changed || freed.versions > 0 => Ok(Compacted::Committed(oid)),
        Ok(_) => Ok(Compacted::AlreadyCompact),
        Err(e) if version_changed => Ok(Compacted::Uncleaned(oid, e)),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk;
    use crate::traces::{Block, Turn, FORMAT_VERSION};
    use bytes::Bytes;
    use object_store::memory::InMemory;
    use object_store::{GetRange, ObjectStoreExt, PutOptions, PutPayload};

    fn sample_turn(session_id: &str, seq: i64, text: &str) -> Turn {
        Turn {
            format: FORMAT_VERSION,
            session_id: session_id.into(),
            cwd: Some("/work/repo".into()),
            workdir: "-work-repo".into(),
            turn_uuid: format!("t-{seq}"),
            parent_uuid: None,
            seq,
            ts: "2026-12-27T10:00:00Z".into(),
            role: "assistant".into(),
            model: None,
            blocks: vec![Block {
                block_type: "text".into(),
                text: text.into(),
                tool_name: None,
                tool_use_id: None,
                is_error: None,
            }],
            source_path: "/tmp/s.funes.jsonl".into(),
            harness: "claude".into(),
        }
    }

    fn batch_of(turns: &[Turn], model: EmbeddingModel) -> RecordBatch {
        let chunks = chunk::chunks_from_turns(turns, true);
        let vectors = vec![vec![0.1f32; dataset::DIM as usize]; chunks.len()];
        dataset::build_batch(model, &chunks, Some(&vectors)).unwrap()
    }

    #[tokio::test]
    async fn gcs_fetcher_caches_immutable_files_and_bypasses_mutable_hints() {
        let cache = tempfile::tempdir().unwrap();
        let inner = Arc::new(InMemory::new());
        let data_path = OPath::from("chunks.lance/data/0.lance");
        let hint_path = OPath::from("chunks.lance/_versions/latest_version_hint.json");

        inner
            .put_opts(&data_path, PutPayload::from("immutable-bytes"), PutOptions::default())
            .await
            .unwrap();
        inner
            .put_opts(&hint_path, PutPayload::from("{\"v\":1}"), PutOptions::default())
            .await
            .unwrap();

        let wrapper = GcsFetchWrapper {
            cache_root: cache.path().to_path_buf(),
        };
        let store = wrapper.wrap("", inner.clone());

        // First read populates local disk cache for immutable file.
        let got = store.get(&data_path).await.unwrap().bytes().await.unwrap();
        assert_eq!(got, Bytes::from_static(b"immutable-bytes"));

        // Removing from inner proves warm read comes purely from local disk.
        inner.delete(&data_path).await.unwrap();
        let range = GetOptions {
            range: Some(GetRange::Bounded(0..9)),
            ..Default::default()
        };
        let warm = store.get_opts(&data_path, range).await.unwrap().bytes().await.unwrap();
        assert_eq!(warm, Bytes::from_static(b"immutable"));

        // Mutable hint file is never cached and always sees updates live.
        let h1 = store.get(&hint_path).await.unwrap().bytes().await.unwrap();
        assert_eq!(h1, Bytes::from_static(b"{\"v\":1}"));
        inner
            .put_opts(&hint_path, PutPayload::from("{\"v\":2}"), PutOptions::default())
            .await
            .unwrap();
        let h2 = store.get(&hint_path).await.unwrap().bytes().await.unwrap();
        assert_eq!(h2, Bytes::from_static(b"{\"v\":2}"));
        assert!(
            !cache
                .path()
                .join("chunks.lance/_versions/latest_version_hint.json")
                .exists(),
            "mutable hint must never land in the disk cache"
        );
    }

    #[tokio::test]
    async fn gcs_fetcher_repairs_corrupted_local_cache_entry() {
        let cache = tempfile::tempdir().unwrap();
        let inner = Arc::new(InMemory::new());
        let data_path = OPath::from("chunks.lance/data/0.lance");
        inner
            .put_opts(
                &data_path,
                PutPayload::from("0123456789abcdefghij"),
                PutOptions::default(),
            )
            .await
            .unwrap();

        // Plant a truncated/corrupt file in cache.
        let cached = cache.path().join("chunks.lance/data/0.lance");
        std::fs::create_dir_all(cached.parent().unwrap()).unwrap();
        std::fs::write(&cached, b"short").unwrap();

        let store = GcsFetchWrapper {
            cache_root: cache.path().to_path_buf(),
        }
        .wrap("", inner);

        let opts = GetOptions {
            range: Some(GetRange::Bounded(10..15)),
            ..Default::default()
        };
        let got = store.get_opts(&data_path, opts).await.unwrap().bytes().await.unwrap();
        assert_eq!(got, Bytes::from_static(b"abcde"));
        assert_eq!(std::fs::read(&cached).unwrap(), b"0123456789abcdefghij");
    }

    #[tokio::test]
    async fn native_first_publish_append_and_compact_round_trip() {
        let uri = "shared-memory://gcs-native-roundtrip/chunks.lance";
        let model = EmbeddingModel::BgeSmallEn;

        let b1 = batch_of(&[sample_turn("s1", 0, "we chose gcs for team sync")], model);
        let FirstPublished::Committed(Some(v1)) = first_publish_at(uri, HashMap::new(), vec![b1], model, |_| {})
            .await
            .unwrap()
        else {
            panic!("expected first publish version");
        };
        assert!(v1.starts_with('v'), "{v1}");

        let b2 = batch_of(&[sample_turn("s2", 0, "second teammate session appended")], model);
        let appended = append_at(uri, HashMap::new(), vec![b2], model).await.unwrap();
        match appended {
            Appended::Committed {
                oid,
                unindexed,
                text_indexed,
            } => {
                assert!(oid.starts_with('v'), "{oid}");
                assert_eq!(unindexed, 1);
                assert!(text_indexed);
            }
            Appended::Conflict => panic!("unexpected conflict"),
        }

        let ds = dataset::open(uri, HashMap::new()).await.unwrap();
        assert_eq!(dataset::count_rows(&ds, None).await.unwrap(), 2);
        let compacted = compact_dataset(ds, chrono::Duration::zero(), |_| {}).await.unwrap();
        assert!(matches!(compacted, Compacted::Committed(_)));

        let reopened = dataset::open(uri, HashMap::new()).await.unwrap();
        assert_eq!(dataset::count_rows(&reopened, None).await.unwrap(), 2);
        assert_eq!(dataset::max_unindexed_rows(&reopened).await, 0);

        // Second compaction with nothing left reports AlreadyCompact.
        let again = compact_dataset(reopened, chrono::Duration::zero(), |_| {})
            .await
            .unwrap();
        assert!(matches!(again, Compacted::AlreadyCompact));
    }

    #[tokio::test]
    async fn native_first_publish_allows_empty_model_only_dataset() {
        let uri = "shared-memory://gcs-empty-first-publish/chunks.lance";
        let model = EmbeddingModel::MultilingualE5Small;

        let FirstPublished::Committed(Some(v1)) = first_publish_at(uri, HashMap::new(), vec![], model, |_| {})
            .await
            .unwrap()
        else {
            panic!("expected model-only first publish version");
        };
        assert!(v1.starts_with('v'), "{v1}");

        let ds = dataset::open(uri, HashMap::new()).await.unwrap();
        assert_eq!(dataset::embedding_model(&ds).unwrap(), model);
        assert_eq!(dataset::count_rows(&ds, None).await.unwrap(), 0);

        let b1 = batch_of(&[sample_turn("s1", 0, "first real turn after empty init")], model);
        let appended = append_at(uri, HashMap::new(), vec![b1], model).await.unwrap();
        assert!(matches!(appended, Appended::Committed { .. }));
        let ds = dataset::open(uri, HashMap::new()).await.unwrap();
        assert_eq!(dataset::count_rows(&ds, None).await.unwrap(), 1);
    }

    #[test]
    fn lance_conflict_detection_handles_direct_and_wrapped_errors() {
        let conflict = LanceError::commit_conflict_source(3, Box::new(std::io::Error::other("cas")));
        let retryable = LanceError::retryable_commit_conflict_source(4, Box::new(std::io::Error::other("cas")));
        let contention = LanceError::too_much_write_contention("busy");
        let not_found =
            LanceError::dataset_not_found("gs://b/chunks.lance", Box::new(std::io::Error::other("missing")));

        assert!(is_lance_conflict(&conflict));
        assert!(is_lance_conflict(&retryable));
        assert!(is_lance_conflict(&contention));
        assert!(!is_lance_conflict(&not_found));

        let wrapped_conflict = anyhow::Error::new(conflict).context("outer layer");
        let wrapped_retryable = anyhow::Error::new(retryable).context("outer layer");
        let wrapped_contention = anyhow::Error::new(contention).context("outer layer");
        let wrapped_other = anyhow::Error::new(not_found).context("outer layer");

        assert!(is_conflict_anyhow(&wrapped_conflict));
        assert!(is_conflict_anyhow(&wrapped_retryable));
        assert!(is_conflict_anyhow(&wrapped_contention));
        assert!(!is_conflict_anyhow(&wrapped_other));
        assert!(!is_conflict_anyhow(&anyhow!("unrelated error")));
    }

    #[tokio::test]
    async fn native_append_rejects_mismatched_embedding_model() {
        let uri = "shared-memory://gcs-model-mismatch/chunks.lance";
        let bge = EmbeddingModel::BgeSmallEn;
        let e5 = EmbeddingModel::MultilingualE5Small;

        let b1 = batch_of(&[sample_turn("s1", 0, "english memory")], bge);
        first_publish_at(uri, HashMap::new(), vec![b1], bge, |_| {})
            .await
            .unwrap();

        let b2 = batch_of(&[sample_turn("s2", 0, "multilingual row")], e5);
        let err = append_at(uri, HashMap::new(), vec![b2], e5)
            .await
            .err()
            .expect("model mismatch must fail")
            .to_string();
        assert!(err.contains(bge.id()) && err.contains(e5.id()), "{err}");
    }
}
