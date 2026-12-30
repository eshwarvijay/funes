//! Talking to Google Cloud Storage (`gs://<bucket>[/<prefix>]`): URI parsing, credential and
//! emulator option resolution, fail-fast reachability probing, and error classification.
//!
//! Peer of [`crate::hub`]: pure cloud transport that knows nothing about what a memory is —
//! [`crate::memory`] is the domain that interprets what these calls answer.

use std::collections::HashMap;
use std::str::FromStr;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use object_store::gcp::{GcpCredential, GoogleCloudStorageBuilder, GoogleConfigKey};
use object_store::path::Path as OPath;
use object_store::{Error as OSError, ObjectStore as OSObjectStore, RetryConfig, StaticCredentialProvider};
use sha2::{Digest, Sha256};
use std::sync::Arc;

use crate::config::GcsConfig;

/// Default duration a fail-fast GCS bucket probe waits before classifying the remote as offline.
pub const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Result of probing a GCS bucket/prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeStatus {
    /// Bucket exists and credentials can list it.
    Ok,
    /// Bucket does not exist (HTTP 404).
    Missing,
    /// Missing credentials or HTTP 401/403.
    Unauthorized,
    /// Network, DNS, timeout, or 5xx failure.
    Offline,
}

/// Whether `uri` is a GCS URI (`gs://…`).
pub fn is_gcs_uri(uri: &str) -> bool {
    uri.starts_with("gs://")
}

/// Whether `c` is forbidden in remote memory URIs (any ASCII/Unicode control including C1 CSI,
/// whitespace, Unicode bidi/format overrides, URI query/fragment/backslash, or shell metacharacters).
pub(crate) fn is_unsafe_uri_char(c: char) -> bool {
    c.is_control()
        || c.is_whitespace()
        || matches!(
            c,
            '\\' | '?'
                | '#'
                | ';'
                | '|'
                | '&'
                | '$'
                | '`'
                | '\''
                | '"'
                | '<'
                | '>'
                | '('
                | ')'
                | '{'
                | '}'
                | '*'
                | '!'
                | '\u{200E}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

/// Parse `gs://<bucket>[/<prefix…>]` into `(bucket, prefix)`. Leading/trailing slashes on `prefix`
/// are normalized away; empty prefix means bucket root.
pub fn parse_gcs(uri: &str) -> Result<(String, String)> {
    let rest = uri.strip_prefix("gs://").context("GCS memory must be a gs:// URI")?;
    if rest.chars().any(is_unsafe_uri_char) {
        bail!("GCS URI contains unsafe or control characters: {uri:?}");
    }
    let rest = rest.trim_end_matches('/');
    if rest.is_empty() {
        bail!("expected gs://<bucket>[/<prefix>], got {uri:?}");
    }
    let (bucket, raw_prefix) = match rest.split_once('/') {
        Some((b, p)) => (b, p),
        None => (rest, ""),
    };
    validate_bucket(bucket, uri)?;
    let mut segs = Vec::new();
    for seg in raw_prefix.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg == "." || seg == ".." {
            bail!("GCS prefix cannot contain relative path segments ({seg:?}): {uri:?}");
        }
        segs.push(seg);
    }
    Ok((bucket.to_string(), segs.join("/")))
}

/// Format `(bucket, prefix)` back into a canonical `gs://` URI without trailing slash.
pub fn format_gcs(bucket: &str, prefix: &str) -> String {
    if prefix.is_empty() {
        format!("gs://{bucket}")
    } else {
        format!("gs://{bucket}/{prefix}")
    }
}

fn validate_bucket(bucket: &str, uri: &str) -> Result<()> {
    let valid = !bucket.is_empty()
        && bucket.len() <= 63
        && !bucket.contains("..")
        && bucket.as_bytes()[0].is_ascii_alphanumeric()
        && bucket.as_bytes()[bucket.len() - 1].is_ascii_alphanumeric()
        && bucket
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.'));
    if !valid {
        bail!("invalid GCS bucket name {bucket:?} in {uri}");
    }
    Ok(())
}

/// Whether `path` inside a Lance dataset is UUID-addressed and immutable once written, and therefore
/// safe to cache on local disk indefinitely. Anchored strictly after the `.lance/` table directory
/// segment so a bucket prefix containing `_indices/` or `data/` cannot misclassify mutable files.
/// Manifests (`_versions/*.manifest`, which use sequential version numbers that could be reused if
/// a prefix is recreated) and mutable hint files (`_versions/latest_version_hint.json`) return
/// `false` so they are always fetched live.
pub fn is_immutable_lance_path(path: &str) -> bool {
    let p = path.trim_start_matches('/');
    let rel = match p.rsplit_once(".lance/") {
        Some((_, rest)) => rest,
        None => p,
    };
    if rel.starts_with("data/") && rel.ends_with(".lance") {
        return true;
    }
    // Index files live under `_indices/<uuid>/<file>`.
    if let Some(after) = rel.strip_prefix("_indices/") {
        if after.contains('/') && !after.ends_with('/') {
            return true;
        }
    }
    if rel.starts_with("_transactions/") && rel.ends_with(".txn") {
        return true;
    }
    false
}

/// Whether `url` is an `http://` endpoint pointing strictly at a local loopback address
/// (`127.0.0.1`, `localhost`, or `[::1]`) with no userinfo (`@`) and an optional valid numeric
/// port. Non-loopback `http://` endpoints must never receive signed GCP OAuth2 Bearer tokens in
/// plaintext.
pub fn is_loopback_http_endpoint(url: &str) -> bool {
    let Some(rest) = url.trim().strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let valid_port =
        |p: &str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok_and(|n| n > 0);
    if let Some(after_v6) = authority.strip_prefix("[::1]") {
        return after_v6.is_empty() || after_v6.strip_prefix(':').is_some_and(valid_port);
    }
    let (host, port) = match authority.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };
    matches!(host, "127.0.0.1" | "localhost") && port.is_none_or(valid_port)
}

/// Build Lance / `object_store` storage options for a GCS memory from local `[gcs]` config and
/// process environment variables.
pub fn storage_options(cfg: &GcsConfig) -> HashMap<String, String> {
    storage_options_from(cfg, |k| std::env::var(k).ok())
}

/// Pure core of [`storage_options`], injectable for unit tests.
fn storage_options_from(cfg: &GcsConfig, env: impl Fn(&str) -> Option<String>) -> HashMap<String, String> {
    let mut opts = HashMap::from([
        ("connect_timeout".to_string(), "5s".to_string()),
        ("timeout".to_string(), "30s".to_string()),
    ]);

    if let Some(sa) = cfg
        .service_account_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        opts.insert("google_service_account".to_string(), sa.to_string());
    }

    // Endpoint precedence: FUNES_GCS_ENDPOINT > config.toml [gcs].endpoint > STORAGE_EMULATOR_HOST.
    let clean_endpoint = |raw: String| {
        let trimmed = raw.trim().trim_end_matches('/').to_string();
        (!trimmed.is_empty()).then_some(trimmed)
    };
    let env_endpoint = env("FUNES_GCS_ENDPOINT").and_then(clean_endpoint);
    let cfg_endpoint = cfg.endpoint.as_deref().map(str::to_string).and_then(clean_endpoint);
    let emulator = env("STORAGE_EMULATOR_HOST").and_then(clean_endpoint).map(|host| {
        if host.starts_with("http://") || host.starts_with("https://") {
            host
        } else {
            format!("http://{host}")
        }
    });

    let from_emulator = env_endpoint.is_none() && cfg_endpoint.is_none() && emulator.is_some();
    let resolved_endpoint = env_endpoint.or(cfg_endpoint).or(emulator);

    let has_explicit_creds = opts.contains_key("google_service_account")
        || [
            "GOOGLE_APPLICATION_CREDENTIALS",
            "GOOGLE_SERVICE_ACCOUNT",
            "GOOGLE_SERVICE_ACCOUNT_PATH",
            "GOOGLE_SERVICE_ACCOUNT_KEY",
            "GOOGLE_STORAGE_TOKEN",
            "GOOGLE_BEARER_TOKEN",
        ]
        .iter()
        .any(|k| env(k).is_some_and(|v| !v.trim().is_empty()));

    let env_skip = env("FUNES_GCS_SKIP_SIGNATURE")
        .or_else(|| env("GOOGLE_SKIP_SIGNATURE"))
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));

    let skip = cfg
        .skip_signature
        .unwrap_or(env_skip || (from_emulator && !has_explicit_creds));

    if let Some(endpoint) = resolved_endpoint {
        // Only allow plaintext HTTP for loopback endpoints or unsigned local emulators so GCP
        // OAuth2 Bearer tokens are never sent in cleartext across non-loopback HTTP.
        if endpoint.starts_with("http://") && (skip || is_loopback_http_endpoint(&endpoint)) {
            opts.insert("allow_http".to_string(), "true".to_string());
        }
        opts.insert("google_base_url".to_string(), endpoint);
    }

    if skip {
        opts.insert("google_skip_signature".to_string(), "true".to_string());
        // object_store 0.14.x honors `skip_signature` on GET/LIST, but `Request::send` (used by
        // PUT/DELETE) still invokes `credentials.get_credential()` directly. Supplying a static
        // placeholder bearer token when no explicit service-account/token was configured prevents
        // unsigned emulator writes from failing on GCE metadata (169.254.169.254) or ambient ADC.
        let has_explicit_token = opts.contains_key("google_service_account")
            || ["GOOGLE_STORAGE_TOKEN", "GOOGLE_BEARER_TOKEN"]
                .iter()
                .any(|k| env(k).is_some_and(|v| !v.trim().is_empty()));
        if !has_explicit_token {
            opts.insert("google_bearer_token".to_string(), "unsigned".to_string());
        }
    }

    opts
}

/// Fail-fast probe of a GCS bucket/prefix using [`DEFAULT_PROBE_TIMEOUT`].
pub async fn probe(uri: &str, cfg: &GcsConfig) -> ProbeStatus {
    probe_with_timeout(uri, cfg, DEFAULT_PROBE_TIMEOUT).await
}

/// Fail-fast probe of a GCS bucket/prefix with a caller-specified `timeout`. Checks that the
/// bucket exists and is listable with the active GCP credentials without opening a Lance dataset.
pub async fn probe_with_timeout(uri: &str, cfg: &GcsConfig, timeout: Duration) -> ProbeStatus {
    let Ok((bucket, prefix)) = parse_gcs(uri) else {
        return ProbeStatus::Ok;
    };
    let opts = storage_options(cfg);
    let mut builder = GoogleCloudStorageBuilder::from_env()
        .with_bucket_name(&bucket)
        .with_retry(RetryConfig {
            max_retries: 0,
            ..Default::default()
        });
    for (k, v) in &opts {
        if let Ok(key) = GoogleConfigKey::from_str(k) {
            builder = builder.with_config(key, v);
        }
    }
    // Match lance-io's `GcsStoreProvider`, which also accepts `GOOGLE_STORAGE_TOKEN`.
    let skipping = opts.get("google_skip_signature").map(String::as_str) == Some("true");
    if !skipping
        && std::env::var("GOOGLE_BEARER_TOKEN")
            .ok()
            .is_none_or(|v| v.trim().is_empty())
    {
        if let Ok(tok) = std::env::var("GOOGLE_STORAGE_TOKEN") {
            let tok = tok.trim();
            if !tok.is_empty() {
                builder = builder.with_bearer_token(tok);
            }
        }
    }
    // When request signing is explicitly skipped (local emulator), bypass ambient ADC file loading
    // so an unrelated or malformed ADC file on the host cannot break the unsigned probe.
    if skipping {
        builder = builder.with_credentials(Arc::new(StaticCredentialProvider::new(GcpCredential {
            bearer: String::new(),
        })));
    }
    let store = match builder.build() {
        Ok(store) => store,
        Err(e) => {
            // External-account (Workload Identity) ADC JSON files are exchanged by lance-io's
            // reqsign provider rather than object_store directly; let the dataset open handle them.
            let msg = e.to_string();
            if msg.contains("external_account") {
                return ProbeStatus::Ok;
            }
            return classify_store_error(&e);
        }
    };

    let list_prefix = (!prefix.is_empty()).then(|| OPath::from(prefix.as_str()));
    match tokio::time::timeout(timeout, store.list_with_delimiter(list_prefix.as_ref())).await {
        Err(_elapsed) => ProbeStatus::Offline,
        Ok(Ok(_)) => ProbeStatus::Ok,
        Ok(Err(e)) => classify_store_error(&e),
    }
}

/// Classify an `object_store::Error` from GCS into a [`ProbeStatus`].
fn classify_store_error(err: &OSError) -> ProbeStatus {
    match err {
        OSError::NotFound { .. } => ProbeStatus::Missing,
        OSError::Unauthenticated { .. } | OSError::PermissionDenied { .. } => ProbeStatus::Unauthorized,
        other => classify_error_text(&other.to_string()),
    }
}

/// Pure text classifier for GCS / `object_store` error chains (used by both [`probe`] and
/// [`is_auth_error`]). Matches structured HTTP status phrases and GCP/credential error messages —
/// never bare 3-digit numbers — so bucket names (`gs://team-404/…`) or emulator ports (`:4040`,
/// `:5000`) cannot trigger false classifications.
fn classify_error_text(msg: &str) -> ProbeStatus {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("status code: 404")
        || lower.contains("status: 404")
        || lower.contains("404 not found")
        || lower.contains("\"code\":404")
        || lower.contains("\"code\": 404")
        || lower.contains("nosuchbucket")
        || lower.contains("no such bucket")
        || lower.contains("specified bucket does not exist")
    {
        return ProbeStatus::Missing;
    }
    if lower.contains("status code: 401")
        || lower.contains("status code: 403")
        || lower.contains("status: 401")
        || lower.contains("status: 403")
        || lower.contains("401 unauthorized")
        || lower.contains("403 forbidden")
        || lower.contains("\"code\":401")
        || lower.contains("\"code\": 401")
        || lower.contains("\"code\":403")
        || lower.contains("\"code\": 403")
        || lower.contains("unauthenticated")
        || lower.contains("permissiondenied")
        || lower.contains("permission denied")
        || lower.contains("accessdenied")
        || lower.contains("access denied")
        || lower.contains("caller does not have")
        || lower.contains("gcp credential error")
        || lower.contains("error performing token request")
        || lower.contains("unable to open service account")
        || lower.contains("unable to decode service account")
        || lower.contains("unable to determine credentials")
        || lower.contains("application credentials did not provide")
    {
        return ProbeStatus::Unauthorized;
    }
    if lower.contains("status code: 500")
        || lower.contains("status code: 502")
        || lower.contains("status code: 503")
        || lower.contains("status code: 504")
        || lower.contains("status: 500")
        || lower.contains("status: 502")
        || lower.contains("status: 503")
        || lower.contains("status: 504")
        || lower.contains("500 internal server error")
        || lower.contains("502 bad gateway")
        || lower.contains("503 service unavailable")
        || lower.contains("504 gateway timeout")
        || lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("connection refused")
        || lower.contains("connect error")
        || lower.contains("dns error")
        || lower.contains("failed to lookup address")
        || lower.contains("error sending request")
    {
        return ProbeStatus::Offline;
    }
    // Unrecognized error: let open/write surface the real failure rather than masking it.
    ProbeStatus::Ok
}

/// Whether `err` is GCS refusing a read or missing credentials (401/403).
pub fn is_auth_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        if let Some(os) = cause.downcast_ref::<OSError>() {
            if matches!(os, OSError::Unauthenticated { .. } | OSError::PermissionDenied { .. }) {
                return true;
            }
        }
        classify_error_text(&cause.to_string()) == ProbeStatus::Unauthorized
    })
}

/// Whether `err` is a transient GCS transport/timeout/5xx failure (e.g. during Workload Identity
/// exchange or manifest open when `probe` was skipped).
pub fn is_offline_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        if let Some(os) = cause.downcast_ref::<OSError>() {
            return classify_store_error(os) == ProbeStatus::Offline;
        }
        classify_error_text(&cause.to_string()) == ProbeStatus::Offline
    })
}

/// Whether `err` is GCS refusing a write (403 / `PermissionDenied`).
pub fn is_read_only(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        if let Some(os) = cause.downcast_ref::<OSError>() {
            if matches!(os, OSError::PermissionDenied { .. }) {
                return true;
            }
        }
        let lower = cause.to_string().to_ascii_lowercase();
        lower.contains("permissiondenied")
            || lower.contains("permission denied")
            || lower.contains("status code: 403")
            || lower.contains("status: 403")
            || lower.contains("403 forbidden")
            || lower.contains("\"code\":403")
            || lower.contains("\"code\": 403")
            || lower.contains("caller does not have storage.objects.create")
    })
}

/// Sanitize a GCS URI into a collision-free relative path segment for local disk caches.
pub fn cache_key(uri: &str) -> Result<String> {
    let (bucket, prefix) = parse_gcs(uri)?;
    if prefix.is_empty() {
        Ok(format!("{bucket}/_root"))
    } else {
        let digest = Sha256::digest(prefix.as_bytes());
        Ok(format!("{bucket}/p-{}", hex::encode(&digest[..8])))
    }
}

/// Validate a relative object key from Lance before joining onto a local cache root, rejecting any
/// path-traversal or empty segments.
pub fn safe_relative_path(filename: &str) -> Result<std::path::PathBuf> {
    let mut rel = std::path::PathBuf::new();
    for seg in filename.trim_start_matches('/').split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg.contains('\\') || seg.contains('\0') {
            return Err(anyhow!("unsafe GCS object path {filename:?}"));
        }
        rel.push(seg);
    }
    if rel.as_os_str().is_empty() {
        return Err(anyhow!("empty GCS object path"));
    }
    Ok(rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_gcs_handles_root_prefix_and_rejects_malformed() {
        assert_eq!(
            parse_gcs("gs://my-team-bucket").unwrap(),
            ("my-team-bucket".into(), "".into())
        );
        assert_eq!(
            parse_gcs("gs://my-team-bucket/").unwrap(),
            ("my-team-bucket".into(), "".into())
        );
        assert_eq!(
            parse_gcs("gs://my-team-bucket/org/funes/").unwrap(),
            ("my-team-bucket".into(), "org/funes".into())
        );
        assert_eq!(
            format_gcs("my-team-bucket", "org/funes"),
            "gs://my-team-bucket/org/funes"
        );
        assert_eq!(format_gcs("my-team-bucket", ""), "gs://my-team-bucket");

        for bad in [
            "hf://datasets/a/b",
            "s3://bucket/path",
            "gs://",
            "gs:///prefix",
            "gs://BadUpper/path",
            "gs://-leading/path",
            "gs://bucket/../escape",
            "gs://bucket/a?query=1",
            "gs://bucket/a#frag",
            "gs://bucket/a\\b",
        ] {
            assert!(parse_gcs(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn immutable_lance_paths_exclude_manifests_and_mutable_hints() {
        for immutable in [
            "chunks.lance/data/001101.lance",
            "prefix/chunks.lance/data/frag.lance",
            "chunks.lance/_indices/uuid/index.idx",
            "chunks.lance/_transactions/0-abc.txn",
        ] {
            assert!(is_immutable_lance_path(immutable), "{immutable}");
        }
        for mutable in [
            "chunks.lance/_versions/18446744073709551614.manifest",
            "chunks.lance/_versions/latest_version_hint.json",
            "chunks.lance/_versions/",
            "chunks.lance/_indices/top-level",
            "_indices/team/chunks.lance/_versions/latest_version_hint.json",
            "data/team/chunks.lance/_versions/18446744073709551614.manifest",
            "README.md",
            "",
        ] {
            assert!(!is_immutable_lance_path(mutable), "{mutable}");
        }
    }

    #[test]
    fn cache_key_avoids_prefix_collisions() {
        assert_ne!(
            cache_key("gs://my-bucket/a/b").unwrap(),
            cache_key("gs://my-bucket/a_b").unwrap()
        );
        assert_ne!(
            cache_key("gs://my-bucket").unwrap(),
            cache_key("gs://my-bucket/_root").unwrap()
        );
        assert_eq!(
            cache_key("gs://my-bucket/a/b/").unwrap(),
            cache_key("gs://my-bucket/a/b").unwrap()
        );
    }

    #[test]
    fn storage_options_handles_config_and_emulator_precedence() {
        let cfg = GcsConfig {
            service_account_path: Some("/keys/sa.json".into()),
            endpoint: Some("http://127.0.0.1:4443".into()),
            skip_signature: Some(true),
            cache: None,
        };
        let opts = storage_options_from(&cfg, |_| None);
        assert_eq!(opts.get("connect_timeout").map(String::as_str), Some("5s"));
        assert_eq!(opts.get("timeout").map(String::as_str), Some("30s"));
        assert_eq!(
            opts.get("google_service_account").map(String::as_str),
            Some("/keys/sa.json")
        );
        assert_eq!(
            opts.get("google_base_url").map(String::as_str),
            Some("http://127.0.0.1:4443")
        );
        assert_eq!(opts.get("allow_http").map(String::as_str), Some("true"));
        assert_eq!(opts.get("google_skip_signature").map(String::as_str), Some("true"));

        // STORAGE_EMULATOR_HOST without credentials auto-enables allow_http + skip_signature +
        // static unsigned bearer token (for object_store PUT/DELETE) and strips trailing slash.
        let opts = storage_options_from(&GcsConfig::default(), |k| {
            (k == "STORAGE_EMULATOR_HOST").then(|| "127.0.0.1:4443/".into())
        });
        assert_eq!(
            opts.get("google_base_url").map(String::as_str),
            Some("http://127.0.0.1:4443")
        );
        assert_eq!(opts.get("allow_http").map(String::as_str), Some("true"));
        assert_eq!(opts.get("google_skip_signature").map(String::as_str), Some("true"));
        assert_eq!(opts.get("google_bearer_token").map(String::as_str), Some("unsigned"));

        // FUNES_GCS_ENDPOINT beats config.toml endpoint and strips trailing slash.
        let opts = storage_options_from(&cfg, |k| {
            (k == "FUNES_GCS_ENDPOINT").then(|| "https://storage.internal/".into())
        });
        assert_eq!(
            opts.get("google_base_url").map(String::as_str),
            Some("https://storage.internal")
        );
        assert!(!opts.contains_key("allow_http"));
    }

    #[test]
    fn error_classification_separates_missing_auth_and_offline() {
        assert_eq!(
            classify_error_text("Server returned non-2xx status code: 404 Not Found: No such bucket"),
            ProbeStatus::Missing
        );
        assert_eq!(
            classify_error_text("Generic GCS error: Unable to determine credentials"),
            ProbeStatus::Unauthorized
        );
        assert_eq!(
            classify_error_text(
                "Error performing token request: Error performing GET http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token - connection refused"
            ),
            ProbeStatus::Unauthorized
        );
        assert_eq!(
            classify_error_text("PermissionDenied: status: 403 Forbidden"),
            ProbeStatus::Unauthorized
        );
        // Bucket names or ports containing 404/403/500 must not cause misclassification.
        assert_eq!(
            classify_error_text(
                "Error performing GET http://127.0.0.1:4040/b/team-404/o - Server returned non-2xx status code: 403 Forbidden"
            ),
            ProbeStatus::Unauthorized
        );
        assert_eq!(
            classify_error_text(
                "Error performing GET http://127.0.0.1:5000/b/team-403/o - Server returned non-2xx status code: 404 Not Found"
            ),
            ProbeStatus::Missing
        );
        assert_eq!(
            classify_error_text("error sending request: connection refused"),
            ProbeStatus::Offline
        );
        assert!(is_read_only(&anyhow!("PermissionDenied: status: 403")));
        assert!(is_read_only(&anyhow!(
            "Server returned non-2xx status code: 403 Forbidden"
        )));
        assert!(!is_read_only(&anyhow!("404 Not Found")));
    }

    #[test]
    fn safe_relative_path_blocks_traversal() {
        assert_eq!(
            safe_relative_path("chunks.lance/data/0.lance").unwrap(),
            std::path::PathBuf::from("chunks.lance/data/0.lance")
        );
        for bad in ["", "../secret", "a/../b", "a\\b", "/"] {
            assert!(safe_relative_path(bad).is_err(), "{bad:?}");
        }
    }
}
