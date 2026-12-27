//! Optional per-host local configuration at `$FUNES_HOME/config.toml`.
//!
//! Nothing org- or bucket-specific belongs in the funes binary or repo: every developer keeps
//! their own remote aliases and cloud transport overrides here. Absent config means 100% defaults
//! (local memory, standard GCP Application Default Credentials, local GCS file cache enabled).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::{gcs, home, hub};

/// Parsed `$FUNES_HOME/config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Optional GCP Cloud Storage (`gs://`) transport overrides.
    #[serde(default)]
    pub gcs: GcsConfig,
    /// Optional named remote aliases (`alias = "gs://bucket/prefix"` or `"hf://datasets/org/repo"`).
    #[serde(default)]
    pub remotes: BTreeMap<String, String>,
}

/// Optional `[gcs]` settings in `$FUNES_HOME/config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GcsConfig {
    /// Path to a GCP service account JSON key file. When unset, standard Application Default
    /// Credentials (`GOOGLE_APPLICATION_CREDENTIALS`, `gcloud auth application-default login`, or
    /// GCE/GKE metadata server) are used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_account_path: Option<String>,
    /// Custom GCS API endpoint (e.g. a VPC endpoint or `http://127.0.0.1:4443` for
    /// `fake-gcs-server`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Skip signing GCS HTTP requests (for unauthenticated local emulators such as
    /// `fake-gcs-server`). Defaults to `false` (auto-enabled when `STORAGE_EMULATOR_HOST` is set
    /// with no GCP credentials).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_signature: Option<bool>,
    /// Whether to cache immutable remote Lance files on local disk under `$FUNES_HOME/cache/gcs`.
    /// Defaults to `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<bool>,
}

impl GcsConfig {
    /// Whether the local file-grained read-through cache is enabled (default: `true`).
    pub fn cache_enabled(&self) -> bool {
        self.cache.unwrap_or(true)
    }
}

/// Whether `name` is a valid `[remotes]` alias key: lowercase `[a-z0-9_-]`, starting with an
/// ASCII alphanumeric, and never `"local"`.
pub fn is_alias_name(name: &str) -> bool {
    !name.is_empty()
        && name != "local"
        && name.as_bytes()[0].is_ascii_lowercase() | name.as_bytes()[0].is_ascii_digit()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
}

/// Validate a remote target URI for `[remotes]`: must be a valid `gs://…`, `hf://datasets/…`, or
/// `<org>/<repo>` remote spec (never a local path or another alias).
pub fn validate_remote_spec(spec: &str) -> Result<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        bail!("remote URI cannot be empty");
    }
    if trimmed.starts_with("gs://") {
        let (bucket, prefix) = gcs::parse_gcs(trimmed)?;
        return Ok(gcs::format_gcs(&bucket, &prefix));
    }
    if trimmed.starts_with("hf://") {
        hub::parse_hf(trimmed)?;
        return Ok(trimmed.to_string());
    }
    if hub::is_remote_shorthand(trimmed) && !trimmed.contains(':') {
        let expanded = format!("hf://datasets/{trimmed}");
        hub::parse_hf(&expanded)?;
        return Ok(trimmed.to_string());
    }
    bail!(
        "{trimmed:?} is not a remote memory URI — expected `gs://<bucket>[/<prefix>]`, \
         `hf://datasets/<org>/<repo>`, or `<org>/<repo>`"
    )
}

impl Config {
    /// Load `$FUNES_HOME/config.toml`, returning defaults when absent.
    pub fn load() -> Result<Self> {
        Self::load_at(&home::config_file())
    }

    /// Load config from `path`, returning defaults when `path` does not exist.
    pub fn load_at(path: &Path) -> Result<Self> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(anyhow!(e).context(format!("reading {}", path.display()))),
        };
        let cfg: Config = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        cfg.validate()
            .with_context(|| format!("validating {}", path.display()))?;
        Ok(cfg)
    }

    /// Validate all entries in `self`.
    pub fn validate(&self) -> Result<()> {
        for (name, target) in &self.remotes {
            if !is_alias_name(name) {
                bail!(
                    "invalid remote alias {name:?}: use lowercase letters, digits, `-` or `_`, \
                     starting with a letter or digit (and not `local`)"
                );
            }
            validate_remote_spec(target).with_context(|| format!("remote alias {name:?} has invalid target"))?;
        }
        if let Some(ep) = &self.gcs.endpoint {
            let trimmed = ep.trim();
            let rest = trimmed
                .strip_prefix("http://")
                .or_else(|| trimmed.strip_prefix("https://"));
            if rest.is_none_or(|r| r.trim_start_matches('/').is_empty()) {
                bail!("`gcs.endpoint` must be an `http://` or `https://` URL, got {trimmed:?}");
            }
        }
        Ok(())
    }

    /// Write `self` to `$FUNES_HOME/config.toml` atomically.
    pub fn save(&self) -> Result<()> {
        self.save_at(&home::config_file())
    }

    /// Write `self` to `path` atomically (creating parent directories if needed).
    pub fn save_at(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let body = toml::to_string_pretty(self).context("serializing config.toml")?;
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or_else(|| Path::new(".")))
            .context("creating temporary config file")?;
        use std::io::Write as _;
        tmp.write_all(body.as_bytes())
            .context("writing temporary config file")?;
        tmp.flush().context("flushing temporary config file")?;
        tmp.persist(path)
            .map_err(|e| anyhow!(e.error).context(format!("saving {}", path.display())))?;
        Ok(())
    }

    /// Look up a named remote alias, if `spec` names one.
    pub fn resolve_alias<'a>(&'a self, spec: &str) -> Option<&'a str> {
        let trimmed = spec.trim();
        is_alias_name(trimmed)
            .then(|| self.remotes.get(trimmed).map(|s| s.trim()))
            .flatten()
    }
}

/// Resolve `spec` through `$FUNES_HOME/config.toml`'s `[remotes]` map, returning the trimmed target
/// URI when `spec` is a configured alias. Returns `None` if absent or if the config cannot be
/// loaded (callers that need strict config validation call [`Config::load`] explicitly).
pub fn resolve_alias(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if !is_alias_name(trimmed) {
        return None;
    }
    Config::load()
        .ok()
        .and_then(|cfg| cfg.remotes.get(trimmed).map(|s| s.trim().to_string()))
}

/// Starter template written by `funes config init`.
pub const STARTER_TEMPLATE: &str = r#"# funes local configuration (~/.funes/config.toml)
# This file stays on your machine — never commit credentials or internal bucket names to funes.
#
# By default, funes is 100% local (~/.funes/memory). Configure a remote below when you want to
# sync across machines or share a memory with teammates.

[remotes]
# Named remote aliases so you can run `funes bind team`, `funes push team`, or `--memory team`:
# team = "gs://my-team-bucket/funes-memory"
# personal = "hf://datasets/your-user/funes-memory"

[gcs]
# Uses standard GCP Application Default Credentials (`gcloud auth application-default login`,
# GOOGLE_APPLICATION_CREDENTIALS, or Workload Identity) by default.
#
# Optional: override ADC with a specific service account JSON key file:
# service_account_path = "/path/to/service-account.json"
#
# Optional: custom GCS API endpoint (VPC endpoint or local fake-gcs-server emulator):
# endpoint = "http://127.0.0.1:4443"
#
# Optional: local file-grained read cache under ~/.funes/cache/gcs (default: true):
# cache = true
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_config_file_returns_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config::load_at(&dir.path().join("config.toml")).unwrap();
        assert_eq!(cfg, Config::default());
        assert!(cfg.gcs.cache_enabled());
    }

    #[test]
    fn starter_template_parses_as_default_config() {
        let cfg: Config = toml::from_str(STARTER_TEMPLATE).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg, Config::default());
    }

    #[test]
    fn save_and_load_round_trip_aliases_and_gcs_options() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested/config.toml");
        let mut cfg = Config::default();
        cfg.gcs.service_account_path = Some("/etc/gcp/sa.json".into());
        cfg.gcs.endpoint = Some("http://127.0.0.1:4443".into());
        cfg.gcs.cache = Some(false);
        cfg.remotes
            .insert("team".into(), "gs://acme-bucket/funes/backend".into());
        cfg.remotes
            .insert("hub".into(), "hf://datasets/acme/funes-memory".into());
        cfg.remotes.insert("short".into(), "acme/funes-memory".into());

        cfg.save_at(&path).unwrap();
        let loaded = Config::load_at(&path).unwrap();
        assert_eq!(loaded, cfg);
        assert!(!loaded.gcs.cache_enabled());
        assert_eq!(loaded.resolve_alias("team"), Some("gs://acme-bucket/funes/backend"));
        assert_eq!(loaded.resolve_alias("local"), None);
        assert_eq!(loaded.resolve_alias("unknown"), None);
    }

    #[test]
    fn invalid_alias_names_and_targets_are_rejected() {
        for bad in ["", "local", "Team", "-team", "team/sub", "team name"] {
            assert!(!is_alias_name(bad), "should reject {bad:?}");
        }
        for good in ["team", "gcp_prod", "team-1", "01"] {
            assert!(is_alias_name(good), "should accept {good:?}");
        }
        for bad_target in ["", "/local/path", "./rel", "bareword", "gs://", "s3://bucket"] {
            assert!(validate_remote_spec(bad_target).is_err(), "{bad_target:?}");
        }
        assert_eq!(
            validate_remote_spec("gs://my-bucket/sub/").unwrap(),
            "gs://my-bucket/sub"
        );
    }

    #[test]
    fn unknown_fields_in_config_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[gcs]\nservice_account = '/tmp/a.json'\n").unwrap();
        let err = Config::load_at(&path).unwrap_err();
        assert!(format!("{err:#}").contains("unknown field"), "{err:#}");
    }

    #[test]
    fn invalid_gcs_endpoint_scheme_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[gcs]\nendpoint = 'ftp://example.com'\n").unwrap();
        let err = Config::load_at(&path).unwrap_err();
        assert!(format!("{err:#}").contains("http://"), "{err:#}");

        std::fs::write(&path, "[gcs]\nendpoint = 'http://'\n").unwrap();
        assert!(Config::load_at(&path).is_err());
    }

    #[test]
    fn alias_resolution_trims_surrounding_whitespace() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[remotes]\nteam = '  gs://acme-bucket/mem/  '\n").unwrap();
        let cfg = Config::load_at(&path).unwrap();
        assert_eq!(cfg.resolve_alias("team"), Some("gs://acme-bucket/mem/"));
        assert_eq!(cfg.resolve_alias(" team "), Some("gs://acme-bucket/mem/"));
    }
}
