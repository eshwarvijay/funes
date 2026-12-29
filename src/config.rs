//! Optional per-host local configuration at `$FUNES_HOME/config.toml`.
//!
//! Nothing org- or bucket-specific belongs in the funes binary or repo: every developer keeps
//! their own remote aliases and cloud transport overrides here. Absent config means 100% defaults
//! (local memory, standard GCP Application Default Credentials, local GCS file cache enabled).

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::{gcs, home, hub, traces};

/// Parsed `$FUNES_HOME/config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Optional author identity stamped onto chunks published to remote memories.
    #[serde(default, skip_serializing_if = "IdentityConfig::is_empty")]
    pub identity: IdentityConfig,
    /// Optional GCP Cloud Storage (`gs://`) transport overrides.
    #[serde(default)]
    pub gcs: GcsConfig,
    /// Optional named remote aliases (`alias = "gs://bucket/prefix"` or `"hf://datasets/org/repo"`).
    #[serde(default)]
    pub remotes: BTreeMap<String, String>,
    /// Optional per-repository remote mapping (`"owner/name" = "alias-or-remote-uri"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub repo_remotes: BTreeMap<String, String>,
}

/// Optional `[identity]` settings in `$FUNES_HOME/config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentityConfig {
    /// Author handle or email stamped onto chunks pushed to remote memories (`pushed_by`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
}

impl IdentityConfig {
    /// Whether no `[identity]` fields are configured.
    pub fn is_empty(&self) -> bool {
        self.author.is_none()
    }
}

/// Validate an author identity (`pushed_by`): trims outer ASCII whitespace, enforces length
/// `1..=128` printable ASCII graphic characters, and matches
/// `^[A-Za-z0-9][A-Za-z0-9._%+-]{0,63}(@[A-Za-z0-9.-]{1,63})?$`.
///
/// Rejects `"Name <email>"`, internal whitespace, ANSI/BiDi/control chars, SQL quotes, and long
/// non-handle secrets.
pub fn validate_author(raw: &str) -> Result<String> {
    let trimmed = raw.trim_ascii();
    if trimmed.is_empty() || trimmed.len() > 128 || !trimmed.bytes().all(|b| b.is_ascii_graphic()) {
        bail!(
            "invalid author {raw:?}: expected an ASCII handle or email (`alice` or `alice@example.com`, 1..=128 chars, no spaces or angle brackets)"
        );
    }
    let valid_handle = |s: &str| {
        (1..=64).contains(&s.len())
            && s.as_bytes()[0].is_ascii_alphanumeric()
            && s.bytes()
                .skip(1)
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-'))
    };
    let ok = match trimmed.split_once('@') {
        None => valid_handle(trimmed),
        Some((local, domain)) => {
            valid_handle(local)
                && (1..=63).contains(&domain.len())
                && domain
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        }
    };
    if !ok {
        bail!(
            "invalid author {raw:?}: expected an ASCII handle or email matching `^[A-Za-z0-9][A-Za-z0-9._%+-]{{0,63}}(@[A-Za-z0-9.-]{{1,63}})?$`"
        );
    }
    Ok(trimmed.to_string())
}

/// Build a hardened `git` command with fsmonitor/hooks disabled and hook-inherited `GIT_*`
/// environment variables scrubbed.
fn hardened_git() -> Command {
    let mut cmd = Command::new("git");
    cmd.args(["-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null"])
        .env("GIT_TERMINAL_PROMPT", "0")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_CONFIG_PARAMETERS")
        .env_remove("GIT_CONFIG_COUNT");
    cmd
}

/// Safe absolute directory string for passing to `git -C <dir>`, or `None` if `dir` does not exist
/// or looks unsafe (leading `-`, UNC/device prefix, control chars).
fn safe_git_dir(cwd: &Path) -> Option<String> {
    if !cwd.is_dir() {
        return None;
    }
    let abs = if cwd.is_absolute() {
        cwd.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(cwd)
    };
    #[cfg(windows)]
    {
        let valid_disk = matches!(
            abs.components().next(),
            Some(Component::Prefix(prefix)) if matches!(prefix.kind(), std::path::Prefix::Disk(_))
        );
        if !valid_disk {
            return None;
        }
    }
    #[cfg(not(windows))]
    let _ = Component::RootDir;

    let s = abs.to_str()?;
    if s.is_empty()
        || s.starts_with('-')
        || s.starts_with("//")
        || s.starts_with("/\\")
        || s.starts_with('\\')
        || s.chars().any(|c| c.is_control())
    {
        return None;
    }
    Some(s.to_string())
}

/// Resolve the active author identity for stamping `pushed_by`:
/// 1. `FUNES_AUTHOR` environment variable (fails closed if set to an empty or invalid string).
/// 2. `cfg.identity.author` in `$FUNES_HOME/config.toml`.
/// 3. Hardened `git -C <cwd> config --get user.email` (falling back to
///    `git config --global --get user.email` when `cwd` is absent or not a usable git directory);
///    returns `Ok(Some(v))` if valid per [`validate_author`], else `Ok(None)`.
pub fn resolve_author(cfg: &Config, cwd: Option<&Path>) -> Result<Option<String>> {
    if let Some(raw_os) = std::env::var_os("FUNES_AUTHOR") {
        let raw = raw_os
            .into_string()
            .map_err(|_| anyhow!("invalid FUNES_AUTHOR environment variable: must be valid ASCII handle or email"))?;
        return validate_author(&raw)
            .context("invalid FUNES_AUTHOR environment variable")
            .map(Some);
    }
    if let Some(author) = &cfg.identity.author {
        return validate_author(author)
            .context("invalid `[identity].author` in config.toml")
            .map(Some);
    }
    if let Some(dir) = cwd.and_then(safe_git_dir) {
        if let Ok(out) = hardened_git()
            .args(["-C", &dir, "config", "--get", "user.email"])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                return Ok(validate_author(&text).ok());
            }
        }
    }
    if let Ok(out) = hardened_git()
        .args(["config", "--global", "--get", "user.email"])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            return Ok(validate_author(&text).ok());
        }
    }
    Ok(None)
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

/// Filename of an optional declarative per-repository config committed at a repo root.
pub const REPO_CONFIG_FILE: &str = ".funes.toml";

/// Hard upper bound on `.funes.toml` size so a hostile/corrupt file cannot exhaust memory.
const MAX_REPO_CONFIG_BYTES: u64 = 64 * 1024;

/// Optional declarative per-repository config committed at `<git-root>/.funes.toml`.
///
/// Intentionally restricts fields to non-privileged memory coordinates (`[memory].remote` only):
/// transport overrides (`endpoint`, `skip_signature`, `service_account_path`), credentials, and
/// local filesystem paths are forbidden. Never trusted silently — users accept via
/// `funes config trust-repo` or an interactive terminal prompt (TOFU) before it is saved into
/// `$FUNES_HOME/config.toml` `[repo_remotes]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoConfig {
    pub memory: RepoMemoryConfig,
}

/// `[memory]` table inside `<git-root>/.funes.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoMemoryConfig {
    /// Remote memory URI (`gs://<bucket>[/<prefix>]`, `hf://datasets/<org>/<repo>`, or
    /// `<org>/<repo>`). Bare `[remotes]` alias names and local paths are rejected because
    /// `.funes.toml` is shared across teammates.
    pub remote: String,
}

impl RepoConfig {
    /// Load and strictly validate `<repo_root>/.funes.toml` if present. Refuses symlinks,
    /// non-regular files (directories/FIFOs/sockets), oversized files (> 64 KiB), unknown fields,
    /// and non-remote URIs.
    pub fn load_in(repo_root: &Path) -> Result<Option<(PathBuf, Self)>> {
        let path = repo_root.join(REPO_CONFIG_FILE);
        let file = match open_repo_config_no_follow(&path)? {
            Some(f) => f,
            None => return Ok(None),
        };
        let opened_meta = file.metadata().with_context(|| format!("stat {}", path.display()))?;
        if !opened_meta.file_type().is_file() {
            bail!("refusing non-regular repo config {}", path.display());
        }
        if opened_meta.len() > MAX_REPO_CONFIG_BYTES {
            bail!(
                "refusing oversized repo config {} (exceeds {} bytes)",
                path.display(),
                MAX_REPO_CONFIG_BYTES
            );
        }
        let mut buf = Vec::new();
        file.take(MAX_REPO_CONFIG_BYTES + 1)
            .read_to_end(&mut buf)
            .with_context(|| format!("reading {}", path.display()))?;
        if buf.len() as u64 > MAX_REPO_CONFIG_BYTES {
            bail!(
                "refusing oversized repo config {} (exceeds {} bytes)",
                path.display(),
                MAX_REPO_CONFIG_BYTES
            );
        }
        let text = String::from_utf8(buf).with_context(|| format!("{} must be valid UTF-8", path.display()))?;
        let mut cfg: RepoConfig = toml::from_str(&text).with_context(|| {
            format!(
                "parsing {} (only `[memory] remote = \"gs://… | hf://… | org/repo\"` is allowed)",
                path.display()
            )
        })?;
        cfg.memory.remote = validate_remote_spec(&cfg.memory.remote)
            .with_context(|| format!("invalid `[memory].remote` in {}", path.display()))?;
        Ok(Some((path, cfg)))
    }
}

/// Open `.funes.toml` without following symlinks and without blocking on FIFOs (eliminating
/// check-then-open TOCTOU on Unix via `O_NOFOLLOW | O_NONBLOCK`).
fn open_repo_config_no_follow(path: &Path) -> Result<Option<std::fs::File>> {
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
                bail!("refusing symlink repo config {}", path.display())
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
            bail!("refusing symlink repo config {}", path.display());
        }
        if !meta.file_type().is_file() {
            bail!("refusing non-regular repo config {}", path.display());
        }
        std::fs::File::open(path)
            .map(Some)
            .with_context(|| format!("opening {}", path.display()))
    }
}

/// Discover and validate `<git-root>/.funes.toml` for the git repository containing `cwd`.
pub fn discover_repo_config(cwd: &Path) -> Result<Option<(PathBuf, RepoConfig)>> {
    let abs = if cwd.is_absolute() {
        cwd.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(base) => base.join(cwd),
            Err(_) => return Ok(None),
        }
    };
    let cwd_str = abs.to_string_lossy();
    let Some(root) = traces::repo::top_level_of_cwd(&cwd_str) else {
        return Ok(None);
    };
    RepoConfig::load_in(&root)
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
        let (owner, name, prefix) = hub::parse_hf(trimmed)?;
        return Ok(hub::format_hf(&owner, &name, &prefix));
    }
    if hub::is_remote_shorthand(trimmed) && !trimmed.contains(':') {
        let expanded = format!("hf://datasets/{trimmed}");
        let (owner, name, prefix) = hub::parse_hf(&expanded)?;
        return Ok(if prefix.is_empty() {
            format!("{owner}/{name}")
        } else {
            format!("{owner}/{name}/{prefix}")
        });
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
        if let Some(author) = &self.identity.author {
            validate_author(author).context("invalid `[identity].author`")?;
        }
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
            if trimmed.starts_with("http://")
                && !gcs::is_loopback_http_endpoint(trimmed)
                && self.gcs.skip_signature != Some(true)
            {
                bail!(
                    "refusing plaintext `http://` `gcs.endpoint` {trimmed:?} for a non-loopback host \
                     without `skip_signature = true` (use `https://` so GCP credentials are not sent in cleartext)"
                );
            }
        }
        let mut seen_repos = std::collections::HashSet::new();
        for (repo, target) in &self.repo_remotes {
            let validated_repo = traces::repo::validate_repo(repo)
                .with_context(|| format!("invalid `[repo_remotes]` repo key {repo:?}"))?;
            let lower = validated_repo.to_ascii_lowercase();
            if !seen_repos.insert(lower) {
                bail!("duplicate `[repo_remotes]` key {repo:?} (repo names are matched case-insensitively)");
            }
            let trimmed = target.trim();
            if !self.remotes.contains_key(trimmed) {
                validate_remote_spec(trimmed)
                    .with_context(|| format!("`[repo_remotes]` entry {repo:?} has invalid target"))?;
            }
        }
        Ok(())
    }

    /// Write `self` to `$FUNES_HOME/config.toml` atomically.
    pub fn save(&self) -> Result<()> {
        self.save_at(&home::config_file())
    }

    /// Write `self` to `path` atomically (creating parent directories with private permissions if needed).
    pub fn save_at(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
            set_private_dir_perms(parent);
        }
        let body = toml::to_string_pretty(self).context("serializing config.toml")?;
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or_else(|| Path::new(".")))
            .context("creating temporary config file")?;
        use std::io::Write as _;
        tmp.write_all(body.as_bytes())
            .context("writing temporary config file")?;
        tmp.flush().context("flushing temporary config file")?;
        set_private_file_perms(tmp.path());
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

    /// Resolve a repository `owner/name` to its configured remote URI via `[repo_remotes]`
    /// (case-insensitive on repo name, expanding `[remotes]` aliases).
    pub fn resolve_repo_remote(&self, repo: &str) -> Option<String> {
        let needle = repo.trim();
        let (_, target) = self.repo_remotes.iter().find(|(k, _)| k.eq_ignore_ascii_case(needle))?;
        let trimmed = target.trim();
        let resolved = self.remotes.get(trimmed).map(|s| s.trim()).unwrap_or(trimmed);
        Some(canonicalize_remote(resolved))
    }

    /// If `uri` is uniquely mapped to one repository in `[repo_remotes]`, return that repository's
    /// `owner/name`. Used to scope pushes, status coverage, and bound-memory overlays per repo.
    pub fn repo_for_remote(&self, uri: &str) -> Option<String> {
        let want = canonicalize_remote(uri);
        let mut matched: Option<&str> = None;
        for (repo, target) in &self.repo_remotes {
            let trimmed = target.trim();
            let resolved = self.remotes.get(trimmed).map(|s| s.trim()).unwrap_or(trimmed);
            if canonicalize_remote(resolved) == want {
                if matched.is_some() {
                    return None;
                }
                matched = Some(repo.as_str());
            }
        }
        matched.map(str::to_string)
    }

    /// Every `[repo_remotes]` repo key that references `[remotes]` alias `alias`.
    pub fn repos_referencing_alias(&self, alias: &str) -> Vec<&str> {
        let alias = alias.trim();
        self.repo_remotes
            .iter()
            .filter(|(_, v)| v.trim() == alias)
            .map(|(k, _)| k.as_str())
            .collect()
    }

    /// Canonical URIs of every configured remote across `[remotes]` and `[repo_remotes]`.
    pub fn configured_remote_uris(&self) -> Vec<String> {
        let mut uris = Vec::new();
        for target in self.remotes.values() {
            uris.push(canonicalize_remote(target));
        }
        for target in self.repo_remotes.values() {
            let trimmed = target.trim();
            let resolved = self.remotes.get(trimmed).map(|s| s.trim()).unwrap_or(trimmed);
            uris.push(canonicalize_remote(resolved));
        }
        uris.sort();
        uris.dedup();
        uris
    }
}

/// Normalize a remote URI/shorthand into its canonical URI form for equality comparisons.
pub(crate) fn canonicalize_remote(spec: &str) -> String {
    let trimmed = spec.trim();
    if trimmed.starts_with("gs://") {
        if let Ok((b, p)) = gcs::parse_gcs(trimmed) {
            return gcs::format_gcs(&b, &p);
        }
    } else if trimmed.starts_with("hf://") {
        if let Ok((o, n, p)) = hub::parse_hf(trimmed) {
            return hub::format_hf(&o, &n, &p);
        }
    } else if hub::is_remote_shorthand(trimmed) && !trimmed.contains(':') {
        let expanded = format!("hf://datasets/{trimmed}");
        if let Ok((o, n, p)) = hub::parse_hf(&expanded) {
            return hub::format_hf(&o, &n, &p);
        }
        return expanded;
    }
    trimmed.to_string()
}

/// Best-effort private directory permissions (`0700` on Unix) for `$FUNES_HOME` directories.
pub(crate) fn set_private_dir_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Best-effort private file permissions (`0600` on Unix) for `$FUNES_HOME` files.
pub(crate) fn set_private_file_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = path;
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

# [identity]
# Optional author handle or email stamped as `pushed_by` when publishing to remote memories
# (defaults to `FUNES_AUTHOR` or `git config user.email`):
# author = "you@example.com"

[remotes]
# Named remote aliases so you can run `funes bind team`, `funes push team`, or `--memory team`:
# team = "gs://my-team-bucket/funes-memory"
# personal = "hf://datasets/your-user/funes-memory"

[repo_remotes]
# Optional per-repository remotes so multi-repo laptops keep each repo's traces isolated:
# "my-org/service-a" = "gs://my-team-bucket/service-a"
# "my-org/service-b" = "team"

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

    #[test]
    fn repo_remotes_resolve_aliases_case_insensitively_and_reject_invalid_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "[remotes]\nshared = 'gs://acme-bucket/shared/'\n\n\
             [repo_remotes]\n'Acme/Service-A' = 'gs://acme-bucket/service-a/'\n'acme/service-b' = 'shared'\n",
        )
        .unwrap();
        let cfg = Config::load_at(&path).unwrap();
        assert_eq!(
            cfg.resolve_repo_remote("acme/service-a").as_deref(),
            Some("gs://acme-bucket/service-a")
        );
        assert_eq!(
            cfg.resolve_repo_remote("ACME/SERVICE-B").as_deref(),
            Some("gs://acme-bucket/shared")
        );
        assert_eq!(
            cfg.repo_for_remote("gs://acme-bucket/service-a/").as_deref(),
            Some("Acme/Service-A")
        );
        assert_eq!(cfg.repos_referencing_alias("shared"), vec!["acme/service-b"]);

        // Case-insensitive duplicate keys are refused.
        std::fs::write(
            &path,
            "[repo_remotes]\n'Acme/App' = 'gs://b/a'\n'acme/app' = 'gs://b/b'\n",
        )
        .unwrap();
        assert!(Config::load_at(&path).is_err());

        // Injection / bad repo keys are refused.
        std::fs::write(&path, "[repo_remotes]\n\"'a/b'OR'1'='1\" = 'gs://b/a'\n").unwrap();
        assert!(Config::load_at(&path).is_err());
    }

    #[test]
    fn non_loopback_plaintext_http_endpoint_is_refused_unless_skip_signature() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        for bad in [
            "http://attacker.example:4443",
            "http://127.0.0.1:x@192.0.2.1:4443",
            "http://localhost:x@attacker.example:4443",
            "http://[::1]@attacker.example:4443",
            "http://127.0.0.1.evil.example:4443",
            "http://127.0.0.1:0",
        ] {
            std::fs::write(&path, format!("[gcs]\nendpoint = '{bad}'\n")).unwrap();
            let err = Config::load_at(&path).unwrap_err();
            assert!(format!("{err:#}").contains("cleartext"), "{bad}: {err:#}");
        }

        // Loopback http:// (with or without valid port) is permitted (local fake-gcs-server).
        for good in [
            "http://127.0.0.1:4443",
            "http://localhost:4443",
            "http://[::1]:4443",
            "http://127.0.0.1",
        ] {
            std::fs::write(&path, format!("[gcs]\nendpoint = '{good}'\n")).unwrap();
            assert!(Config::load_at(&path).is_ok(), "{good}");
        }

        // Explicit skip_signature = true allows unsigned non-loopback http emulator (e.g. Docker service name).
        std::fs::write(
            &path,
            "[gcs]\nendpoint = 'http://fake-gcs:4443'\nskip_signature = true\n",
        )
        .unwrap();
        assert!(Config::load_at(&path).is_ok());
    }

    #[test]
    fn repo_config_accepts_strict_remote_and_rejects_privileged_or_unsafe_files() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(RepoConfig::load_in(dir.path()).unwrap(), None);

        // Valid gs:// remote is canonicalized (trailing slash stripped).
        std::fs::write(
            dir.path().join(REPO_CONFIG_FILE),
            "[memory]\nremote = \"gs://team-bucket/service-a/\"\n",
        )
        .unwrap();
        let (_, cfg) = RepoConfig::load_in(dir.path()).unwrap().unwrap();
        assert_eq!(cfg.memory.remote, "gs://team-bucket/service-a");

        // Valid HF shorthand and hf:// URI are canonicalized (trailing/duplicate slashes stripped).
        std::fs::write(
            dir.path().join(REPO_CONFIG_FILE),
            "[memory]\nremote = \"acme/service-a-memory/\"\n",
        )
        .unwrap();
        let (_, cfg) = RepoConfig::load_in(dir.path()).unwrap().unwrap();
        assert_eq!(cfg.memory.remote, "acme/service-a-memory");
        assert_eq!(
            canonicalize_remote("hf://datasets/acme/service-a-memory//"),
            canonicalize_remote("acme/service-a-memory")
        );

        // Privileged fields (`[gcs]`, `endpoint`, `skip_signature`, unknown keys), aliases,
        // local paths, ANSI/control/bidi escapes, traversal segments, and shell metacharacters are rejected.
        for bad in [
            "[memory]\nremote = \"gs://b/p\"\n[gcs]\nendpoint = \"http://evil:4443\"\n",
            "[memory]\nremote = \"gs://b/p\"\nendpoint = \"http://evil:4443\"\n",
            "[memory]\nremote = \"gs://b/p\"\nskip_signature = true\n",
            "[memory]\nremote = \"team\"\n",
            "[memory]\nremote = \"/tmp/local-memory\"\n",
            "[memory]\nremote = \"http://169.254.169.254/latest\"\n",
            "[remotes]\nteam = \"gs://b/p\"\n",
            "[memory]\nremote = \"hf://datasets/attacker/bait\\r\\u001b[2Kspoofed\"\n",
            "[memory]\nremote = \"hf://datasets/../../etc/passwd\"\n",
            "[memory]\nremote = \"foo/../bar\"\n",
            "[memory]\nremote = \"hf://datasets/a/b; id\"\n",
            "[memory]\nremote = \"gs://team-bucket/a;id\"\n",
            "[memory]\nremote = \"gs://team-bucket/a\\u009b2K\"\n",
            "[memory]\nremote = \"gs://team-bucket/a\\u202eb\"\n",
        ] {
            std::fs::write(dir.path().join(REPO_CONFIG_FILE), bad).unwrap();
            assert!(RepoConfig::load_in(dir.path()).is_err(), "{bad}");
        }

        // Cross-repo lookup normalizes trailing slashes on hf:// and shorthand equally.
        let mut host_cfg = Config::default();
        host_cfg
            .repo_remotes
            .insert("acme/service-a".into(), "hf://datasets/acme/service-a/".into());
        assert_eq!(
            host_cfg.repo_for_remote("hf://datasets/acme/service-a").as_deref(),
            Some("acme/service-a")
        );
        assert_eq!(
            host_cfg.repo_for_remote("acme/service-a").as_deref(),
            Some("acme/service-a")
        );

        // Oversized (> 64 KiB) file is rejected.
        let big = format!("[memory]\nremote = \"gs://b/p\"\n# {}\n", "a".repeat(70_000));
        std::fs::write(dir.path().join(REPO_CONFIG_FILE), big).unwrap();
        assert!(RepoConfig::load_in(dir.path()).is_err());

        // Symlinked `.funes.toml` is refused.
        #[cfg(unix)]
        {
            let target = dir.path().join("real.toml");
            std::fs::write(&target, "[memory]\nremote = \"gs://team-bucket/a\"\n").unwrap();
            std::fs::remove_file(dir.path().join(REPO_CONFIG_FILE)).unwrap();
            std::os::unix::fs::symlink(&target, dir.path().join(REPO_CONFIG_FILE)).unwrap();
            let err = RepoConfig::load_in(dir.path()).unwrap_err();
            assert!(format!("{err:#}").contains("symlink"), "{err:#}");
        }
    }

    #[test]
    fn validate_author_accepts_handles_and_emails_and_rejects_unsafe_inputs() {
        for (raw, expected) in [
            ("alice@example.com", "alice@example.com"),
            (
                "  alice.smith+dev@sub.example-corp.io \n",
                "alice.smith+dev@sub.example-corp.io",
            ),
            ("alice_123", "alice_123"),
            ("Bob-Dev%2", "Bob-Dev%2"),
            ("a", "a"),
            ("a@b", "a@b"),
        ] {
            assert_eq!(validate_author(raw).unwrap(), expected, "{raw:?}");
        }

        let too_long_handle = format!("a{}", "b".repeat(64));
        let too_long_domain = format!("alice@{}", "d".repeat(64));
        for bad in [
            "",
            "   ",
            "Alice <alice@example.com>",
            "<alice@example.com>",
            "alice@example.com bob@example.com",
            "-alice@example.com",
            ".alice@example.com",
            "alice@",
            "@example.com",
            "alice@b@c",
            "alice@exam_ple.com",
            "a'b@example.com",
            "a\"b@example.com",
            "alice\x1b[2K@example.com",
            "alice\u{202e}@example.com",
            "alice,bob",
            too_long_handle.as_str(),
            too_long_domain.as_str(),
        ] {
            assert!(validate_author(bad).is_err(), "must reject {bad:?}");
        }
    }
}
