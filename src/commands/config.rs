//! `funes config`: inspect and manage this host's local `$FUNES_HOME/config.toml` (named remote
//! aliases and optional GCS transport overrides). Nothing here ever touches a remote service or
//! writes org-specific settings into a repository.

use std::fmt::Write as _;

use anyhow::{bail, Context, Result};

use crate::config::{self, Config, STARTER_TEMPLATE};
use crate::home;
use crate::memory::{self, Memory};

/// Write a starter `$FUNES_HOME/config.toml`. Refuses to overwrite an existing file unless `force`.
pub fn init(force: bool) -> Result<String> {
    let path = home::config_file();
    if path.exists() && !force {
        bail!(
            "{} already exists — edit it directly, or pass `--force` to reset it to the starter template",
            path.display()
        );
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    std::fs::write(&path, STARTER_TEMPLATE).with_context(|| format!("writing {}", path.display()))?;
    Ok(format!("wrote starter config to {}\n", path.display()))
}

/// Render the effective local configuration and host binding.
pub fn show() -> Result<String> {
    let path = home::config_file();
    let exists = path.is_file();
    let cfg = Config::load()?;
    let bound = memory::binding()?;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "config: {} ({})",
        path.display(),
        if exists { "present" } else { "default — not created" }
    );
    match &bound {
        Some(spec) => {
            let resolved = Memory::parse(spec).label();
            if resolved == *spec {
                let _ = writeln!(out, "bound: {spec}");
            } else {
                let _ = writeln!(out, "bound: {spec} -> {resolved}");
            }
        }
        None => {
            let _ = writeln!(out, "bound: local ({})", home::memory_dir().display());
        }
    }

    let _ = writeln!(out, "\n[gcs]");
    let _ = writeln!(out, "  cache: {}", cfg.gcs.cache_enabled());
    if let Some(sa) = &cfg.gcs.service_account_path {
        let _ = writeln!(out, "  service_account_path: {sa}");
    }
    if let Some(ep) = &cfg.gcs.endpoint {
        let _ = writeln!(out, "  endpoint: {ep}");
    }
    if let Some(skip) = cfg.gcs.skip_signature {
        let _ = writeln!(out, "  skip_signature: {skip}");
    }

    let _ = writeln!(out, "\n[remotes]");
    if cfg.remotes.is_empty() {
        let _ = writeln!(out, "  (none — add one with `funes config set-remote <name> <uri>`)");
    } else {
        for (name, uri) in &cfg.remotes {
            let _ = writeln!(out, "  {name} = {uri}");
        }
    }
    Ok(out)
}

/// Add or update a named remote alias in `$FUNES_HOME/config.toml`.
pub fn set_remote(name: &str, uri: &str) -> Result<String> {
    let name = name.trim();
    if !config::is_alias_name(name) {
        bail!(
            "invalid remote alias {name:?}: use lowercase letters, digits, `-` or `_`, \
             starting with a letter or digit (and not `local`)"
        );
    }
    let validated = config::validate_remote_spec(uri)?;
    let mut cfg = Config::load()?;
    let prev = cfg.remotes.insert(name.to_string(), validated.clone());
    cfg.save()?;
    let verb = if prev.is_some() { "updated" } else { "added" };
    Ok(format!("{verb} remote {name} = {validated}\n"))
}

/// Remove a named remote alias from `$FUNES_HOME/config.toml`.
pub fn rm_remote(name: &str) -> Result<String> {
    let name = name.trim();
    let mut cfg = Config::load()?;
    let Some(removed) = cfg.remotes.remove(name) else {
        bail!("no remote alias {name:?} in {}", home::config_file().display());
    };
    cfg.save()?;
    Ok(format!("removed remote {name} ({removed})\n"))
}
