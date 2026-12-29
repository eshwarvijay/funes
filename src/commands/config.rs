//! `funes config`: inspect and manage this host's local `$FUNES_HOME/config.toml` (named remote
//! aliases and optional GCS transport overrides). Nothing here ever touches a remote service or
//! writes org-specific settings into a repository.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

use crate::config::{self, Config, RepoConfig, STARTER_TEMPLATE};
use crate::home;
use crate::memory::{self, Memory};
use crate::repo_map::{self, RepoMap};
use crate::traces;
use crate::ui::prompt::confirm;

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
        config::set_private_dir_perms(parent);
    }
    std::fs::write(&path, STARTER_TEMPLATE).with_context(|| format!("writing {}", path.display()))?;
    config::set_private_file_perms(&path);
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

    if let Some(author) = &cfg.identity.author {
        let _ = writeln!(out, "\n[identity]");
        let _ = writeln!(out, "  author: {author}");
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

    let _ = writeln!(out, "\n[repo_remotes]");
    if cfg.repo_remotes.is_empty() {
        let _ = writeln!(
            out,
            "  (none — add one with `funes config set-repo <owner/name> <uri-or-alias>`)"
        );
    } else {
        for (repo, target) in &cfg.repo_remotes {
            if let Some(resolved) = cfg.remotes.get(target.trim()) {
                let _ = writeln!(out, "  {repo} = {target} -> {resolved}");
            } else {
                let _ = writeln!(out, "  {repo} = {target}");
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        match config::discover_repo_config(&cwd) {
            Ok(Some((cfg_path, repo_cfg))) => {
                let cwd_str = cwd.to_string_lossy();
                let repo_id = traces::repo::origin_of_cwd(&cwd_str).filter(|r| traces::repo::validate_repo(r).is_ok());
                let declared = config::canonicalize_remote(&repo_cfg.memory.remote);
                let status = match repo_id.as_deref() {
                    None => "unusable — no unambiguous git remote (origin)".to_string(),
                    Some(r) => match cfg.resolve_repo_remote(r) {
                        Some(local) if local == declared => "trusted".to_string(),
                        Some(local) => format!("overridden by ~/.funes/config.toml -> {local}"),
                        None => "untrusted — run `funes config trust-repo`".to_string(),
                    },
                };
                let _ = writeln!(out, "\n[repo .funes.toml]");
                let _ = writeln!(out, "  path: {}", cfg_path.display());
                if let Some(r) = repo_id {
                    let _ = writeln!(out, "  repo: {r}");
                }
                let _ = writeln!(out, "  remote: {} ({status})", repo_cfg.memory.remote);
            }
            Ok(None) => {}
            Err(err) => {
                let _ = writeln!(out, "\n[repo .funes.toml]");
                let _ = writeln!(out, "  status: invalid — {err:#}");
            }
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

/// Set `[identity].author` in `$FUNES_HOME/config.toml`.
pub fn set_author(author: &str) -> Result<String> {
    let validated = config::validate_author(author)?;
    let mut cfg = Config::load()?;
    let prev = cfg.identity.author.replace(validated.clone());
    cfg.save()?;
    let verb = if prev.is_some() { "updated" } else { "set" };
    Ok(format!("{verb} author = {validated}\n"))
}

/// Print the effective resolved author (`FUNES_AUTHOR`, `[identity].author`, or `git config user.email`).
pub fn get_author() -> Result<String> {
    let cfg = Config::load()?;
    let cwd = std::env::current_dir().ok();
    match config::resolve_author(&cfg, cwd.as_deref())? {
        Some(author) => Ok(format!("{author}\n")),
        None => bail!(
            "no author identity configured — run `funes config set-author <email>`, set `FUNES_AUTHOR`, \
             or configure `git config user.email`"
        ),
    }
}

/// Clear `[identity].author` from `$FUNES_HOME/config.toml`.
pub fn clear_author() -> Result<String> {
    let mut cfg = Config::load()?;
    match cfg.identity.author.take() {
        Some(removed) => {
            cfg.save()?;
            Ok(format!("cleared author ({removed})\n"))
        }
        None => Ok("author already unset\n".to_string()),
    }
}

/// Remove a named remote alias from `$FUNES_HOME/config.toml`.
pub fn rm_remote(name: &str) -> Result<String> {
    let name = name.trim();
    let mut cfg = Config::load()?;
    let refs = cfg.repos_referencing_alias(name);
    if !refs.is_empty() {
        bail!(
            "cannot remove remote alias {name:?}: still referenced by `[repo_remotes]` ({}) — \
             remove or update those entries with `funes config rm-repo` first",
            refs.join(", ")
        );
    }
    let Some(removed) = cfg.remotes.remove(name) else {
        bail!("no remote alias {name:?} in {}", home::config_file().display());
    };
    cfg.save()?;
    Ok(format!("removed remote {name} ({removed})\n"))
}

/// Add or update a per-repository remote mapping in `$FUNES_HOME/config.toml`.
pub fn set_repo(repo: &str, target: &str) -> Result<String> {
    let repo = crate::traces::repo::validate_repo(repo)?.to_string();
    let trimmed = target.trim();
    let mut cfg = Config::load()?;
    let stored = if cfg.remotes.contains_key(trimmed) {
        trimmed.to_string()
    } else {
        config::validate_remote_spec(trimmed)?
    };
    // Remove any existing key that matches case-insensitively before inserting.
    let existing_key = cfg.repo_remotes.keys().find(|k| k.eq_ignore_ascii_case(&repo)).cloned();
    let prev = existing_key.and_then(|k| cfg.repo_remotes.remove(&k));
    cfg.repo_remotes.insert(repo.clone(), stored.clone());
    cfg.save()?;
    let verb = if prev.is_some() { "updated" } else { "added" };
    Ok(format!("{verb} repo remote {repo} = {stored}\n"))
}

/// Remove a per-repository remote mapping from `$FUNES_HOME/config.toml`.
pub fn rm_repo(repo: &str) -> Result<String> {
    let repo = crate::traces::repo::validate_repo(repo)?;
    let mut cfg = Config::load()?;
    let key = cfg.repo_remotes.keys().find(|k| k.eq_ignore_ascii_case(repo)).cloned();
    let Some(key) = key else {
        bail!(
            "no `[repo_remotes]` entry for {repo:?} in {}",
            home::config_file().display()
        );
    };
    let removed = cfg.repo_remotes.remove(&key).unwrap_or_default();
    cfg.save()?;
    Ok(format!("removed repo remote {key} ({removed})\n"))
}

/// Trust a repository's checked-in `.funes.toml` (`[memory].remote`) and save its mapping into
/// `$FUNES_HOME/config.toml` `[repo_remotes]`.
pub fn trust_repo(path: Option<&Path>) -> Result<String> {
    let raw_dir = match path {
        Some(p) => p.to_path_buf(),
        None => std::env::current_dir().context("determining current working directory")?,
    };
    if !raw_dir.is_dir() {
        bail!("{} is not a directory", raw_dir.display());
    }
    let dir = traces::repo::canonicalize_local(&raw_dir).with_context(|| format!("resolving {}", raw_dir.display()))?;
    let dir_str = dir.to_string_lossy();
    let repo = traces::repo::origin_of_cwd(&dir_str).ok_or_else(|| {
        anyhow!(
            "{} is not inside a git checkout with an `origin` remote (or a single unambiguous remote)",
            dir.display()
        )
    })?;
    let repo = traces::repo::validate_repo(&repo)?.to_string();
    let root = traces::repo::top_level_of_cwd(&dir_str)
        .ok_or_else(|| anyhow!("cannot find git top-level for {}", dir.display()))?;
    let Some((cfg_path, repo_cfg)) = RepoConfig::load_in(&root)? else {
        bail!(
            "no {} found at repository root {}",
            config::REPO_CONFIG_FILE,
            root.display()
        );
    };
    let remote = repo_cfg.memory.remote;
    let canonical = config::canonicalize_remote(&remote);
    let mut cfg = Config::load()?;
    if cfg.resolve_repo_remote(&repo).as_deref() == Some(canonical.as_str()) {
        return Ok(format!(
            "already trusted repo remote {repo} = {remote} (from {})\n",
            cfg_path.display()
        ));
    }
    let existing_key = cfg.repo_remotes.keys().find(|k| k.eq_ignore_ascii_case(&repo)).cloned();
    let prev = existing_key.and_then(|k| cfg.repo_remotes.remove(&k));
    cfg.repo_remotes.insert(repo.clone(), remote.clone());
    cfg.save()?;
    let verb = if prev.is_some() { "updated" } else { "trusted" };
    Ok(format!(
        "{verb} repo remote {repo} = {remote} (from {})\n",
        cfg_path.display()
    ))
}

/// Record a worktree path's authoritative `origin` repository in `$FUNES_HOME/repo-map.json` so
/// transcripts drained after worktree teardown still attribute to `owner/name`.
pub fn record_worktree(path: &Path, from_checkout: Option<&Path>) -> Result<String> {
    let normalized = repo_map::normalize_abs_key(path)?;
    let clean_path = std::path::PathBuf::from(&normalized);

    let (origin, paths) = match from_checkout {
        None => {
            if !clean_path.is_dir() {
                bail!(
                    "{} does not exist or is not a directory (pass `--from-checkout <CHECKOUT>` to register a removed worktree path)",
                    clean_path.display()
                );
            }
            let (origin, _, paths) = repo_map::verified_live_checkout(&clean_path)?;
            (origin, paths)
        }
        Some(checkout) => {
            if !checkout.is_dir() {
                bail!("`--from-checkout` {} is not an existing directory", checkout.display());
            }
            let checkout_abs = traces::repo::canonicalize_local(checkout)
                .with_context(|| format!("resolving `--from-checkout` {}", checkout.display()))?;
            let (checkout_origin, checkout_canonical_top, _) = repo_map::verified_live_checkout(&checkout_abs)?;
            if clean_path.exists() {
                let (path_origin, _, path_tops) = repo_map::verified_live_checkout(&clean_path)?;
                if !path_origin.eq_ignore_ascii_case(&checkout_origin) {
                    bail!(
                        "worktree {} belongs to {path_origin}, which does not match `--from-checkout` {} ({checkout_origin})",
                        clean_path.display(),
                        checkout.display()
                    );
                }
                (checkout_origin, path_tops)
            } else {
                if checkout_canonical_top.starts_with(&clean_path) || checkout_abs.starts_with(&clean_path) {
                    bail!(
                        "refusing to record ancestor directory {} above checkout {}",
                        clean_path.display(),
                        checkout_canonical_top.display()
                    );
                }
                let mut paths = vec![clean_path.clone()];
                if let (Some(parent), Some(name)) = (clean_path.parent(), clean_path.file_name()) {
                    if let Ok(canon_parent) = traces::repo::canonicalize_local(parent) {
                        let canon_target = canon_parent.join(name);
                        if !checkout_canonical_top.starts_with(&canon_target)
                            && canon_target != clean_path
                            && !paths.contains(&canon_target)
                        {
                            paths.push(canon_target);
                        }
                    }
                }
                (checkout_origin, paths)
            }
        }
    };

    RepoMap::record_paths(&paths, &origin)?;
    Ok(format!("recorded worktree {} -> {origin}\n", clean_path.display()))
}

/// Resolve `repo` to its trusted remote URI from `$FUNES_HOME/config.toml` `[repo_remotes]`.
///
/// If absent locally AND `cwd` is a checkout of `repo` containing a valid `.funes.toml`:
/// - At an interactive terminal: prompts once (`[y/N]`, default no) and persists to
///   `$FUNES_HOME/config.toml` `[repo_remotes]` on confirmation (Trust-On-First-Use).
/// - Off a terminal (CI, scripts, hooks): fails closed, instructing the user to inspect
///   `.funes.toml` and run `funes config trust-repo`.
pub(crate) fn resolve_or_trust_repo_remote(cfg: &Config, repo: &str, cwd: &Path) -> Result<String> {
    let repo = traces::repo::validate_repo(repo)?;
    if let Some(uri) = cfg.resolve_repo_remote(repo) {
        return Ok(uri);
    }
    let cwd_str = cwd.to_string_lossy();
    let same_checkout = traces::repo::origin_of_cwd(&cwd_str).is_some_and(|origin| origin.eq_ignore_ascii_case(repo));
    if same_checkout {
        if let Some((cfg_path, repo_cfg)) = config::discover_repo_config(cwd)? {
            let remote = repo_cfg.memory.remote;
            if !std::io::stdin().is_terminal() || !std::io::stderr().is_terminal() {
                bail!(
                    "{} declares remote {remote:?} for repository {repo}, which is not yet trusted \
                     in ~/.funes/config.toml — inspect it and run `funes config trust-repo` to trust it",
                    cfg_path.display()
                );
            }
            let prompt = format!(
                "{} declares remote {remote} for repository {repo}. Trust and save to ~/.funes/config.toml? [y/N] ",
                cfg_path.display()
            );
            if !confirm(&prompt, false) {
                bail!("declined untrusted repo config {} for {repo}", cfg_path.display());
            }
            let mut updated = Config::load()?;
            let existing_key = updated
                .repo_remotes
                .keys()
                .find(|k| k.eq_ignore_ascii_case(repo))
                .cloned();
            if let Some(k) = existing_key {
                updated.repo_remotes.remove(&k);
            }
            let validated_repo = repo.to_string();
            updated.repo_remotes.insert(validated_repo.clone(), remote.clone());
            updated.save()?;
            eprintln!("trusted repo remote {validated_repo} = {remote} (saved to ~/.funes/config.toml)");
            return Ok(config::canonicalize_remote(&remote));
        }
    }
    bail!(
        "no `[repo_remotes]` entry for {repo:?} in ~/.funes/config.toml — add one with \
         `funes config set-repo {repo} <remote-uri-or-alias>` (or commit `.funes.toml` and run \
         `funes config trust-repo`)"
    )
}
