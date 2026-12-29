//! End-to-end tests for worktree lease preservation (`$FUNES_HOME/repo-map.json`,
//! `funes config record-worktree`), fail-closed `tool_use` path attribution, `--no-embed`,
//! repo-scoped `--repo` embedding, `--wait-lock`, and in-place `funes index --repair-repos`.

mod support;

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use funes::memory::dataset;
use funes::memory::lock::MemoryLock;

fn funes_cmd(funes_home: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_funes"));
    cmd.args(args)
        .env("FUNES_HOME", funes_home)
        .env("HF_HOME", support::hf_home())
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .env("FUNES_NO_TELEMETRY", "1")
        .env_remove("FUNES_MEMORY")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR");
    cmd.output().unwrap()
}

fn init_git_repo(dir: &Path, origin_url: &str, upstream_url: Option<&str>) {
    fs::create_dir_all(dir).unwrap();
    let run_git = |args: &[&str]| {
        let st = Command::new("git")
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-C",
                dir.to_str().unwrap(),
            ])
            .args(args)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .env_remove("GIT_COMMON_DIR")
            .status()
            .unwrap();
        assert!(st.success(), "git {args:?} in {}", dir.display());
    };
    run_git(&["init", "-q"]);
    run_git(&["remote", "add", "origin", origin_url]);
    if let Some(up) = upstream_url {
        run_git(&["remote", "add", "upstream", up]);
    }
    fs::write(dir.join("README.md"), "hello\n").unwrap();
    run_git(&["add", "README.md"]);
    run_git(&["commit", "-q", "-m", "initial"]);
}

fn add_git_worktree(primary: &Path, wt: &Path, branch: &str) {
    if let Some(parent) = wt.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let st = Command::new("git")
        .args([
            "-C",
            primary.to_str().unwrap(),
            "worktree",
            "add",
            "-q",
            "-b",
            branch,
            wt.to_str().unwrap(),
        ])
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR")
        .status()
        .unwrap();
    assert!(st.success(), "git worktree add {}", wt.display());
}

async fn rows_by_turn(home: &Path) -> BTreeMap<(String, String), (String, bool)> {
    let ds = dataset::open(&dataset::table_uri(home.join("memory")), HashMap::new())
        .await
        .unwrap();
    let batches = dataset::scan_rows(&ds, &["session_id", "turn_uuid", "repo", "vector"], None, None)
        .await
        .unwrap();
    let mut map = BTreeMap::new();
    for b in &batches {
        let sids = dataset::strs(b, "session_id");
        let tids = dataset::strs(b, "turn_uuid");
        let repos = dataset::strs(b, "repo");
        let vecs = dataset::vectors(b, "vector");
        for i in 0..b.num_rows() {
            map.insert(
                (sids.get(i).to_string(), tids.get(i).to_string()),
                (repos.get(i).to_string(), vecs.get(i).is_some()),
            );
        }
    }
    map
}

#[tokio::test]
async fn worktree_lease_map_records_origin_only_and_resolves_deleted_worktrees_safely() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let non_git_parent = tmp.path().join("workspace");
    fs::create_dir_all(&non_git_parent).unwrap();

    let primary = non_git_parent.join("alpha");
    init_git_repo(
        &primary,
        "git@github.com:acme/alpha-fork.git",
        Some("https://github.com/oss/alpha-upstream.git"),
    );

    let wt1 = tmp.path().join("wt").join("app-1");
    let wt10 = tmp.path().join("wt").join("app-10");
    add_git_worktree(&primary, &wt1, "feat/one");

    // Refusals: relative path, non-git parent directory, and repo with no origin.
    assert!(!funes_cmd(&home, &["config", "record-worktree", "relative/wt"])
        .status
        .success());
    assert!(
        !funes_cmd(&home, &["config", "record-worktree", non_git_parent.to_str().unwrap()])
            .status
            .success()
    );

    let no_remote = tmp.path().join("no-remote");
    fs::create_dir_all(&no_remote).unwrap();
    assert!(Command::new("git")
        .args(["-C", no_remote.to_str().unwrap(), "init", "-q"])
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .status()
        .unwrap()
        .success());
    assert!(
        !funes_cmd(&home, &["config", "record-worktree", no_remote.to_str().unwrap()])
            .status
            .success()
    );

    // Hold `store.lock` while running `record-worktree` to prove zero `MemoryLock` dependency.
    let held_lock = MemoryLock::acquire_in(&home.join("memory")).unwrap();
    let t0 = Instant::now();
    let rec = funes_cmd(&home, &["config", "record-worktree", wt1.to_str().unwrap()]);
    support::assert_success(&rec);
    assert!(t0.elapsed() < Duration::from_secs(2));
    assert!(String::from_utf8_lossy(&rec.stdout).contains("acme/alpha-fork"));
    drop(held_lock);

    // Tear down `wt1` before indexing its transcript.
    fs::remove_dir_all(&wt1).unwrap();
    assert!(!wt1.exists());

    let turns_dir = tmp.path().join("turns");
    fs::create_dir_all(&turns_dir).unwrap();
    let wt1_sub = wt1.join("crates/core");
    fs::write(
        turns_dir.join("deleted.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"s-wt1\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-28T10:00:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"deleted worktree subdirectory attribution\"}}]}}\n\
             {{\"format\":1,\"session_id\":\"s-wt10\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-28T10:01:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"unrecorded sibling prefix must not match\"}}]}}\n",
            serde_json::to_string(wt1_sub.to_str().unwrap()).unwrap(),
            serde_json::to_string(wt10.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();

    let idx = funes_cmd(&home, &["index", turns_dir.to_str().unwrap(), "--no-embed", "--yes"]);
    support::assert_success(&idx);

    let stored = rows_by_turn(&home).await;
    // Authoritative `origin` ONLY (`acme/alpha-fork`), NEVER `oss/alpha-upstream`, and unembedded!
    assert_eq!(
        stored[&("s-wt1".into(), "t1".into())],
        ("acme/alpha-fork".into(), false)
    );
    // Sibling `/wt/app-10` did NOT match `/wt/app-1`!
    assert_eq!(stored[&("s-wt10".into(), "t1".into())], (String::new(), false));
}

#[tokio::test]
async fn live_checkout_index_auto_populates_linked_worktrees_before_teardown() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let primary = tmp.path().join("primary");
    init_git_repo(&primary, "https://github.com/acme/auto-lease.git", None);

    let linked = tmp.path().join("linked-wt");
    add_git_worktree(&primary, &linked, "feat/linked");
    let linked_canon = funes::traces::repo::canonicalize_local(&linked).unwrap();

    // Index a session in `primary` -> auto-registers `linked` in `repo-map.json`.
    let turns1 = tmp.path().join("turns1");
    fs::create_dir_all(&turns1).unwrap();
    fs::write(
        turns1.join("p.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"s-prim\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-28T11:00:00Z\",\"role\":\"user\",\"harness\":\"pi\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"indexing live primary\"}}]}}\n",
            serde_json::to_string(primary.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&funes_cmd(
        &home,
        &["index", turns1.to_str().unwrap(), "--no-embed", "--yes"],
    ));

    // Delete `linked` worktree, then index a late transcript recorded under `linked_canon`.
    fs::remove_dir_all(&linked).unwrap();
    let turns2 = tmp.path().join("turns2");
    fs::create_dir_all(&turns2).unwrap();
    fs::write(
        turns2.join("late.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"s-late\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-28T11:05:00Z\",\"role\":\"user\",\"harness\":\"pi\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"late worktree turn after teardown\"}}]}}\n",
            serde_json::to_string(linked_canon.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&funes_cmd(
        &home,
        &["index", turns2.to_str().unwrap(), "--no-embed", "--yes"],
    ));

    let stored = rows_by_turn(&home).await;
    assert_eq!(
        stored[&("s-late".into(), "t1".into())],
        ("acme/auto-lease".into(), false)
    );
}

#[tokio::test]
async fn tool_use_attribution_handles_parent_cwd_and_isolates_multi_repo_sessions() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let workspace = tmp.path().join("workspace");
    let repo_a = workspace.join("svc-a");
    let repo_b = workspace.join("svc-b");
    init_git_repo(&repo_a, "https://github.com/acme/svc-a.git", None);
    init_git_repo(&repo_b, "https://github.com/acme/svc-b.git", None);

    let file_a = repo_a.join("README.md");
    let tool_read_a = serde_json::json!({"Path": file_a.to_str().unwrap()}).to_string();
    let tool_git_b = serde_json::json!({
        "CommandLine": format!("git -C '{}' status", repo_b.display())
    })
    .to_string();

    let turns_dir = tmp.path().join("turns");
    fs::create_dir_all(&turns_dir).unwrap();

    // 1. Single-repo session with `cwd: null` (agy missing-cwd race): all turns attribute to `acme/svc-a`.
    let s_single = [
        serde_json::json!({
            "format": 1, "session_id": "agy-single", "turn_uuid": "t0", "seq": 0,
            "ts": "2026-12-28T12:00:00Z", "role": "user", "harness": "agy",
            "blocks": [{"block_type": "text", "text": "inspect svc-a"}]
        }),
        serde_json::json!({
            "format": 1, "session_id": "agy-single", "turn_uuid": "t1", "seq": 1,
            "ts": "2026-12-28T12:00:01Z", "role": "assistant", "harness": "agy",
            "blocks": [{"block_type": "tool_use", "text": tool_read_a, "tool_name": "read_file"}]
        }),
        serde_json::json!({
            "format": 1, "session_id": "agy-single", "turn_uuid": "t2", "seq": 2,
            "ts": "2026-12-28T12:00:02Z", "role": "user", "harness": "agy",
            "blocks": [{"block_type": "text", "text": "looks good!"}]
        }),
    ];

    // 2. Multi-repo session launched from non-git `workspace`:
    //    - Group 0 (t0, t1): touches svc-a -> "acme/svc-a"
    //    - Group 1 (t2, t3): touches svc-b -> "acme/svc-b"
    //    - Group 2 (t4, t5): touches BOTH -> "" (fail closed)
    //    - Group 3 (t6): touches 0 paths -> "" (fail closed)
    let ws = workspace.to_str().unwrap();
    let s_multi = [
        serde_json::json!({
            "format": 1, "session_id": "agy-multi", "cwd": ws, "turn_uuid": "t0", "seq": 0,
            "ts": "2026-12-28T12:01:00Z", "role": "user", "harness": "agy",
            "blocks": [{"block_type": "text", "text": "check svc-a"}]
        }),
        serde_json::json!({
            "format": 1, "session_id": "agy-multi", "cwd": ws, "turn_uuid": "t1", "seq": 1,
            "ts": "2026-12-28T12:01:01Z", "role": "assistant", "harness": "agy",
            "blocks": [{"block_type": "tool_use", "text": tool_read_a, "tool_name": "read_file"}]
        }),
        serde_json::json!({
            "format": 1, "session_id": "agy-multi", "cwd": ws, "turn_uuid": "t2", "seq": 2,
            "ts": "2026-12-28T12:01:02Z", "role": "user", "harness": "agy",
            "blocks": [{"block_type": "text", "text": "now check svc-b"}]
        }),
        serde_json::json!({
            "format": 1, "session_id": "agy-multi", "cwd": ws, "turn_uuid": "t3", "seq": 3,
            "ts": "2026-12-28T12:01:03Z", "role": "assistant", "harness": "agy",
            "blocks": [{"block_type": "tool_use", "text": tool_git_b, "tool_name": "run_command"}]
        }),
        serde_json::json!({
            "format": 1, "session_id": "agy-multi", "cwd": ws, "turn_uuid": "t4", "seq": 4,
            "ts": "2026-12-28T12:01:04Z", "role": "user", "harness": "agy",
            "blocks": [{"block_type": "text", "text": "diff both repos"}]
        }),
        serde_json::json!({
            "format": 1, "session_id": "agy-multi", "cwd": ws, "turn_uuid": "t5", "seq": 5,
            "ts": "2026-12-28T12:01:05Z", "role": "assistant", "harness": "agy",
            "blocks": [
                {"block_type": "tool_use", "text": tool_read_a, "tool_name": "read_file"},
                {"block_type": "tool_use", "text": tool_git_b, "tool_name": "run_command"}
            ]
        }),
        serde_json::json!({
            "format": 1, "session_id": "agy-multi", "cwd": ws, "turn_uuid": "t6", "seq": 6,
            "ts": "2026-12-28T12:01:06Z", "role": "user", "harness": "agy",
            "blocks": [{"block_type": "text", "text": "wrap up summary"}]
        }),
    ];

    let mut content = String::new();
    for line in s_single.iter().chain(s_multi.iter()) {
        content.push_str(&line.to_string());
        content.push('\n');
    }
    fs::write(turns_dir.join("agy.funes.jsonl"), content).unwrap();

    support::assert_success(&funes_cmd(
        &home,
        &["index", turns_dir.to_str().unwrap(), "--no-embed", "--yes"],
    ));

    let stored = rows_by_turn(&home).await;
    for tid in ["t0", "t1", "t2"] {
        assert_eq!(stored[&("agy-single".into(), tid.into())].0, "acme/svc-a", "{tid}");
    }
    assert_eq!(stored[&("agy-multi".into(), "t0".into())].0, "acme/svc-a");
    assert_eq!(stored[&("agy-multi".into(), "t1".into())].0, "acme/svc-a");
    assert_eq!(stored[&("agy-multi".into(), "t2".into())].0, "acme/svc-b");
    assert_eq!(stored[&("agy-multi".into(), "t3".into())].0, "acme/svc-b");
    assert_eq!(stored[&("agy-multi".into(), "t4".into())].0, "");
    assert_eq!(stored[&("agy-multi".into(), "t5".into())].0, "");
    assert_eq!(stored[&("agy-multi".into(), "t6".into())].0, "");
}

#[tokio::test]
async fn repair_repos_and_repo_scoped_embedding_work_in_place_without_cross_repo_override() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let repo_a = tmp.path().join("repo-a");
    let repo_b = tmp.path().join("repo-b");
    init_git_repo(&repo_a, "https://github.com/acme/svc-a.git", None);
    init_git_repo(&repo_b, "https://github.com/acme/svc-b.git", None);

    // Simulate two worktrees that were already deleted BEFORE `repo-map.json` knew about them.
    let gone_wt_cwd = tmp.path().join("gone-wt-cwd");
    let gone_wt_tool = tmp.path().join("gone-wt-tool");
    let gone_tool_json = serde_json::json!({
        "TargetFile": gone_wt_tool.join("src/lib.rs").to_str().unwrap()
    })
    .to_string();

    let turns_dir = tmp.path().join("turns");
    fs::create_dir_all(&turns_dir).unwrap();
    let lines = [
        // Unattributed session 1: dead `cwd`
        serde_json::json!({
            "format": 1, "session_id": "s-dead-cwd", "cwd": gone_wt_cwd.to_str().unwrap(),
            "turn_uuid": "t1", "seq": 0, "ts": "2026-12-28T13:00:00Z", "role": "user", "harness": "claude",
            "blocks": [{"block_type": "text", "text": "alpha feature implemented in ephemeral worktree"}]
        }),
        // Unattributed session 2: `cwd: null` + `tool_use` inside dead worktree
        serde_json::json!({
            "format": 1, "session_id": "s-dead-tool", "turn_uuid": "t1", "seq": 0,
            "ts": "2026-12-28T13:01:00Z", "role": "assistant", "harness": "agy",
            "blocks": [{"block_type": "tool_use", "text": gone_tool_json, "tool_name": "edit_file"}]
        }),
        // Attributed session 3 in `repo_b` (must NOT be embedded or overwritten by `--repo acme/svc-a`!)
        serde_json::json!({
            "format": 1, "session_id": "s-beta", "cwd": repo_b.to_str().unwrap(),
            "turn_uuid": "t1", "seq": 0, "ts": "2026-12-28T13:02:00Z", "role": "user", "harness": "pi",
            "blocks": [{"block_type": "text", "text": "beta backlog chunk that should stay unembedded"}]
        }),
        // Mixed-turn-group session 4: Turn 0 (`user`) has live `cwd = repo_b` (`acme/svc-b`),
        // Turn 1 (`assistant`, same group!) has `cwd: null` + `tool_use` inside `gone_wt_tool` (`acme/svc-a`).
        // `--repair-repos` MUST keep Turn 1 fail-closed (`""`) even after `gone_wt_tool` is registered!
        serde_json::json!({
            "format": 1, "session_id": "s-mixed-grp", "cwd": repo_b.to_str().unwrap(),
            "turn_uuid": "t0", "seq": 0, "ts": "2026-12-28T13:03:00Z", "role": "user", "harness": "agy",
            "blocks": [{"block_type": "text", "text": "start in repo_b"}]
        }),
        serde_json::json!({
            "format": 1, "session_id": "s-mixed-grp", "turn_uuid": "t1", "seq": 1,
            "ts": "2026-12-28T13:03:01Z", "role": "assistant", "harness": "agy",
            "blocks": [{"block_type": "tool_use", "text": gone_tool_json, "tool_name": "edit_file"}]
        }),
    ];
    let mut body = String::new();
    for l in &lines {
        body.push_str(&l.to_string());
        body.push('\n');
    }
    fs::write(turns_dir.join("batch.funes.jsonl"), body).unwrap();

    // Step 1: Ingest with `--no-embed --repo acme/svc-a` — proves `--repo` NEVER overrides `Chunk.repo`!
    support::assert_success(&funes_cmd(
        &home,
        &[
            "index",
            turns_dir.to_str().unwrap(),
            "--no-embed",
            "--repo",
            "acme/svc-a",
            "--yes",
        ],
    ));
    let before = rows_by_turn(&home).await;
    assert_eq!(before[&("s-dead-cwd".into(), "t1".into())], (String::new(), false));
    assert_eq!(before[&("s-dead-tool".into(), "t1".into())], (String::new(), false));
    assert_eq!(
        before[&("s-beta".into(), "t1".into())],
        ("acme/svc-b".into(), false),
        "`--repo` on `funes index` must never stamp or override ingested chunks' repo"
    );

    // Step 2: Register both removed worktrees via `--from-checkout <repo_a>`.
    for wt in [&gone_wt_cwd, &gone_wt_tool] {
        support::assert_success(&funes_cmd(
            &home,
            &[
                "config",
                "record-worktree",
                wt.to_str().unwrap(),
                "--from-checkout",
                repo_a.to_str().unwrap(),
            ],
        ));
    }

    // Step 3: Standalone off-TTY `funes index --repair-repos --repo acme/svc-a --yes` (no PATH, no --harness):
    // repairs both `s-dead-cwd` and `s-dead-tool` to `acme/svc-a` AND embeds ONLY `acme/svc-a`!
    let repair_out = funes_cmd(&home, &["index", "--repair-repos", "--repo", "acme/svc-a", "--yes"]);
    support::assert_success(&repair_out);
    let stdout = String::from_utf8_lossy(&repair_out.stdout);
    assert!(
        stdout.contains("repaired repo attribution: 2 chunk(s) across 2 session(s)"),
        "{stdout}"
    );

    let after = rows_by_turn(&home).await;
    assert_eq!(
        after[&("s-dead-cwd".into(), "t1".into())],
        ("acme/svc-a".into(), true),
        "repaired and embedded via `--repo acme/svc-a`"
    );
    assert_eq!(
        after[&("s-dead-tool".into(), "t1".into())],
        ("acme/svc-a".into(), true),
        "tool_use repaired and embedded via `--repo acme/svc-a`"
    );
    assert_eq!(
        after[&("s-beta".into(), "t1".into())],
        ("acme/svc-b".into(), false),
        "`acme/svc-b` chunk must stay unembedded and keep its own repo"
    );
    assert_eq!(
        after[&("s-mixed-grp".into(), "t0".into())],
        ("acme/svc-b".into(), false)
    );
    assert_eq!(
        after[&("s-mixed-grp".into(), "t1".into())],
        (String::new(), false),
        "mixed turn-group touching both svc-b and svc-a must stay fail-closed (`\"\"`) on repair"
    );
}

#[test]
fn wait_lock_waits_for_store_lock_release_and_default_bails_with_ex_tempfail() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let turns = tmp.path().join("turns");
    fs::create_dir_all(&turns).unwrap();
    support::write_session(&turns, "lock-test", &["lock wait verification"]);

    // Without `--wait-lock`, off-TTY `funes index` exits immediately with `EX_TEMPFAIL` (75).
    let held = MemoryLock::acquire_in(&home.join("memory")).unwrap();
    let busy = funes_cmd(&home, &["index", turns.to_str().unwrap(), "--no-embed", "--yes"]);
    assert_eq!(busy.status.code(), Some(75), "expected EX_TEMPFAIL (75)");

    // With `--wait-lock 5`, release the lock after 350ms and verify clean completion.
    let release_thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(350));
        drop(held);
    });
    let waited = funes_cmd(
        &home,
        &[
            "index",
            turns.to_str().unwrap(),
            "--no-embed",
            "--wait-lock",
            "5",
            "--yes",
        ],
    );
    release_thread.join().unwrap();
    support::assert_success(&waited);
}

#[test]
fn no_embed_and_repair_succeed_with_empty_hf_home_and_offline() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let empty_hf = tmp.path().join("empty-hf-cache");
    fs::create_dir_all(&empty_hf).unwrap();

    let repo_a = tmp.path().join("repo-a");
    init_git_repo(&repo_a, "https://github.com/acme/offline-svc.git", None);
    let gone_wt = tmp.path().join("gone-offline-wt");

    let turns = tmp.path().join("turns");
    fs::create_dir_all(&turns).unwrap();
    fs::write(
        turns.join("offline.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"s-off\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-28T14:00:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"no-embed must never initialize model weights\"}}]}}\n",
            serde_json::to_string(gone_wt.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();

    let run_strictly_offline = |args: &[&str]| -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_funes"));
        cmd.args(args)
            .env("FUNES_HOME", &home)
            .env("HF_HOME", &empty_hf)
            .env("HF_HUB_CACHE", empty_hf.join("hub"))
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
            .env("FUNES_NO_TELEMETRY", "1")
            .env_remove("FUNES_MEMORY")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .env_remove("GIT_COMMON_DIR");
        cmd.output().unwrap()
    };

    support::assert_success(&run_strictly_offline(&[
        "index",
        turns.to_str().unwrap(),
        "--no-embed",
        "--yes",
    ]));
    support::assert_success(&run_strictly_offline(&[
        "config",
        "record-worktree",
        gone_wt.to_str().unwrap(),
        "--from-checkout",
        repo_a.to_str().unwrap(),
    ]));
    let rep = run_strictly_offline(&["index", "--repair-repos", "--no-embed", "--yes"]);
    support::assert_success(&rep);
    assert!(
        String::from_utf8_lossy(&rep.stdout).contains("repaired repo attribution: 1 chunk(s) across 1 session(s)"),
        "{}",
        String::from_utf8_lossy(&rep.stdout)
    );
}

#[tokio::test]
async fn repair_repos_handles_fork_origin_plus_upstream_split_turn_and_deleted_batch_parent() {
    use arrow_array::RecordBatchIterator;
    use funes::chunk;

    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");

    let fork_dir = tmp.path().join("fork-checkout");
    init_git_repo(
        &fork_dir,
        "git@github.com:corp/private-fork.git",
        Some("https://github.com/oss/public-upstream.git"),
    );

    // Worktree inside a batch directory where BOTH `<wt>` AND `<batch>` parent dir are removed!
    let batch_parent = tmp.path().join("batch-9");
    let batch_wt = batch_parent.join("wt-a");
    add_git_worktree(&fork_dir, &batch_wt, "feat/batch-wt");
    let batch_wt_canon = funes::traces::repo::canonicalize_local(&batch_wt).unwrap();
    support::assert_success(&funes_cmd(
        &home,
        &["config", "record-worktree", batch_wt_canon.to_str().unwrap()],
    ));
    fs::remove_dir_all(&batch_parent).unwrap();
    assert!(!batch_parent.exists());

    // Seed a dataset directly containing:
    // 1. `s-fork-split`: same `turn_uuid` ("t-split") split into 2 chunks where chunk 0 has
    //    `repo = "corp/private-fork oss/public-upstream"` + `cwd = fork_dir` and chunk 1 has `repo = ""`,
    //    PLUS follow-up turns `t-tool` (`git -C <deleted batch_wt>`) and `t-followup` (pathless).
    // 2. `s-ambig-fork`: chunk 0 has `repo = "corp/private-fork oss/public-upstream"` with `cwd = None`
    //    (cannot disambiguate which remote was `origin`!) and chunk 1 on the same turn has `repo = ""`
    //    — must NOT crash `fill_repos` and must leave chunk 1 fail-closed (`""`)!
    let mk_chunk = |id: &str,
                    sid: &str,
                    tid: &str,
                    seq: i64,
                    bidx: i64,
                    sidx: i64,
                    role: &str,
                    btype: &str,
                    text: &str,
                    repo: &str,
                    cwd: Option<&str>| chunk::Chunk {
        id: id.into(),
        text: text.into(),
        session_id: sid.into(),
        workdir: String::new(),
        turn_uuid: tid.into(),
        parent_uuid: None,
        seq,
        ts: "2026-12-28T15:00:00Z".into(),
        role: role.into(),
        block_type: btype.into(),
        tool_name: (btype == "tool_use").then(|| "run_command".into()),
        source_path: String::new(),
        block_idx: bidx,
        split_idx: sidx,
        harness: "agy".into(),
        repo: repo.into(),
        tool_use_id: None,
        model: None,
        is_error: None,
        cwd: cwd.map(str::to_string),
        pushed_by: None,
    };

    let git_deleted_wt = format!(
        "[tool_use run_command] {}",
        serde_json::json!({"CommandLine": format!("git -C '{}' status", batch_wt_canon.display())})
    );
    let fork_str = fork_dir.to_str().unwrap();
    let seeded = [
        mk_chunk(
            "fork-split-0",
            "s-fork-split",
            "t-split",
            0,
            0,
            0,
            "user",
            "text",
            "opening fork turn part 0",
            "corp/private-fork oss/public-upstream",
            Some(fork_str),
        ),
        mk_chunk(
            "fork-split-1",
            "s-fork-split",
            "t-split",
            0,
            0,
            1,
            "user",
            "text",
            "opening fork turn part 1",
            "",
            Some(fork_str),
        ),
        mk_chunk(
            "fork-tool-0",
            "s-fork-split",
            "t-tool",
            1,
            0,
            0,
            "assistant",
            "tool_use",
            &git_deleted_wt,
            "",
            None,
        ),
        mk_chunk(
            "fork-follow-0",
            "s-fork-split",
            "t-followup",
            2,
            0,
            0,
            "user",
            "text",
            "follow-up question with no paths",
            "",
            None,
        ),
        mk_chunk(
            "ambig-0",
            "s-ambig-fork",
            "t-ambig",
            0,
            0,
            0,
            "user",
            "text",
            "ambiguous fork stub without cwd part 0",
            "corp/private-fork oss/public-upstream",
            None,
        ),
        mk_chunk(
            "ambig-1",
            "s-ambig-fork",
            "t-ambig",
            0,
            0,
            1,
            "user",
            "text",
            "ambiguous fork stub without cwd part 1",
            "",
            None,
        ),
    ];

    fs::create_dir_all(home.join("memory")).unwrap();
    let uri = dataset::table_uri(home.join("memory"));
    // Create the local memory schema cleanly via `funes index` on a 1-line bootstrap file, then append `seeded`.
    let boot = tmp.path().join("boot");
    fs::create_dir_all(&boot).unwrap();
    support::write_session(&boot, "boot-sess", &["bootstrap schema"]);
    support::assert_success(&funes_cmd(
        &home,
        &["index", boot.to_str().unwrap(), "--no-embed", "--yes"],
    ));

    {
        let mut ds = dataset::open(&uri, HashMap::new()).await.unwrap();
        let target_schema = std::sync::Arc::new(arrow_schema::Schema::from(ds.schema()));
        let s = |f: &dyn Fn(&chunk::Chunk) -> Option<&str>| -> arrow_array::ArrayRef {
            std::sync::Arc::new(arrow_array::StringArray::from(seeded.iter().map(f).collect::<Vec<_>>()))
        };
        let n = |f: &dyn Fn(&chunk::Chunk) -> i64| -> arrow_array::ArrayRef {
            std::sync::Arc::new(arrow_array::Int64Array::from(
                seeded.iter().map(|c| Some(f(c))).collect::<Vec<_>>(),
            ))
        };
        let null_vecs: arrow_array::ArrayRef =
            std::sync::Arc::new(arrow_array::FixedSizeListArray::from_iter_primitive::<
                arrow_array::types::Float32Type,
                _,
                _,
            >(
                seeded.iter().map(|_| None::<Vec<Option<f32>>>), dataset::DIM
            ));
        let null_bools: arrow_array::ArrayRef =
            std::sync::Arc::new(arrow_array::BooleanArray::from(vec![None; seeded.len()]));
        let batch = arrow_array::RecordBatch::try_new(
            target_schema.clone(),
            vec![
                s(&|c| Some(c.id.as_str())),
                s(&|c| Some(c.text.as_str())),
                s(&|c| Some(c.session_id.as_str())),
                s(&|c| Some(c.workdir.as_str())),
                s(&|c| Some(c.turn_uuid.as_str())),
                s(&|c| c.parent_uuid.as_deref()),
                n(&|c| c.seq),
                s(&|c| Some(c.ts.as_str())),
                s(&|c| Some(c.role.as_str())),
                s(&|c| Some(c.block_type.as_str())),
                s(&|c| c.tool_name.as_deref()),
                s(&|c| Some(c.source_path.as_str())),
                n(&|c| c.block_idx),
                n(&|c| c.split_idx),
                null_vecs,
                s(&|c| Some(c.harness.as_str())),
                s(&|c| Some(c.repo.as_str())),
                s(&|c| c.tool_use_id.as_deref()),
                s(&|c| c.model.as_deref()),
                null_bools,
                s(&|c| c.cwd.as_deref()),
                s(&|c| c.pushed_by.as_deref()),
            ],
        )
        .unwrap();
        ds.append(RecordBatchIterator::new([Ok(batch)], target_schema), None)
            .await
            .unwrap();
    }

    let rep = funes_cmd(&home, &["index", "--repair-repos", "--no-embed", "--yes"]);
    support::assert_success(&rep);
    let rep_stdout = String::from_utf8_lossy(&rep.stdout);
    assert!(
        rep_stdout.contains("repaired repo attribution: 3 chunk(s) across 1 session(s)"),
        "{rep_stdout}"
    );

    let ds = dataset::open(&uri, HashMap::new()).await.unwrap();
    let batches = dataset::scan_rows(&ds, &["id", "repo"], None, None).await.unwrap();
    let mut by_id = HashMap::new();
    for b in &batches {
        let ids = dataset::strs(b, "id");
        let repos = dataset::strs(b, "repo");
        for i in 0..b.num_rows() {
            by_id.insert(ids.get(i).to_string(), repos.get(i).to_string());
        }
    }
    // Split chunk 1, deleted-batch-parent tool_use turn, and pathless follow-up all repair to
    // authoritative `origin` (`corp/private-fork`) — NEVER `oss/public-upstream`!
    assert_eq!(by_id["fork-split-0"], "corp/private-fork oss/public-upstream");
    assert_eq!(by_id["fork-split-1"], "corp/private-fork");
    assert_eq!(by_id["fork-tool-0"], "corp/private-fork");
    assert_eq!(by_id["fork-follow-0"], "corp/private-fork");
    // Ambiguous multi-remote stub without `cwd` stays fail-closed (`""`) without crashing!
    assert_eq!(by_id["ambig-0"], "corp/private-fork oss/public-upstream");
    assert_eq!(by_id["ambig-1"], "");
}
