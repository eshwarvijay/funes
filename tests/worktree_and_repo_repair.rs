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
    let linked_canon = fs::canonicalize(&linked).unwrap();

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
