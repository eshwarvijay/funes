//! Cross-platform backward-compatibility, wildcard-escaping, and MCP stdio tests for `pushed_by`
//! (`--author` and `--show-author`).
//!
//! Runs in its own test binary because it exercises `$FUNES_HOME` and spawns `funes` / `funes mcp`.

mod support;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use arrow_array::{RecordBatchIterator, StringArray};
use funes::commands::export::{self, ExportFilter};
use funes::commands::index;
use funes::commands::recall::{self, RecallFilter, SessionFilter};
use funes::home;
use funes::memory::{dataset, Memory};
use serde_json::{json, Value};

#[tokio::test]
async fn pre_1_19_dataset_without_pushed_by_reads_cleanly_and_fails_closed_on_author_filter() {
    let db_dir = tempfile::tempdir().unwrap();
    let source = tempfile::tempdir().unwrap();
    std::env::set_var("FUNES_HOME", db_dir.path());

    let (session, _) = support::write_transcript(source.path());
    index::run_index(source.path(), false, None).await.unwrap();

    // Drop `pushed_by` in place to reproduce a pre-1.19.0 21-column dataset.
    let uri = dataset::table_uri(home::memory_dir());
    let mut ds = dataset::open(&uri, HashMap::new()).await.unwrap();
    assert_eq!(arrow_schema::Schema::from(ds.schema()).fields().len(), 22);
    ds.drop_columns(&["pushed_by"]).await.unwrap();
    assert_eq!(arrow_schema::Schema::from(ds.schema()).fields().len(), 21);
    assert!(!dataset::has_column(&ds, "pushed_by"));

    // 1. Default `sessions`, `sessions --show-author`, `recall`, and `export` all succeed cleanly.
    let listed = recall::sessions(Memory::local(), SessionFilter::default())
        .await
        .unwrap();
    assert!(listed.contains(&session) && !listed.contains("author="), "{listed}");

    let shown = recall::sessions(
        Memory::local(),
        SessionFilter {
            show_author: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(shown.contains(&format!("{session} author=-\n")), "{shown}");

    let recalled = recall::recall(
        Memory::local(),
        "parse transcripts into turns".into(),
        5,
        30,
        RecallFilter::default(),
        false,
    )
    .await
    .unwrap();
    assert!(recalled.contains(&session), "{recalled}");

    let exp_dir = tempfile::tempdir().unwrap();
    let exp_report = export::run(exp_dir.path(), Memory::local(), ExportFilter::default())
        .await
        .unwrap();
    assert!(exp_report.contains("exported 1 session(s)"), "{exp_report}");
    let exp_json: Value =
        serde_json::from_str(&std::fs::read_to_string(exp_dir.path().join(format!("{session}.json"))).unwrap())
            .unwrap();
    assert!(exp_json["extra"].get("pushed_by").is_none(), "{exp_json}");

    // 2. Requesting `--author` on a 21-column dataset fails closed with the exact migration message
    //    across `recall`, `sessions`, and `export`.
    let expected = "this memory predates the pushed_by facet — push with funes 1.19.0+ or drop --author";

    let r_err = recall::recall(
        Memory::local(),
        "parse transcripts".into(),
        5,
        30,
        RecallFilter {
            author: Some("alice".into()),
            ..Default::default()
        },
        false,
    )
    .await
    .unwrap_err()
    .to_string();
    assert_eq!(r_err, expected);

    let s_err = recall::sessions(
        Memory::local(),
        SessionFilter {
            author: Some("alice".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap_err()
    .to_string();
    assert_eq!(s_err, expected);

    let bad_exp = tempfile::tempdir().unwrap();
    let e_err = export::run(
        bad_exp.path(),
        Memory::local(),
        ExportFilter {
            author: Some("alice".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap_err()
    .to_string();
    assert_eq!(e_err, expected);

    // 3. Control and BiDi characters in `--author` are rejected fail-closed.
    for bad_author in ["", "   ", "alice\x1b[2K", "alice\u{202e}bob"] {
        assert!(
            recall::sessions(
                Memory::local(),
                SessionFilter {
                    author: Some(bad_author.into()),
                    ..Default::default()
                },
            )
            .await
            .is_err(),
            "must reject {bad_author:?}"
        );
    }

    // 4. Now seed a 22-column memory with `%` and `_` in `pushed_by` to verify literal escaping
    //    across CLI (`sessions`, `recall`, `export --memory`) and `funes mcp` over stdio!
    let stamped_dir = tempfile::tempdir().unwrap();
    let stamped_mem_path = stamped_dir.path().join("remote-copy");
    std::fs::create_dir_all(&stamped_mem_path).unwrap();

    let turns = [
        funes::traces::Turn {
            format: funes::traces::FORMAT_VERSION,
            session_id: "pct-under-hit".into(),
            cwd: Some("/work/app".into()),
            workdir: "-work-app".into(),
            turn_uuid: "u0".into(),
            parent_uuid: None,
            seq: 0,
            ts: "2026-12-28T12:00:00Z".into(),
            role: "user".into(),
            model: None,
            blocks: vec![funes::traces::Block {
                block_type: "text".into(),
                text: "narwhal handover verification payload alpha".into(),
                tool_name: None,
                tool_use_id: None,
                is_error: None,
            }],
            source_path: "/a.jsonl".into(),
            harness: "claude".into(),
        },
        funes::traces::Turn {
            format: funes::traces::FORMAT_VERSION,
            session_id: "wildcard-decoy".into(),
            cwd: Some("/work/app".into()),
            workdir: "-work-app".into(),
            turn_uuid: "u1".into(),
            parent_uuid: None,
            seq: 0,
            ts: "2026-12-28T12:05:00Z".into(),
            role: "user".into(),
            model: None,
            blocks: vec![funes::traces::Block {
                block_type: "text".into(),
                text: "narwhal handover verification payload decoy".into(),
                tool_name: None,
                tool_use_id: None,
                is_error: None,
            }],
            source_path: "/b.jsonl".into(),
            harness: "pi".into(),
        },
    ];
    let chunks_0 = funes::chunk::chunks_from_turns(&turns[0..1], true);
    let chunks_1 = funes::chunk::chunks_from_turns(&turns[1..2], true);

    // Index via `run_index` into a temp home to get real embeddings + FTS index, then stamp `pushed_by`.
    let build_home = tempfile::tempdir().unwrap();
    let jsonl_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        jsonl_dir.path().join("two.funes.jsonl"),
        format!(
            "{}\n{}\n",
            serde_json::to_string(&turns[0]).unwrap(),
            serde_json::to_string(&turns[1]).unwrap()
        ),
    )
    .unwrap();
    std::env::set_var("FUNES_HOME", build_home.path());
    index::run_index(jsonl_dir.path(), false, None).await.unwrap();

    let built_ds = dataset::open(&dataset::table_uri(home::memory_dir()), HashMap::new())
        .await
        .unwrap();
    let batches = dataset::scan_rows(&built_ds, &[], None, None).await.unwrap();
    assert_eq!(chunks_0.len(), 1);
    assert_eq!(chunks_1.len(), 1);
    let schema = arrow_schema::Schema::from(built_ds.schema());
    let pb_idx = schema.index_of("pushed_by").unwrap();
    let mut rewritten = Vec::new();
    for b in batches {
        let sids = dataset::strs(&b, "session_id");
        let authors: StringArray = (0..b.num_rows())
            .map(|i| match sids.get(i) {
                "pct-under-hit" => Some("Dev_1%2@Example.com"),
                _ => Some("DevX1992@example.com"),
            })
            .collect();
        let mut cols = b.columns().to_vec();
        cols[pb_idx] = std::sync::Arc::new(authors);
        rewritten.push(arrow_array::RecordBatch::try_new(b.schema(), cols).unwrap());
    }
    let stamped_uri = dataset::table_uri(&stamped_mem_path);
    let schema_arc = rewritten[0].schema();
    let mut stamped_ds = lance::dataset::Dataset::write(
        RecordBatchIterator::new(rewritten.into_iter().map(Ok), schema_arc),
        &stamped_uri,
        None,
    )
    .await
    .unwrap();
    dataset::build_indexes(&mut stamped_ds, |_| {}).await.unwrap();

    let mem_str = stamped_mem_path.to_str().unwrap();

    // Verify `recall`, `sessions`, and `export --memory` match `dev_1%2` case-insensitively and NEVER match `DevX1992`!
    let rec = recall::recall(
        Memory::parse(mem_str),
        "narwhal handover verification".into(),
        5,
        30,
        RecallFilter {
            author: Some("DEV_1%2".into()),
            ..Default::default()
        },
        false,
    )
    .await
    .unwrap();
    assert!(
        rec.contains("pct-under-hit") && !rec.contains("wildcard-decoy"),
        "{rec}"
    );

    let exp_stamped = tempfile::tempdir().unwrap();
    export::run(
        exp_stamped.path(),
        Memory::parse(mem_str),
        ExportFilter {
            author: Some("DEV_1%2".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(exp_stamped.path().join("pct-under-hit.json").is_file());
    assert!(!exp_stamped.path().join("wildcard-decoy.json").exists());

    // 5. Exercise `funes mcp` over real JSON-RPC stdio (`recall` with `author`, `sessions` with `author` + `show_author`).
    let mcp_home = tempfile::tempdir().unwrap();
    let mcp_funes = tempfile::tempdir().unwrap();
    let (mcp_sessions, mcp_recall) = mcp_query_author(mcp_home.path(), mcp_funes.path(), mem_str);
    assert!(
        mcp_sessions.contains("pct-under-hit author=Dev_1%2@Example.com") && !mcp_sessions.contains("wildcard-decoy"),
        "{mcp_sessions}"
    );
    assert!(
        mcp_recall.contains("pct-under-hit") && !mcp_recall.contains("wildcard-decoy"),
        "{mcp_recall}"
    );
}

fn mcp_query_author(home_dir: &Path, funes_home: &Path, memory: &str) -> (String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_funes"))
        .args(["mcp", memory])
        .env("HOME", home_dir)
        .env("USERPROFILE", home_dir)
        .env("FUNES_HOME", funes_home)
        .env("HF_HOME", support::hf_home())
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut send = |message: Value| {
        writeln!(stdin, "{message}").unwrap();
        stdin.flush().unwrap();
    };
    let mut reply = |id: u64| -> Value {
        for line in lines.by_ref() {
            let message: Value = serde_json::from_str(&line.unwrap()).unwrap();
            if message["id"] == json!(id) {
                return message["result"].clone();
            }
        }
        panic!("no reply to MCP request {id}");
    };

    send(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"}}}));
    let _ = reply(1);
    send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));

    send(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "sessions",
            "arguments": {"author": "DEV_1%2", "show_author": true}
        }
    }));
    let sessions_text = reply(2)["content"][0]["text"].as_str().unwrap().to_string();

    send(json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "recall",
            "arguments": {"query": "narwhal handover verification", "author": "DEV_1%2"}
        }
    }));
    let recall_text = reply(3)["content"][0]["text"].as_str().unwrap().to_string();

    drop(stdin);
    let _ = child.kill();
    let _ = child.wait();
    (sessions_text, recall_text)
}
