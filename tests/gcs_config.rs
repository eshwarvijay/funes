//! End-to-end tests for local `$FUNES_HOME/config.toml` management (`funes config`) and GCS
//! (`gs://`) remote probing, error classification, and alias resolution.
//!
//! Includes a gated live/emulator round-trip test (`gcs_push_recall_and_compact_round_trip`) that
//! runs whenever `FUNES_TEST_GCS_URI` is set (e.g. `gs://test-bucket/funes` against
//! `STORAGE_EMULATOR_HOST=127.0.0.1:4443` or a real private GCS bucket).

mod support;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Output};

fn funes_cmd(funes_home: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_funes"));
    cmd.args(args)
        .env("FUNES_HOME", funes_home)
        .env("HF_HOME", support::hf_home())
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .env("FUNES_NO_TELEMETRY", "1")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

/// Start a tiny local HTTP stub answering every GCS request with `status_line` and `body`.
fn gcs_stub(status_line: &'static str, body: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let resp = format!(
                "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    format!("http://{addr}")
}

#[test]
fn config_cli_init_set_show_rm_and_malformed_refusal() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("funes");

    // Default show before any config file exists.
    let out = funes_cmd(&home, &["config", "show"], &[]);
    support::assert_success(&out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("default — not created"), "{stdout}");
    assert!(stdout.contains("bound: local"), "{stdout}");

    // Init creates starter config; second init without --force refuses.
    let out = funes_cmd(&home, &["config", "init"], &[]);
    support::assert_success(&out);
    assert!(home.join("config.toml").is_file());
    let out = funes_cmd(&home, &["config", "init"], &[]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("already exists"));

    // Set GCS and HF aliases, verify show displays both, then remove one.
    let out = funes_cmd(&home, &["config", "set-remote", "team", "gs://acme-bucket/funes/"], &[]);
    support::assert_success(&out);
    assert!(String::from_utf8_lossy(&out.stdout).contains("added remote team = gs://acme-bucket/funes"));

    let out = funes_cmd(&home, &["config", "set-remote", "personal", "alice/funes-memory"], &[]);
    support::assert_success(&out);

    let out = funes_cmd(&home, &["config", "show"], &[]);
    support::assert_success(&out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("team = gs://acme-bucket/funes"), "{stdout}");
    assert!(stdout.contains("personal = alice/funes-memory"), "{stdout}");

    // Reject reserved name `local` and invalid target.
    let out = funes_cmd(&home, &["config", "set-remote", "local", "gs://acme/mem"], &[]);
    assert!(!out.status.success());
    let out = funes_cmd(&home, &["config", "set-remote", "bad", "/tmp/local"], &[]);
    assert!(!out.status.success());

    let out = funes_cmd(&home, &["config", "rm-remote", "personal"], &[]);
    support::assert_success(&out);
    let out = funes_cmd(&home, &["config", "rm-remote", "personal"], &[]);
    assert!(!out.status.success());

    // Malformed config.toml fails loudly on read commands instead of silently falling back.
    fs::write(home.join("config.toml"), "[gcs]\nunknown_key = true\n").unwrap();
    let out = funes_cmd(&home, &["recall", "anything"], &[]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("unknown field") || err.contains("parsing"), "{err}");
}

#[test]
fn bind_gcs_refuses_missing_and_unauthorized_buckets_without_creating_them() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("funes");

    let missing_ep = gcs_stub(
        "404 Not Found",
        r#"{"error":{"code":404,"message":"The specified bucket does not exist."}}"#,
    );
    let out = funes_cmd(
        &home,
        &["bind", "gs://nonexistent-team-bucket/mem"],
        &[("FUNES_GCS_ENDPOINT", &missing_ep), ("FUNES_GCS_SKIP_SIGNATURE", "1")],
    );
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("gcloud storage buckets create gs://nonexistent-team-bucket"),
        "{err}"
    );
    assert!(!home.join("bound").exists());

    // Alias resolves through config.toml before probing and surfaces 403 clearly.
    let forbidden_ep = gcs_stub("403 Forbidden", r#"{"error":{"code":403,"message":"Access denied."}}"#);
    let out = funes_cmd(
        &home,
        &["config", "set-remote", "team", "gs://locked-bucket/funes"],
        &[],
    );
    support::assert_success(&out);

    let out = funes_cmd(
        &home,
        &["bind", "team"],
        &[("FUNES_GCS_ENDPOINT", &forbidden_ep), ("FUNES_GCS_SKIP_SIGNATURE", "1")],
    );
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("not authorized to read gs://locked-bucket/funes") && err.contains("application-default login"),
        "{err}"
    );
    assert!(!home.join("bound").exists());
}

/// Gated E2E test against a live GCS bucket or local `fake-gcs-server` emulator.
///
/// To run against a local emulator:
///   docker run -d --rm -p 4443:4443 fsouza/fake-gcs-server -scheme http -external-url http://127.0.0.1:4443
///   curl -s -X POST -H 'Content-Type: application/json' -d '{"name":"funes-test"}' http://127.0.0.1:4443/storage/v1/b
///   STORAGE_EMULATOR_HOST=127.0.0.1:4443 FUNES_TEST_GCS_URI=gs://funes-test/run1 \
///     cargo test --test gcs_config gcs_push_recall_and_compact_round_trip -- --nocapture
#[tokio::test]
async fn gcs_push_recall_and_compact_round_trip() {
    let uri = std::env::var("FUNES_TEST_GCS_URI")
        .unwrap_or_default()
        .trim()
        .to_string();
    if uri.is_empty() {
        eprintln!("skip: FUNES_TEST_GCS_URI not set");
        return;
    }
    if !Command::new("trufflehog")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        eprintln!("skip: trufflehog not installed (push's secret gate is fail-closed)");
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("funes");
    let src = tmp.path().join("turns");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        src.join("s1.funes.jsonl"),
        r#"{"format":1,"session_id":"gcs-s1","cwd":"/work/app","turn_uuid":"t1","seq":0,"ts":"2026-12-27T10:00:00Z","role":"user","harness":"claude","blocks":[{"block_type":"text","text":"we moved the memory backend to self-hosted Google Cloud Storage"}]}
{"format":1,"session_id":"gcs-s1","cwd":"/work/app","turn_uuid":"t2","parent_uuid":"t1","seq":1,"ts":"2026-12-27T10:00:05Z","role":"assistant","harness":"claude","blocks":[{"block_type":"text","text":"GCS conditional puts give us safe concurrent team pushes without an extra server."}]}
"#,
    )
    .unwrap();

    // 1. Local index + first publish to GCS.
    support::assert_success(&funes_cmd(&home, &["index", src.to_str().unwrap(), "--yes"], &[]));
    let out = funes_cmd(&home, &["push", &uri, "--yes"], &[]);
    support::assert_success(&out);
    let push1 = String::from_utf8_lossy(&out.stdout);
    assert!(push1.contains("pushed 2 chunks"), "{push1}");

    // 2. Remote recall from a clean FUNES_HOME populates the GCS disk cache.
    let reader_home = tmp.path().join("reader");
    let out = funes_cmd(
        &reader_home,
        &[
            "recall",
            "self-hosted Google Cloud Storage",
            "--memory",
            &uri,
            "-k",
            "2",
        ],
        &[],
    );
    support::assert_success(&out);
    let recalled = String::from_utf8_lossy(&out.stdout);
    assert!(recalled.contains("conditional puts"), "{recalled}");
    assert!(recalled.contains(&format!("--memory {uri}")), "{recalled}");
    assert!(
        reader_home.join("cache/gcs").is_dir(),
        "remote recall should populate the local GCS file cache"
    );

    // 3. Incremental append + remote compact.
    fs::write(
        src.join("s2.funes.jsonl"),
        r#"{"format":1,"session_id":"gcs-s2","cwd":"/work/app","turn_uuid":"t1","seq":0,"ts":"2026-12-27T10:05:00Z","role":"assistant","harness":"pi","blocks":[{"block_type":"text","text":"second teammate session synced into the same GCS bucket"}]}
"#,
    )
    .unwrap();
    support::assert_success(&funes_cmd(&home, &["index", src.to_str().unwrap(), "--yes"], &[]));
    let out = funes_cmd(&home, &["push", &uri, "--yes", "--compact"], &[]);
    support::assert_success(&out);
    let push2 = String::from_utf8_lossy(&out.stdout);
    assert!(push2.contains("pushed 1 chunks"), "{push2}");

    // 4. Reader immediately sees the new session even with a warm local cache.
    let out = funes_cmd(
        &reader_home,
        &["recall", "second teammate session", "--memory", &uri, "-k", "2"],
        &[],
    );
    support::assert_success(&out);
    let recalled2 = String::from_utf8_lossy(&out.stdout);
    assert!(recalled2.contains("same GCS bucket"), "{recalled2}");
}
