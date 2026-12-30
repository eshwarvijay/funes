//! Integration tests for `funes push --if-ahead`, `--check`, `--probe-timeout-ms`, `.held`
//! quarantine + `funes scrub` recovery, `.verified` 30-minute TTL refresh & wipe detection,
//! `Disjoint::Unexplained` precedence, `T4` multi-remote fork isolation, `T5` single-repo
//! unfiltered bound guard, `F6` concurrent first-publish conflict recovery, and `funes status`
//! `[repo_remotes]` + `auto-sync` reporting.

#![cfg(unix)]

mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn funes_cmd_in(funes_home: &Path, cwd: Option<&Path>, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_funes"));
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.args(args)
        .env("FUNES_HOME", funes_home)
        .env("HF_HOME", support::hf_home())
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .env("FUNES_NO_TELEMETRY", "1")
        .env("FUNES_AUTHOR", "dev@example.test")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .env_remove("GOOGLE_APPLICATION_CREDENTIALS")
        .env_remove("GOOGLE_SERVICE_ACCOUNT")
        .env_remove("GOOGLE_SERVICE_ACCOUNT_PATH")
        .env_remove("GOOGLE_SERVICE_ACCOUNT_KEY")
        .env_remove("GOOGLE_STORAGE_TOKEN")
        .env_remove("GOOGLE_BEARER_TOKEN")
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn init_git_repo(dir: &Path, origin_url: &str, upstream_url: Option<&str>) {
    fs::create_dir_all(dir).unwrap();
    let run = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_COMMON_DIR")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&["init", "-q"]);
    run(&["config", "user.email", "dev@example.test"]);
    run(&["config", "user.name", "Test Dev"]);
    run(&["remote", "add", "origin", origin_url]);
    if let Some(up) = upstream_url {
        run(&["remote", "add", "upstream", up]);
    }
}

type ObjectSnapshot = BTreeMap<String, (u64, Vec<u8>)>;
type ObjectMap = Arc<Mutex<ObjectSnapshot>>;

struct FakeGcs {
    addr: String,
    objects: ObjectMap,
    total_requests: Arc<AtomicUsize>,
    data_gets: Arc<AtomicUsize>,
    unauthorized_reads: Arc<AtomicBool>,
    seed_on_first_manifest_put: Arc<Mutex<Option<ObjectSnapshot>>>,
}

impl FakeGcs {
    fn start(bucket: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let objects: ObjectMap = Arc::new(Mutex::new(BTreeMap::new()));
        let total_requests = Arc::new(AtomicUsize::new(0));
        let data_gets = Arc::new(AtomicUsize::new(0));
        let unauthorized_reads = Arc::new(AtomicBool::new(false));
        let seed_on_first_manifest_put: Arc<Mutex<Option<ObjectSnapshot>>> = Arc::new(Mutex::new(None));
        let gen_counter = Arc::new(AtomicU64::new(1));

        let bucket_name = bucket.to_string();
        let objects_srv = objects.clone();
        let reqs_srv = total_requests.clone();
        let dgets_srv = data_gets.clone();
        let unauth_srv = unauthorized_reads.clone();
        let seed_srv = seed_on_first_manifest_put.clone();

        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let bucket_name = bucket_name.clone();
                let objects = objects_srv.clone();
                let reqs = reqs_srv.clone();
                let dgets = dgets_srv.clone();
                let unauth = unauth_srv.clone();
                let seed = seed_srv.clone();
                let gen_counter = gen_counter.clone();
                std::thread::spawn(move || {
                    handle_gcs_conn(
                        stream,
                        &bucket_name,
                        &objects,
                        &reqs,
                        &dgets,
                        &unauth,
                        &seed,
                        &gen_counter,
                    );
                });
            }
        });

        Self {
            addr,
            objects,
            total_requests,
            data_gets,
            unauthorized_reads,
            seed_on_first_manifest_put,
        }
    }

    fn reset_counters(&self) {
        self.total_requests.store(0, Ordering::SeqCst);
        self.data_gets.store(0, Ordering::SeqCst);
    }

    fn requests(&self) -> usize {
        self.total_requests.load(Ordering::SeqCst)
    }

    fn data_fragment_gets(&self) -> usize {
        self.data_gets.load(Ordering::SeqCst)
    }

    fn clear_all_objects(&self) {
        self.objects.lock().unwrap().clear();
    }

    fn snapshot_objects(&self) -> ObjectSnapshot {
        self.objects.lock().unwrap().clone()
    }

    fn restore_objects(&self, snap: ObjectSnapshot) {
        *self.objects.lock().unwrap() = snap;
    }

    fn arm_first_publish_race_seed(&self, snap: ObjectSnapshot) {
        *self.seed_on_first_manifest_put.lock().unwrap() = Some(snap);
    }

    fn set_unauthorized_reads(&self, v: bool) {
        self.unauthorized_reads.store(v, Ordering::SeqCst);
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn write_http(stream: &mut std::net::TcpStream, status: &str, headers: &[(&str, String)], body: &[u8]) {
    let mut head = format!("HTTP/1.1 {status}\r\n");
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()));
    let _ = stream.write_all(head.as_bytes());
    if !body.is_empty() {
        let _ = stream.write_all(body);
    }
    let _ = stream.flush();
}

#[allow(clippy::too_many_arguments)]
fn handle_gcs_conn(
    stream: std::net::TcpStream,
    expected_bucket: &str,
    objects: &Mutex<ObjectSnapshot>,
    total_requests: &AtomicUsize,
    data_gets: &AtomicUsize,
    unauthorized_reads: &AtomicBool,
    seed_on_first_manifest_put: &Mutex<Option<ObjectSnapshot>>,
    gen_counter: &AtomicU64,
) {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    total_requests.fetch_add(1, Ordering::SeqCst);
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0].to_string();
    let target = parts[1].to_string();

    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if headers
        .get("expect")
        .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
    {
        let _ = reader.get_mut().write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = reader.get_mut().flush();
    }

    let content_len: usize = headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    let mut stream = reader.into_inner();
    if unauthorized_reads.load(Ordering::SeqCst) {
        write_http(
            &mut stream,
            "403 Forbidden",
            &[("Content-Type", "application/json".into())],
            br#"{"error":{"code":403,"message":"Access denied."}}"#,
        );
        return;
    }

    let (raw_path, raw_query) = target.split_once('?').unwrap_or((&target, ""));
    let path_trimmed = raw_path.trim_start_matches('/');
    let (bucket, raw_key) = path_trimmed.split_once('/').unwrap_or((path_trimmed, ""));
    let bucket = percent_decode(bucket);
    if bucket != expected_bucket {
        write_http(
            &mut stream,
            "404 Not Found",
            &[("Content-Type", "application/json".into())],
            br#"{"error":{"code":404,"message":"The specified bucket does not exist."}}"#,
        );
        return;
    }

    let query: BTreeMap<String, String> = raw_query
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| match p.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(p), String::new()),
        })
        .collect();

    if method == "GET" && raw_key.is_empty() && query.contains_key("list-type") {
        let prefix = query.get("prefix").map(String::as_str).unwrap_or("");
        let delimiter = query.get("delimiter").map(String::as_str).filter(|s| !s.is_empty());
        let start_after = query.get("start-after").map(String::as_str);

        let guard = objects.lock().unwrap();
        let mut contents = String::new();
        let mut common_prefixes = BTreeSet::new();
        for (k, (gen, data)) in guard.iter() {
            if !k.starts_with(prefix) {
                continue;
            }
            if let Some(after) = start_after {
                if k.as_str() <= after {
                    continue;
                }
            }
            if let Some(delim) = delimiter {
                let rest = &k[prefix.len()..];
                if let Some(pos) = rest.find(delim) {
                    common_prefixes.insert(format!("{}{}", prefix, &rest[..pos + delim.len()]));
                    continue;
                }
            }
            contents.push_str(&format!(
                "<Contents><Key>{}</Key><LastModified>2026-12-27T00:00:00.000Z</LastModified><ETag>\"{}\"</ETag><Size>{}</Size></Contents>",
                xml_escape(k),
                gen,
                data.len()
            ));
        }
        let mut prefixes_xml = String::new();
        for cp in common_prefixes {
            prefixes_xml.push_str(&format!(
                "<CommonPrefixes><Prefix>{}</Prefix></CommonPrefixes>",
                xml_escape(&cp)
            ));
        }
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://doc.s3.amazonaws.com/2006-03-01"><Name>{}</Name><Prefix>{}</Prefix><IsTruncated>false</IsTruncated>{contents}{prefixes_xml}</ListBucketResult>"#,
            xml_escape(&bucket),
            xml_escape(prefix)
        );
        write_http(
            &mut stream,
            "200 OK",
            &[("Content-Type", "application/xml".into())],
            xml.as_bytes(),
        );
        return;
    }

    let key = percent_decode(raw_key);
    match method.as_str() {
        "GET" | "HEAD" => {
            if method == "GET" && key.contains("/chunks.lance/data/") {
                data_gets.fetch_add(1, Ordering::SeqCst);
            }
            let guard = objects.lock().unwrap();
            let Some((gen, data)) = guard.get(&key) else {
                write_http(
                    &mut stream,
                    "404 Not Found",
                    &[("Content-Type", "application/xml".into())],
                    b"<Error><Code>NoSuchKey</Code></Error>",
                );
                return;
            };
            let total = data.len();
            let base_headers = vec![
                ("ETag", format!("\"{gen}\"")),
                ("Last-Modified", "Sun, 27 Dec 2026 00:00:00 GMT".into()),
                ("x-goog-generation", gen.to_string()),
                ("Accept-Ranges", "bytes".into()),
            ];
            if method == "HEAD" {
                let mut head = "HTTP/1.1 200 OK\r\n".to_string();
                for (k, v) in base_headers {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
                head.push_str(&format!("Content-Length: {total}\r\nConnection: close\r\n\r\n"));
                let _ = stream.write_all(head.as_bytes());
                return;
            }
            if let Some(range_hdr) = headers.get("range").and_then(|r| r.strip_prefix("bytes=")) {
                let (s_str, e_str) = range_hdr.split_once('-').unwrap_or((range_hdr, ""));
                let (start, end_incl) = if s_str.is_empty() {
                    let suffix: usize = e_str.parse().unwrap_or(0);
                    (total.saturating_sub(suffix), total.saturating_sub(1))
                } else {
                    let start: usize = s_str.parse().unwrap_or(0);
                    let end = if e_str.is_empty() {
                        total.saturating_sub(1)
                    } else {
                        e_str
                            .parse::<usize>()
                            .unwrap_or(total.saturating_sub(1))
                            .min(total.saturating_sub(1))
                    };
                    (start, end)
                };
                if start >= total || start > end_incl {
                    write_http(&mut stream, "416 Range Not Satisfiable", &[], b"");
                    return;
                }
                let slice = &data[start..=end_incl];
                let mut hdrs = base_headers;
                hdrs.push(("Content-Range", format!("bytes {start}-{end_incl}/{total}")));
                write_http(&mut stream, "206 Partial Content", &hdrs, slice);
            } else {
                write_http(&mut stream, "200 OK", &base_headers, data);
            }
        }
        "PUT" => {
            let mut guard = objects.lock().unwrap();
            let if_gen = headers.get("x-goog-if-generation-match").map(String::as_str);
            if if_gen == Some("0") && key.ends_with(".manifest") {
                if let Some(seed_snap) = seed_on_first_manifest_put.lock().unwrap().take() {
                    for (k, v) in seed_snap {
                        guard.insert(k, v);
                    }
                    write_http(
                        &mut stream,
                        "412 Precondition Failed",
                        &[("Content-Type", "application/xml".into())],
                        b"<Error><Code>PreconditionFailed</Code></Error>",
                    );
                    return;
                }
            }
            if if_gen == Some("0") && guard.contains_key(&key) {
                write_http(
                    &mut stream,
                    "412 Precondition Failed",
                    &[("Content-Type", "application/xml".into())],
                    b"<Error><Code>PreconditionFailed</Code></Error>",
                );
                return;
            }
            if let Some(copy_src) = headers.get("x-goog-copy-source") {
                let decoded = percent_decode(copy_src.trim_start_matches('/'));
                let src_key = decoded.split_once('/').map(|(_, k)| k).unwrap_or("");
                if let Some((_, src_bytes)) = guard.get(src_key).cloned() {
                    body = src_bytes;
                } else {
                    write_http(&mut stream, "404 Not Found", &[], b"");
                    return;
                }
            }
            let gen = gen_counter.fetch_add(1, Ordering::SeqCst);
            guard.insert(key, (gen, body));
            write_http(
                &mut stream,
                "200 OK",
                &[("ETag", format!("\"{gen}\"")), ("x-goog-generation", gen.to_string())],
                b"",
            );
        }
        "DELETE" => {
            objects.lock().unwrap().remove(&key);
            write_http(&mut stream, "204 No Content", &[], b"");
        }
        _ => write_http(&mut stream, "405 Method Not Allowed", &[], b""),
    }
}

/// Write a counting test scanner script that flags any staged file containing `HOLD_THIS_SECRET_ROW`
/// with a `BASE64` finding (forcing `push` to hold back that row and `scrub` to drop it), while
/// incrementing `counter_path` on every scan run.
fn counting_scanner(dir: &Path) -> (PathBuf, PathBuf) {
    let bin = dir.join("counting-trufflehog");
    let count_file = dir.join("scanner-invocations.log");
    let script = format!(
        r#"#!/usr/bin/env python3
import json, os, pathlib, sys
if len(sys.argv) > 1 and sys.argv[1] == "--version":
    print("trufflehog 0.0.0-test")
    sys.exit(0)
with open({count:?}, "a", encoding="utf-8") as fh:
    fh.write("scan\n")
target = pathlib.Path(sys.argv[2])
found = False
for p in sorted(target.iterdir()):
    if not p.is_file():
        continue
    txt = p.read_text(encoding="utf-8", errors="replace")
    if "HOLD_THIS_SECRET_ROW" in txt:
        found = True
        rec = {{
            "DetectorName": "PrivateKey",
            "DecoderName": "BASE64",
            "Raw": "UNRECONSTRUCTABLE_KEY_MATERIAL",
            "SourceMetadata": {{"Data": {{"Filesystem": {{"file": str(p)}}}}}},
        }}
        print(json.dumps(rec))
sys.exit(183 if found else 0)
"#,
        count = count_file.to_str().unwrap()
    );
    fs::write(&bin, script).unwrap();
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
    (bin, count_file)
}

fn scan_count(count_file: &Path) -> usize {
    fs::read_to_string(count_file).map(|s| s.lines().count()).unwrap_or(0)
}

fn write_turns(dir: &Path, filename: &str, session_id: &str, cwd: &Path, texts: &[&str]) {
    fs::create_dir_all(dir).unwrap();
    let mut fh = fs::File::create(dir.join(filename)).unwrap();
    for (i, text) in texts.iter().enumerate() {
        let rec = serde_json::json!({
            "format": 1,
            "session_id": session_id,
            "cwd": cwd.to_str().unwrap(),
            "turn_uuid": format!("{session_id}-t{i}"),
            "seq": i,
            "ts": format!("2026-12-30T08:00:{i:02}Z"),
            "role": if i % 2 == 0 { "user" } else { "assistant" },
            "harness": "claude",
            "blocks": [{"block_type": "text", "text": text}],
        });
        writeln!(fh, "{rec}").unwrap();
    }
}

#[test]
fn if_ahead_zero_network_noop_ttl_refresh_wipe_recovery_and_check() {
    let fake = FakeGcs::start("team-bucket");
    let uri = "gs://team-bucket/acme-app";
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("funes-home");
    let repo_dir = tmp.path().join("acme-app");
    init_git_repo(&repo_dir, "https://github.com/acme/app.git", None);

    let (scanner, count_file) = counting_scanner(tmp.path());
    let emu_env = [
        ("STORAGE_EMULATOR_HOST", fake.addr.as_str()),
        ("FUNES_TRUFFLEHOG", scanner.to_str().unwrap()),
    ];

    // Before trusting `[repo_remotes]`, `--check` reports `unconfigured` or `untrusted`.
    let out = funes_cmd_in(&home, Some(&repo_dir), &["push", "--current-repo", "--check"], &emu_env);
    support::assert_success(&out);
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("connection: unconfigured"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );

    fs::write(repo_dir.join(".funes.toml"), format!("[memory]\nremote = \"{uri}\"\n")).unwrap();
    let out = funes_cmd_in(&home, Some(&repo_dir), &["push", "--current-repo", "--check"], &emu_env);
    support::assert_success(&out);
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("connection: untrusted"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );

    // Trust repo remote in local `$FUNES_HOME/config.toml`.
    support::assert_success(&funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["config", "set-repo", "acme/app", uri],
        &emu_env,
    ));

    // Index 2 clean turns for `acme/app`.
    let turns = tmp.path().join("turns");
    write_turns(
        &turns,
        "s1.funes.jsonl",
        "s1",
        &repo_dir,
        &[
            "investigating background memory sync latency",
            "local push receipts eliminate redundant cloud checks",
        ],
    );
    support::assert_success(&funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["index", turns.to_str().unwrap(), "--yes"],
        &emu_env,
    ));

    // `--check` reports 2 ahead chunks and `connection: ok` without writing to GCS.
    let out = funes_cmd_in(&home, Some(&repo_dir), &["push", "--current-repo", "--check"], &emu_env);
    support::assert_success(&out);
    let check_out = String::from_utf8_lossy(&out.stdout);
    assert!(check_out.contains("ahead_chunks: 2"), "{check_out}");
    assert!(check_out.contains("held_chunks: 0"), "{check_out}");
    assert!(check_out.contains("receipt_known: false"), "{check_out}");
    assert!(check_out.contains("connection: ok"), "{check_out}");

    // Unauthorized probe is reported cleanly by `--check`.
    fake.set_unauthorized_reads(true);
    let out = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--check", "--probe-timeout-ms", "2500"],
        &emu_env,
    );
    support::assert_success(&out);
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("connection: unauthorized"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    fake.set_unauthorized_reads(false);

    // 1. Initial publish off-TTY via `--if-ahead` WITHOUT `--yes` succeeds because `acme/app` is
    // explicitly trusted in `[repo_remotes]`.
    let out = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead", "--probe-timeout-ms", "2500"],
        &emu_env,
    );
    support::assert_success(&out);
    let push1 = String::from_utf8_lossy(&out.stdout);
    assert!(push1.contains("pushed 2 chunks"), "{push1}");
    assert_eq!(scan_count(&count_file), 1);

    // 2. Immediate repeat `--if-ahead` within 30m `.verified` TTL makes ZERO HTTP requests and
    // ZERO TruffleHog scans!
    fake.reset_counters();
    let t0 = Instant::now();
    let out = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead", "--probe-timeout-ms", "2500"],
        &emu_env,
    );
    let noop_elapsed = t0.elapsed();
    support::assert_success(&out);
    let noop_out = String::from_utf8_lossy(&out.stdout);
    assert!(noop_out.contains("already up to date (local receipt)"), "{noop_out}");
    assert_eq!(
        fake.requests(),
        0,
        "expected 0 GCS HTTP requests on covered --if-ahead noop, got {}",
        fake.requests()
    );
    assert_eq!(scan_count(&count_file), 1, "expected 0 extra TruffleHog scans");
    assert!(
        noop_elapsed.as_millis() < 500,
        "expected fast local receipt short-circuit, took {noop_elapsed:?}"
    );

    // 3. Expire `.verified` TTL (backdate `checked_epoch_secs` by 3600s): next `--if-ahead` checks
    // remote manifest version WITHOUT downloading any data fragments (`data_fragment_gets == 0`)
    // and refreshes `.verified`.
    let verified_dir = home.join("pushed/.verified");
    let mut backdated = 0usize;
    for entry in walkdir::WalkDir::new(&verified_dir)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
    {
        if entry.path().extension().and_then(|s| s.to_str()) == Some("lock") {
            continue;
        }
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&fs::read(entry.path()).unwrap()) else {
            continue;
        };
        let expired = serde_json::json!({
            "verified_at_epoch_secs": 1000,
            "remote_version": v["remote_version"],
            "row_count": v["row_count"],
        });
        fs::write(entry.path(), serde_json::to_vec(&expired).unwrap()).unwrap();
        backdated += 1;
    }
    assert!(backdated > 0, "expected a .verified stamp file");
    fake.reset_counters();
    let out = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    support::assert_success(&out);
    let ttl_out = String::from_utf8_lossy(&out.stdout);
    assert!(ttl_out.contains("already up to date (verified v"), "{ttl_out}");
    assert!(fake.requests() > 0, "TTL expiry must verify remote manifest");
    assert_eq!(
        fake.data_fragment_gets(),
        0,
        "TTL refresh must inspect manifest only, not scan data fragments"
    );

    // 4. Wipe remote bucket + expire `.verified`: `--if-ahead` detects `MemoryState::Empty`, clears
    // stale local receipt, and re-publishes cleanly!
    fake.clear_all_objects();
    for entry in walkdir::WalkDir::new(&verified_dir)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
    {
        if entry.path().extension().and_then(|s| s.to_str()) == Some("lock") {
            continue;
        }
        let _ = fs::remove_file(entry.path());
    }
    let out = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    support::assert_success(&out);
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("pushed 2 chunks"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn disjoint_unexplained_precedes_repo_and_fails_closed_under_if_ahead() {
    let fake = FakeGcs::start("team-bucket");
    let uri = "gs://team-bucket/disjoint-test";
    let tmp = tempfile::tempdir().unwrap();
    let (scanner, _) = counting_scanner(tmp.path());
    let emu_env = [
        ("STORAGE_EMULATOR_HOST", fake.addr.as_str()),
        ("FUNES_TRUFFLEHOG", scanner.to_str().unwrap()),
    ];

    // Seed remote from Host B with different rows for another session so remote_chunks > 0.
    let host_b = tmp.path().join("host-b");
    let repo_b = tmp.path().join("repo-b");
    init_git_repo(&repo_b, "https://github.com/acme/other.git", None);
    let turns_b = tmp.path().join("turns-b");
    write_turns(
        &turns_b,
        "b.funes.jsonl",
        "sb",
        &repo_b,
        &["unrelated remote chunk on host B"],
    );
    support::assert_success(&funes_cmd_in(
        &host_b,
        Some(&repo_b),
        &["index", turns_b.to_str().unwrap(), "--yes"],
        &emu_env,
    ));
    support::assert_success(&funes_cmd_in(
        &host_b,
        Some(&repo_b),
        &["push", uri, "--repo", "acme/other", "--yes"],
        &emu_env,
    ));
    let other_remote_snap = fake.snapshot_objects();

    // Now set up Host A, publish `acme/app` once so Host A's receipt records `held_before = true`,
    // then index a new turn AND swap the remote contents to `other_remote_snap` (simulating a
    // repointed/replaced remote that holds >0 chunks, none from Host A).
    fake.clear_all_objects();
    let host_a = tmp.path().join("host-a");
    let repo_a = tmp.path().join("repo-a");
    init_git_repo(&repo_a, "https://github.com/acme/app.git", None);
    support::assert_success(&funes_cmd_in(
        &host_a,
        Some(&repo_a),
        &["config", "set-repo", "acme/app", uri],
        &emu_env,
    ));
    let turns_a = tmp.path().join("turns-a");
    write_turns(&turns_a, "a1.funes.jsonl", "sa1", &repo_a, &["first host A chunk"]);
    support::assert_success(&funes_cmd_in(
        &host_a,
        Some(&repo_a),
        &["index", turns_a.to_str().unwrap(), "--yes"],
        &emu_env,
    ));
    support::assert_success(&funes_cmd_in(
        &host_a,
        Some(&repo_a),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    ));

    // Swap remote to `other_remote_snap` (which is at v3 while Host A's append below advances Host A's
    // `.verified` to v4!), simulating a rolled-back/repointed remote with lower manifest version AND
    // fewer rows (`row_count: 1 < 2`). First append `sa2` on Host A so `.verified` is `(v4, 2 rows)`.
    write_turns(&turns_a, "a2.funes.jsonl", "sa2", &repo_a, &["second host A chunk"]);
    support::assert_success(&funes_cmd_in(
        &host_a,
        Some(&repo_a),
        &["index", turns_a.to_str().unwrap(), "--yes"],
        &emu_env,
    ));
    support::assert_success(&funes_cmd_in(
        &host_a,
        Some(&repo_a),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    ));

    // Case 1 (`B2`): With NO new local chunks on Host A (`unaccounted == 0`), swap the remote to
    // `other_remote_snap` (1 row @ v3 vs Host A's 2 rows @ v4, AND test `row_count < prev.row_count`
    // even if `remote_version` matches v3!) and expire `.verified` TTL -> `--if-ahead` MUST detect
    // the row-count/version drop during TTL refresh and refuse `Disjoint::Unexplained`!
    fake.restore_objects(other_remote_snap);
    let verified_dir = host_a.join("pushed/.verified");
    for entry in walkdir::WalkDir::new(&verified_dir)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file() && e.path().extension().and_then(|s| s.to_str()) != Some("lock"))
    {
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&fs::read(entry.path()).unwrap()) else {
            continue;
        };
        // Set `remote_version: 1` so `ver >= prev.remote_version` (3 >= 1) while `row_count: 2` > 1!
        let expired = serde_json::json!({
            "verified_at_epoch_secs": 1000,
            "remote_version": 1,
            "row_count": v["row_count"],
        });
        fs::write(entry.path(), serde_json::to_vec(&expired).unwrap()).unwrap();
    }
    let ttl_refusal = funes_cmd_in(
        &host_a,
        Some(&repo_a),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    assert!(
        !ttl_refusal.status.success(),
        "TTL refresh must catch row_count < prev.row_count and refuse Disjoint::Unexplained"
    );
    assert!(
        String::from_utf8_lossy(&ttl_refusal.stderr).contains("held chunks from this host before"),
        "{}",
        String::from_utf8_lossy(&ttl_refusal.stderr)
    );

    // Case 2 (`B1`): Now stamp `.verified` with `remote_version: 99` (so `rolled_back` is true) and
    // add `sa3` locally. BOTH Attempt 1 AND Attempt 2 MUST fail closed with `Disjoint::Unexplained`
    // (Attempt 1 must NEVER wipe `pushed/<uri>` before `confirm.proceed`!).
    for entry in walkdir::WalkDir::new(&verified_dir)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file() && e.path().extension().and_then(|s| s.to_str()) != Some("lock"))
    {
        let expired = serde_json::json!({
            "verified_at_epoch_secs": 1000,
            "remote_version": 99,
            "row_count": 2,
        });
        fs::write(entry.path(), serde_json::to_vec(&expired).unwrap()).unwrap();
    }
    write_turns(&turns_a, "a3.funes.jsonl", "sa3", &repo_a, &["third host A chunk"]);
    support::assert_success(&funes_cmd_in(
        &host_a,
        Some(&repo_a),
        &["index", turns_a.to_str().unwrap(), "--yes"],
        &emu_env,
    ));

    for attempt in 1..=2 {
        let out = funes_cmd_in(
            &host_a,
            Some(&repo_a),
            &["push", "--current-repo", "--if-ahead"],
            &emu_env,
        );
        assert!(
            !out.status.success(),
            "attempt {attempt}: --if-ahead must refuse Disjoint::Unexplained without erasing known_host"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("held chunks from this host before"),
            "attempt {attempt} expected Disjoint::Unexplained message, got:\n{stderr}"
        );
    }

    // Case 3: Stalled TCP listener verifies `--probe-timeout-ms 250` bounds probe duration!
    let stalled_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stalled_addr = stalled_listener.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        if let Ok((_sock, _)) = stalled_listener.accept() {
            std::thread::sleep(std::time::Duration::from_secs(10));
        }
    });
    let t_probe = Instant::now();
    let stalled_out = funes_cmd_in(
        &host_a,
        Some(&repo_a),
        &["push", "--current-repo", "--check", "--probe-timeout-ms", "250"],
        &[
            ("STORAGE_EMULATOR_HOST", stalled_addr.as_str()),
            ("FUNES_TRUFFLEHOG", scanner.to_str().unwrap()),
        ],
    );
    let probe_elapsed = t_probe.elapsed();
    support::assert_success(&stalled_out);
    assert!(
        String::from_utf8_lossy(&stalled_out.stdout).contains("connection: offline"),
        "{}",
        String::from_utf8_lossy(&stalled_out.stdout)
    );
    assert!(
        probe_elapsed.as_millis() < 2500,
        "expected --probe-timeout-ms 250 to time out quickly, took {probe_elapsed:?}"
    );
}

#[test]
fn held_secret_quarantine_skips_rescans_and_clears_on_scrub() {
    let fake = FakeGcs::start("team-bucket");
    let uri = "gs://team-bucket/secret-quarantine";
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("funes-home");
    let repo_dir = tmp.path().join("acme-sec");
    init_git_repo(&repo_dir, "https://github.com/acme/sec.git", None);
    let (scanner, count_file) = counting_scanner(tmp.path());
    let emu_env = [
        ("STORAGE_EMULATOR_HOST", fake.addr.as_str()),
        ("FUNES_TRUFFLEHOG", scanner.to_str().unwrap()),
    ];
    support::assert_success(&funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["config", "set-repo", "acme/sec", uri],
        &emu_env,
    ));

    // Case A: 100% secret-blocked (`exit 2`) records `.held` and repeat `--if-ahead` exits 2
    // immediately with 0 network calls and 0 new TruffleHog spawns!
    let turns = tmp.path().join("turns");
    write_turns(
        &turns,
        "only_secret.funes.jsonl",
        "sec-only",
        &repo_dir,
        &["oops leaked HOLD_THIS_SECRET_ROW in transcript"],
    );
    support::assert_success(&funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["index", turns.to_str().unwrap(), "--yes"],
        &emu_env,
    ));

    let out = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    assert_eq!(out.status.code(), Some(2), "100% held back must exit 2");
    assert_eq!(scan_count(&count_file), 1);

    fake.reset_counters();
    let out2 = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    assert_eq!(out2.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&out2.stdout).contains("quarantined"),
        "{}",
        String::from_utf8_lossy(&out2.stdout)
    );
    assert_eq!(fake.requests(), 0, "quarantined 100% holdback must do 0 HTTP calls");
    assert_eq!(scan_count(&count_file), 1, "quarantined holdback must skip TruffleHog");

    // Case B: Add a clean session -> partial holdback publishes clean row (exit 0) and keeps secret
    // row in `.held`; next `--if-ahead` exits 0 in 0 HTTP calls and 0 TruffleHog runs while still
    // emitting the `held back` warning!
    write_turns(
        &turns,
        "clean.funes.jsonl",
        "clean-sess",
        &repo_dir,
        &["completely clean architectural notes"],
    );
    support::assert_success(&funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["index", turns.to_str().unwrap(), "--yes"],
        &emu_env,
    ));

    let out3 = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    support::assert_success(&out3);
    let out3_s = String::from_utf8_lossy(&out3.stdout);
    assert!(
        out3_s.contains("pushed 1 chunks") || out3_s.contains("pushed 1 chunk"),
        "{out3_s}"
    );
    assert!(out3_s.contains("held back 1 row"), "{out3_s}");
    let scans_after_partial = scan_count(&count_file);

    fake.reset_counters();
    let out4 = funes_cmd_in(
        &home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    support::assert_success(&out4);
    let out4_s = String::from_utf8_lossy(&out4.stdout);
    assert!(out4_s.contains("already up to date (local receipt)"), "{out4_s}");
    assert!(
        out4_s.contains("held back 1 row(s) containing secrets (quarantined)"),
        "{out4_s}"
    );
    assert_eq!(fake.requests(), 0);
    assert_eq!(scan_count(&count_file), scans_after_partial);

    // `--check` reports `ahead_chunks: 0` and `held_chunks: 1`.
    let chk = funes_cmd_in(&home, Some(&repo_dir), &["push", "--current-repo", "--check"], &emu_env);
    support::assert_success(&chk);
    let chk_s = String::from_utf8_lossy(&chk.stdout);
    assert!(chk_s.contains("ahead_chunks: 0"), "{chk_s}");
    assert!(chk_s.contains("held_chunks: 1"), "{chk_s}");

    // Case C: `funes scrub` drops the unredactable secret block and clears `.held`!
    let scrub_out = funes_cmd_in(&home, Some(&repo_dir), &["scrub"], &emu_env);
    support::assert_success(&scrub_out);
    let chk2 = funes_cmd_in(&home, Some(&repo_dir), &["push", "--current-repo", "--check"], &emu_env);
    support::assert_success(&chk2);
    assert!(
        String::from_utf8_lossy(&chk2.stdout).contains("held_chunks: 0"),
        "{}",
        String::from_utf8_lossy(&chk2.stdout)
    );
}

#[test]
fn multi_remote_fork_isolation_and_single_repo_unfiltered_bound_guard() {
    let fake = FakeGcs::start("team-bucket");
    let fork_uri = "gs://team-bucket/private-fork";
    let upstream_uri = "gs://team-bucket/public-upstream";
    let bound_uri = "gs://team-bucket/personal-bound";
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("funes-home");
    let (scanner, _) = counting_scanner(tmp.path());
    let emu_env = [
        ("STORAGE_EMULATOR_HOST", fake.addr.as_str()),
        ("FUNES_TRUFFLEHOG", scanner.to_str().unwrap()),
    ];

    // Checkout has `origin = acme/private-fork` AND `upstream = oss/public-lib`.
    // `funes index` stamps `Chunk.repo = "acme/private-fork oss/public-lib"` for recall visibility,
    // but `push --repo oss/public-lib` MUST NOT leak those private-fork chunks (`T4`)!
    let fork_dir = tmp.path().join("fork-checkout");
    init_git_repo(
        &fork_dir,
        "https://github.com/acme/private-fork.git",
        Some("https://github.com/oss/public-lib.git"),
    );
    let turns = tmp.path().join("turns");
    write_turns(
        &turns,
        "fork.funes.jsonl",
        "fork-s1",
        &fork_dir,
        &["confidential internal fork architecture notes"],
    );
    support::assert_success(&funes_cmd_in(
        &home,
        Some(&fork_dir),
        &["index", turns.to_str().unwrap(), "--yes"],
        &emu_env,
    ));

    support::assert_success(&funes_cmd_in(
        &home,
        Some(&fork_dir),
        &["config", "set-repo", "acme/private-fork", fork_uri],
        &emu_env,
    ));
    support::assert_success(&funes_cmd_in(
        &home,
        Some(&fork_dir),
        &["config", "set-repo", "oss/public-lib", upstream_uri],
        &emu_env,
    ));

    // Attempting to push `--repo oss/public-lib` finds 0 candidate chunks (refuses to match
    // secondary `upstream` token when authoritative `origin` is `acme/private-fork`!).
    let leak_attempt = funes_cmd_in(
        &home,
        Some(&fork_dir),
        &["push", upstream_uri, "--repo", "oss/public-lib", "--if-ahead"],
        &emu_env,
    );
    support::assert_success(&leak_attempt);
    let leak_stdout = String::from_utf8_lossy(&leak_attempt.stdout);
    assert!(
        leak_stdout.contains("already up to date (0 local chunks)"),
        "private-fork session must never match oss/public-lib push: {leak_stdout}"
    );

    // T5: Even though local Lance has only ONE distinct `repo` string (`distinct_repos.len() == 1`),
    // an unfiltered push to `bound_uri` MUST fail closed because `acme/private-fork` is mapped to
    // `fork_uri` in `[repo_remotes]`!
    let unfiltered = funes_cmd_in(&home, Some(&fork_dir), &["push", bound_uri, "--yes"], &emu_env);
    assert!(
        !unfiltered.status.success(),
        "unfiltered push to bound remote must fail closed when single repo is mapped elsewhere"
    );
    assert!(
        String::from_utf8_lossy(&unfiltered.stderr).contains("[repo_remotes]"),
        "{}",
        String::from_utf8_lossy(&unfiltered.stderr)
    );

    // Meanwhile, `--current-repo --if-ahead` inside `fork_dir` cleanly publishes the chunk to `fork_uri`!
    let fork_push = funes_cmd_in(
        &home,
        Some(&fork_dir),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    support::assert_success(&fork_push);
    assert!(
        String::from_utf8_lossy(&fork_push.stdout).contains("pushed 1 chunks")
            || String::from_utf8_lossy(&fork_push.stdout).contains("pushed 1 chunk"),
        "{}",
        String::from_utf8_lossy(&fork_push.stdout)
    );
}

#[test]
fn first_publish_conflict_recovers_via_append_and_status_renders_auto_sync() {
    let fake = FakeGcs::start("team-bucket");
    let uri = "gs://team-bucket/race-mem";
    let tmp = tempfile::tempdir().unwrap();
    let (scanner, _) = counting_scanner(tmp.path());
    let emu_env = [
        ("STORAGE_EMULATOR_HOST", fake.addr.as_str()),
        ("FUNES_TRUFFLEHOG", scanner.to_str().unwrap()),
    ];

    // Prepare a valid V1 dataset snapshot on `seed_home` so we can inject it atomically when
    // `writer_home` attempts its `WriteMode::Create` manifest PUT (`x-goog-if-generation-match: 0`).
    let seed_home = tmp.path().join("seed-home");
    let repo_dir = tmp.path().join("acme-race");
    init_git_repo(&repo_dir, "https://github.com/acme/race.git", None);
    let seed_turns = tmp.path().join("seed-turns");
    write_turns(
        &seed_turns,
        "seed.funes.jsonl",
        "seed-s1",
        &repo_dir,
        &["concurrent writer A"],
    );
    support::assert_success(&funes_cmd_in(
        &seed_home,
        Some(&repo_dir),
        &["index", seed_turns.to_str().unwrap(), "--yes"],
        &emu_env,
    ));
    support::assert_success(&funes_cmd_in(
        &seed_home,
        Some(&repo_dir),
        &["push", uri, "--repo", "acme/race", "--yes"],
        &emu_env,
    ));
    let v1_snap = fake.snapshot_objects();
    fake.clear_all_objects();
    fake.arm_first_publish_race_seed(v1_snap);

    // Writer B sees an empty remote, runs `first_publish`, hits `412 Precondition Failed` because
    // Writer A just created v1, and seamlessly recovers via `append_to` (`F6`)!
    let writer_home = tmp.path().join("writer-home");
    support::assert_success(&funes_cmd_in(
        &writer_home,
        Some(&repo_dir),
        &["config", "set-repo", "acme/race", uri],
        &emu_env,
    ));
    let writer_turns = tmp.path().join("writer-turns");
    write_turns(
        &writer_turns,
        "w.funes.jsonl",
        "writer-s2",
        &repo_dir,
        &["concurrent writer B"],
    );
    support::assert_success(&funes_cmd_in(
        &writer_home,
        Some(&repo_dir),
        &["index", writer_turns.to_str().unwrap(), "--yes"],
        &emu_env,
    ));
    let race_out = funes_cmd_in(
        &writer_home,
        Some(&repo_dir),
        &["push", "--current-repo", "--if-ahead"],
        &emu_env,
    );
    support::assert_success(&race_out);
    assert!(
        String::from_utf8_lossy(&race_out.stdout).contains("pushed 1 chunk"),
        "{}",
        String::from_utf8_lossy(&race_out.stdout)
    );

    // Verify `funes status` renders both `[repo_remotes]` coverage and `$FUNES_HOME/auto-sync/*.json`.
    let auto_sync = writer_home.join("auto-sync");
    fs::create_dir_all(&auto_sync).unwrap();
    fs::write(
        auto_sync.join("acme__race.json"),
        r#"{"repo_id":"acme/race","last_status":"ok","last_push_ts":"2026-12-30T08:15:00Z"}"#,
    )
    .unwrap();
    let st = funes_cmd_in(&writer_home, Some(&repo_dir), &["status"], &emu_env);
    support::assert_success(&st);
    let st_out = String::from_utf8_lossy(&st.stdout);
    assert!(st_out.contains("repo remotes:"), "{st_out}");
    assert!(st_out.contains("acme/race -> gs://team-bucket/race-mem"), "{st_out}");
    assert!(st_out.contains("auto-sync:"), "{st_out}");
    assert!(
        st_out.contains("acme/race: ok (last push 2026-12-30T08:15:00Z)"),
        "{st_out}"
    );
}
