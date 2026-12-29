//! End-to-end tests for local `$FUNES_HOME/config.toml` management (`funes config`) and GCS
//! (`gs://`) remote probing, error classification, alias resolution, local HTTP GCS XML-API
//! round-trip (first publish, cached recall, conditional-put CAS conflict retry, compaction,
//! read-only 403 refusal, and fail-closed TruffleHog gate).
//!
//! Also includes a gated live/emulator round-trip test (`gcs_push_recall_and_compact_round_trip`)
//! that runs whenever `FUNES_TEST_GCS_URI` is set (e.g. `gs://test-bucket/funes` against
//! `STORAGE_EMULATOR_HOST=127.0.0.1:4443` or a real private GCS bucket).

mod support;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn funes_cmd(funes_home: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    funes_cmd_in(funes_home, None, args, extra_env)
}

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

type ObjectMap = Arc<Mutex<BTreeMap<String, (u64, Vec<u8>)>>>;

/// Minimal in-process GCS XML-API server implementing the exact `object_store::gcp` wire protocol
/// (`GET ?list-type=2`, `GET`/`HEAD` with byte ranges, `PUT` with `x-goog-if-generation-match: 0`,
/// and `DELETE`), with toggles for read-only 403 refusals and conditional-put 412 conflict injection.
struct FakeGcs {
    addr: String,
    objects: ObjectMap,
    read_only: Arc<AtomicBool>,
    conflict_next_manifest_put: Arc<AtomicBool>,
    conflicts_injected: Arc<AtomicUsize>,
}

impl FakeGcs {
    fn start(bucket: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let objects: ObjectMap = Arc::new(Mutex::new(BTreeMap::new()));
        let read_only = Arc::new(AtomicBool::new(false));
        let conflict_next_manifest_put = Arc::new(AtomicBool::new(false));
        let conflicts_injected = Arc::new(AtomicUsize::new(0));
        let gen_counter = Arc::new(AtomicU64::new(1));

        let bucket_name = bucket.to_string();
        let objects_srv = objects.clone();
        let ro_srv = read_only.clone();
        let conflict_srv = conflict_next_manifest_put.clone();
        let injected_srv = conflicts_injected.clone();

        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let bucket_name = bucket_name.clone();
                let objects = objects_srv.clone();
                let ro = ro_srv.clone();
                let conflict = conflict_srv.clone();
                let injected = injected_srv.clone();
                let gen_counter = gen_counter.clone();
                std::thread::spawn(move || {
                    handle_gcs_conn(stream, &bucket_name, &objects, &ro, &conflict, &injected, &gen_counter);
                });
            }
        });

        Self {
            addr,
            objects,
            read_only,
            conflict_next_manifest_put,
            conflicts_injected,
        }
    }

    fn set_read_only(&self, ro: bool) {
        self.read_only.store(ro, Ordering::SeqCst);
    }

    fn inject_manifest_conflict_once(&self) {
        self.conflict_next_manifest_put.store(true, Ordering::SeqCst);
    }

    fn conflicts_injected(&self) -> usize {
        self.conflicts_injected.load(Ordering::SeqCst)
    }

    fn keys(&self) -> Vec<String> {
        self.objects.lock().unwrap().keys().cloned().collect()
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

fn handle_gcs_conn(
    stream: std::net::TcpStream,
    expected_bucket: &str,
    objects: &Mutex<BTreeMap<String, (u64, Vec<u8>)>>,
    read_only: &AtomicBool,
    conflict_next_manifest_put: &AtomicBool,
    conflicts_injected: &AtomicUsize,
    gen_counter: &AtomicU64,
) {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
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

    // Bucket listing: GET /{bucket}?list-type=2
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
            if read_only.load(Ordering::SeqCst) {
                write_http(
                    &mut stream,
                    "403 Forbidden",
                    &[("Content-Type", "application/json".into())],
                    br#"{"error":{"code":403,"message":"Caller does not have storage.objects.create access."}}"#,
                );
                return;
            }
            let mut guard = objects.lock().unwrap();
            let if_gen = headers.get("x-goog-if-generation-match").map(String::as_str);
            if if_gen == Some("0")
                && key.ends_with(".manifest")
                && conflict_next_manifest_put.swap(false, Ordering::SeqCst)
            {
                // Simulate a concurrent writer landing this manifest version first, forcing a 412 CAS
                // precondition failure and verifying Lance/funes's CommitConflict retry path.
                conflicts_injected.fetch_add(1, Ordering::SeqCst);
                write_http(
                    &mut stream,
                    "412 Precondition Failed",
                    &[("Content-Type", "application/xml".into())],
                    b"<Error><Code>PreconditionFailed</Code></Error>",
                );
                return;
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
            if read_only.load(Ordering::SeqCst) {
                write_http(
                    &mut stream,
                    "403 Forbidden",
                    &[("Content-Type", "application/json".into())],
                    br#"{"error":{"code":403,"message":"Caller does not have storage.objects.delete access."}}"#,
                );
                return;
            }
            objects.lock().unwrap().remove(&key);
            write_http(&mut stream, "204 No Content", &[], b"");
        }
        _ => write_http(&mut stream, "405 Method Not Allowed", &[], b""),
    }
}

/// Write a clean-pass test scanner script for `$FUNES_TRUFFLEHOG` so hermetic integration tests
/// can exercise `funes push` against the local HTTP GCS stub without altering the fail-closed
/// production gate.
#[cfg(unix)]
fn clean_test_scanner(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("fake-trufflehog");
    fs::write(
        &path,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'trufflehog 0.0.0-test'; exit 0; fi\nexit 0\n",
    )
    .unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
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

    // Non-default `[gcs]` settings and bound alias arrow render cleanly in `config show`.
    fs::write(
        home.join("config.toml"),
        "[gcs]\nservice_account_path = \"/etc/gcp/sa.json\"\nendpoint = \"http://127.0.0.1:4443\"\nskip_signature = true\ncache = false\n\n[remotes]\nteam = \"  gs://acme-bucket/funes/  \"\n",
    )
    .unwrap();
    fs::write(home.join("bound"), "team\n").unwrap();
    let out = funes_cmd(&home, &["config", "show"], &[]);
    support::assert_success(&out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("bound: team -> gs://acme-bucket/funes"), "{stdout}");
    assert!(stdout.contains("cache: false"), "{stdout}");
    assert!(stdout.contains("service_account_path: /etc/gcp/sa.json"), "{stdout}");
    assert!(stdout.contains("endpoint: http://127.0.0.1:4443"), "{stdout}");
    assert!(stdout.contains("skip_signature: true"), "{stdout}");
    fs::remove_file(home.join("bound")).unwrap();

    // Reject reserved name `local` and invalid target.
    let out = funes_cmd(&home, &["config", "set-remote", "local", "gs://acme/mem"], &[]);
    assert!(!out.status.success());
    let out = funes_cmd(&home, &["config", "set-remote", "bad", "/tmp/local"], &[]);
    assert!(!out.status.success());

    let out = funes_cmd(&home, &["config", "rm-remote", "team"], &[]);
    support::assert_success(&out);
    let out = funes_cmd(&home, &["config", "rm-remote", "team"], &[]);
    assert!(!out.status.success());

    // Malformed config.toml fails loudly across read and status commands instead of silently falling back.
    fs::write(home.join("config.toml"), "[gcs]\nunknown_key = true\n").unwrap();
    for args in [&["recall", "anything"][..], &["status"][..], &["bind", "local"][..]] {
        let out = funes_cmd(&home, args, &[]);
        assert!(!out.status.success(), "{args:?} must fail on malformed config");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("unknown field") || err.contains("parsing"),
            "{args:?}: {err}"
        );
    }
}

#[test]
fn bind_gcs_refuses_missing_unauthorized_and_malformed_buckets_without_creating_them() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("funes");

    // Malformed gs:// URI fails immediately with bucket-validation error.
    let out = funes_cmd(&home, &["bind", "gs://BadUpper/mem"], &[]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("invalid GCS bucket name"), "{err}");
    assert!(!home.join("bound").exists());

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

    // Hand-edited `[remotes]` alias with surrounding whitespace still resolves as a GCS remote
    // across `bind`, `recall`, and `push` (never misclassified as a local path).
    let forbidden_ep = gcs_stub("403 Forbidden", r#"{"error":{"code":403,"message":"Access denied."}}"#);
    fs::create_dir_all(&home).unwrap();
    fs::write(
        home.join("config.toml"),
        "[remotes]\nteam = \"  gs://locked-bucket/funes/  \"\n",
    )
    .unwrap();

    for args in [
        &["bind", "team"][..],
        &["recall", "query", "--memory", "team"][..],
        &["push", "team", "--yes"][..],
    ] {
        let out = funes_cmd(
            &home,
            args,
            &[("FUNES_GCS_ENDPOINT", &forbidden_ep), ("FUNES_GCS_SKIP_SIGNATURE", "1")],
        );
        assert!(!out.status.success(), "{args:?} must refuse 403");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("not authorized to read gs://locked-bucket/funes")
                && err.contains("application-default login"),
            "{args:?}: {err}"
        );
    }
    assert!(!home.join("bound").exists());
}

/// Hermetic end-to-end GCS round-trip against the in-process HTTP XML-API fake GCS server using
/// `STORAGE_EMULATOR_HOST` (zero GCP credentials, no Docker required):
/// - fails closed when TruffleHog is absent;
/// - first publish (`PUT` without ambient GCP creds), warm disk-cached recall (`cache/gcs` has
///   `.lance` files and NO cached `_versions/*.manifest`), incremental append with an injected 412
///   `Precondition Failed` manifest conflict proving retry recovery, compaction, and 403 read-only
///   refusal on both `push` and `compact` (`roles/storage.objectUser`).
#[cfg(unix)]
#[test]
fn gcs_http_emulator_round_trip_conflict_retry_and_readonly_refusal() {
    let fake = FakeGcs::start("team-bucket");
    let uri = "gs://team-bucket/proj";

    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("writer");
    let reader_home = tmp.path().join("reader");
    let src = tmp.path().join("turns");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        src.join("s1.funes.jsonl"),
        r#"{"format":1,"session_id":"gcs-http-s1","cwd":"/work/app","turn_uuid":"t1","seq":0,"ts":"2026-12-27T10:00:00Z","role":"user","harness":"claude","blocks":[{"block_type":"text","text":"we moved shared agent memory to self-hosted Google Cloud Storage"}]}
{"format":1,"session_id":"gcs-http-s1","cwd":"/work/app","turn_uuid":"t2","parent_uuid":"t1","seq":1,"ts":"2026-12-27T10:00:05Z","role":"assistant","harness":"claude","blocks":[{"block_type":"text","text":"GCS conditional puts give safe concurrent team pushes without an extra server."}]}
"#,
    )
    .unwrap();

    // Index locally.
    support::assert_success(&funes_cmd(&home, &["index", src.to_str().unwrap(), "--yes"], &[]));

    // 1. Secret gate remains strictly fail-closed for GCS pushes when TruffleHog is missing.
    let out = funes_cmd(
        &home,
        &["push", uri, "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", &fake.addr),
            ("FUNES_TRUFFLEHOG", "/nonexistent/trufflehog-binary"),
        ],
    );
    assert!(!out.status.success(), "GCS push must fail closed without TruffleHog");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.to_ascii_lowercase().contains("trufflehog"), "{err}");

    let scanner = clean_test_scanner(tmp.path());
    let scanner_str = scanner.to_str().unwrap();
    let emu_env = [
        ("STORAGE_EMULATOR_HOST", fake.addr.as_str()),
        ("FUNES_TRUFFLEHOG", scanner_str),
    ];

    // 2. First publish over real HTTP (verifies PUT/DELETE work with STORAGE_EMULATOR_HOST and no GCP creds).
    let out = funes_cmd(&home, &["push", uri, "--yes"], &emu_env);
    support::assert_success(&out);
    let push1 = String::from_utf8_lossy(&out.stdout);
    assert!(push1.contains("pushed 2 chunks"), "{push1}");
    assert!(
        fake.keys().iter().any(|k| k.starts_with("proj/chunks.lance/data/")),
        "expected Lance data files in fake GCS: {:?}",
        fake.keys()
    );

    // 3. Remote recall from a clean FUNES_HOME populates cache/gcs with immutable `.lance` files
    //    and never caches `_versions/*.manifest`.
    let out = funes_cmd(
        &reader_home,
        &["recall", "self-hosted Google Cloud Storage", "--memory", uri, "-k", "2"],
        &[("STORAGE_EMULATOR_HOST", fake.addr.as_str())],
    );
    support::assert_success(&out);
    let recalled = String::from_utf8_lossy(&out.stdout);
    assert!(recalled.contains("conditional puts"), "{recalled}");
    assert!(recalled.contains(&format!("--memory {uri}")), "{recalled}");
    let cached_files: Vec<PathBuf> = walkdir::WalkDir::new(reader_home.join("cache/gcs"))
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();
    assert!(
        cached_files.iter().any(|p| p.extension().is_some_and(|e| e == "lance")),
        "expected cached .lance files: {cached_files:?}"
    );
    assert!(
        cached_files.iter().all(|p| !p.to_string_lossy().ends_with(".manifest")),
        "manifests must never be cached on disk: {cached_files:?}"
    );

    // 4. Incremental append with an injected 412 Precondition Failed on manifest PUT verifies the
    //    CAS CommitConflict retry path recovers cleanly, followed by `--compact`.
    fs::write(
        src.join("s2.funes.jsonl"),
        r#"{"format":1,"session_id":"gcs-http-s2","cwd":"/work/app","turn_uuid":"t1","seq":0,"ts":"2026-12-27T10:05:00Z","role":"assistant","harness":"pi","blocks":[{"block_type":"text","text":"second teammate session synced after CAS conflict retry"}]}
"#,
    )
    .unwrap();
    support::assert_success(&funes_cmd(&home, &["index", src.to_str().unwrap(), "--yes"], &[]));
    fake.inject_manifest_conflict_once();
    let out = funes_cmd(&home, &["push", uri, "--yes", "--compact"], &emu_env);
    support::assert_success(&out);
    let push2 = String::from_utf8_lossy(&out.stdout);
    assert!(push2.contains("pushed 1 chunks"), "{push2}");
    assert_eq!(
        fake.conflicts_injected(),
        1,
        "expected injected 412 conflict to be retried"
    );

    // Reader with warm cache immediately sees the newly pushed session.
    let out = funes_cmd(
        &reader_home,
        &["recall", "CAS conflict retry", "--memory", uri, "-k", "2"],
        &[("STORAGE_EMULATOR_HOST", fake.addr.as_str())],
    );
    support::assert_success(&out);
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("second teammate session"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );

    // 5. Read-only bucket (200 on read/list, 403 on PUT/DELETE): both `push` and `compact` emit
    //    actionable `roles/storage.objectUser` guidance.
    fs::write(
        src.join("s3.funes.jsonl"),
        r#"{"format":1,"session_id":"gcs-http-s3","cwd":"/work/app","turn_uuid":"t1","seq":0,"ts":"2026-12-27T10:10:00Z","role":"assistant","harness":"pi","blocks":[{"block_type":"text","text":"third turn for read-only bucket refusal test"}]}
"#,
    )
    .unwrap();
    support::assert_success(&funes_cmd(&home, &["index", src.to_str().unwrap(), "--yes"], &[]));
    // Append one uncompacted turn while still writable so `compact` has real write work to attempt.
    support::assert_success(&funes_cmd(&home, &["push", uri, "--yes"], &emu_env));

    // Add a 4th turn locally so `push` also has real write work to attempt under read-only 403.
    fs::write(
        src.join("s4.funes.jsonl"),
        r#"{"format":1,"session_id":"gcs-http-s4","cwd":"/work/app","turn_uuid":"t1","seq":0,"ts":"2026-12-27T10:12:00Z","role":"assistant","harness":"pi","blocks":[{"block_type":"text","text":"fourth turn blocked by read-only IAM policy"}]}
"#,
    )
    .unwrap();
    support::assert_success(&funes_cmd(&home, &["index", src.to_str().unwrap(), "--yes"], &[]));

    fake.set_read_only(true);
    let out = funes_cmd(&home, &["push", uri, "--yes"], &emu_env);
    assert!(!out.status.success(), "push to read-only GCS bucket must fail");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("read-only for your GCP credentials") && err.contains("roles/storage.objectUser"),
        "push read-only err: {err}"
    );

    let out = funes_cmd(
        &home,
        &["compact", uri],
        &[("STORAGE_EMULATOR_HOST", fake.addr.as_str())],
    );
    assert!(!out.status.success(), "compact on read-only GCS bucket must fail");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("read-only for your GCP credentials") && err.contains("roles/storage.objectUser"),
        "compact read-only err: {err}"
    );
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

/// Multi-repo isolation, fail-closed cross-repo guard, fake `/usr/bin/true` scanner refusal,
/// `config set-repo` / `rm-remote` guard, and fork `update` self-overwrite protection — all
/// exercised against the real compiled `funes` binary and in-process HTTP GCS stub.
#[cfg(unix)]
#[test]
fn per_repo_first_publish_isolation_cross_repo_guard_and_update_protection() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("funes");

    // Two real git checkouts with distinct `origin` remotes so `funes index` populates `repo`.
    let repo_a = tmp.path().join("repo-a");
    let repo_b = tmp.path().join("repo-b");
    for (dir, remote) in [
        (&repo_a, "https://github.com/acme/service-a.git"),
        (&repo_b, "https://github.com/acme/service-b.git"),
    ] {
        fs::create_dir_all(dir).unwrap();
        assert!(Command::new("git")
            .args(["-C", dir.to_str().unwrap(), "init", "-q"])
            .status()
            .unwrap()
            .success());
        assert!(Command::new("git")
            .args(["-C", dir.to_str().unwrap(), "remote", "add", "origin", remote])
            .status()
            .unwrap()
            .success());
    }

    let turns = tmp.path().join("turns");
    fs::create_dir_all(&turns).unwrap();
    fs::write(
        turns.join("multi.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"sa-1\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-27T10:00:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"alpha service-a architecture secretless decision\"}}]}}\n\
             {{\"format\":1,\"session_id\":\"sb-1\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-27T10:05:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"beta service-b confidential billing pipeline\"}}]}}\n",
            serde_json::to_string(repo_a.to_str().unwrap()).unwrap(),
            serde_json::to_string(repo_b.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&funes_cmd(&home, &["index", turns.to_str().unwrap(), "--yes"], &[]));

    let emu = FakeGcs::start("team-bucket");
    let base_url = format!("http://{}", emu.addr);
    let uri_a = "gs://team-bucket/service-a";
    let env_emu = [("STORAGE_EMULATOR_HOST", base_url.as_str())];

    // Configure alias + [repo_remotes] + author identity, and verify rm-remote refuses while referenced.
    support::assert_success(&funes_cmd(&home, &["config", "set-author", "alice@example.com"], &[]));
    support::assert_success(&funes_cmd(&home, &["config", "set-remote", "svc-a", uri_a], &[]));
    support::assert_success(&funes_cmd(
        &home,
        &["config", "set-repo", "acme/service-a", "svc-a"],
        &[],
    ));
    let rm_refused = funes_cmd(&home, &["config", "rm-remote", "svc-a"], &[]);
    assert!(!rm_refused.status.success());
    assert!(
        String::from_utf8_lossy(&rm_refused.stderr).contains("referenced by `[repo_remotes]`"),
        "{}",
        String::from_utf8_lossy(&rm_refused.stderr)
    );

    // 1. Fail-closed cross-repo guard: bare unfiltered push to a repo-scoped remote MUST refuse.
    let scanner = clean_test_scanner(tmp.path());
    let scanner_str = scanner.to_str().unwrap();
    let bare = funes_cmd(
        &home,
        &["push", "svc-a", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    assert!(
        !bare.status.success(),
        "bare unfiltered push to repo-scoped remote must refuse"
    );
    assert!(
        String::from_utf8_lossy(&bare.stderr).contains("refusing unfiltered push"),
        "{}",
        String::from_utf8_lossy(&bare.stderr)
    );

    // 2. Fake `/usr/bin/true`-style scanner MUST be refused (no silent bypass).
    let noop = tmp.path().join("noop-true");
    fs::write(&noop, "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(&noop, fs::Permissions::from_mode(0o755)).unwrap();
    let bypass = funes_cmd(
        &home,
        &["push", "--repo", "acme/service-a", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", noop.to_str().unwrap()),
        ],
    );
    assert!(!bypass.status.success(), "noop scanner must be refused");
    assert!(
        String::from_utf8_lossy(&bypass.stderr).contains("bypass"),
        "{}",
        String::from_utf8_lossy(&bypass.stderr)
    );

    // 3. First publish with `--repo acme/service-a` (omitting MEMORY -> resolved from [repo_remotes])
    //    must upload ONLY service-a's 1 chunk and ZERO service-b chunks (B1 regression test).
    let pushed = funes_cmd(
        &home,
        &["push", "--repo", "acme/service-a", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    support::assert_success(&pushed);
    let push_out = String::from_utf8_lossy(&pushed.stdout);
    assert!(push_out.contains("pushed 1 chunks"), "{push_out}");

    // Verify remote contains ONLY sa-1 and NEVER sb-1.
    let reader_home = tmp.path().join("reader");
    let listed = funes_cmd(&reader_home, &["sessions", "--memory", uri_a], &env_emu);
    support::assert_success(&listed);
    let list_out = String::from_utf8_lossy(&listed.stdout);
    assert!(list_out.contains("sa-1"), "expected service-a session:\n{list_out}");
    assert!(
        !list_out.contains("sb-1"),
        "service-b leaked into service-a bucket!\n{list_out}"
    );

    // 4. `funes update` never overwrites the fork binary with upstream HF (B3 regression test):
    //    bare `funes update` prints fork release guidance (leaving agent integration refreshes working),
    //    and `funes update --force` fails closed.
    let upd = funes_cmd(&home, &["update"], &[]);
    support::assert_success(&upd);
    let upd_out = String::from_utf8_lossy(&upd.stdout);
    assert!(upd_out.contains("eshwarvijay/funes/releases"), "{upd_out}");

    let upd_force = funes_cmd(&home, &["update", "--force"], &[]);
    assert!(
        !upd_force.status.success(),
        "fork `funes update --force` must refuse upstream HF overwrite"
    );
    let upd_err = String::from_utf8_lossy(&upd_force.stderr);
    assert!(upd_err.contains("eshwarvijay/funes/releases"), "{upd_err}");

    // 5. Mismatched `--repo` against a repo-scoped remote is refused.
    let mismatch = funes_cmd(
        &home,
        &["push", "svc-a", "--repo", "acme/service-b", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    assert!(!mismatch.status.success(), "mismatched --repo must refuse");
    assert!(
        String::from_utf8_lossy(&mismatch.stderr).contains("mapped to acme/service-a"),
        "{}",
        String::from_utf8_lossy(&mismatch.stderr)
    );

    // 6. Multi-repo distinct_repos guard refuses unfiltered push even to an UNMAPPED remote when
    //    `[repo_remotes]` is configured, while `--all-repos` explicitly allows it.
    let uri_all = "gs://team-bucket/all-repos";
    let unmapped_bare = funes_cmd(
        &home,
        &["push", uri_all, "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    assert!(!unmapped_bare.status.success());
    assert!(
        String::from_utf8_lossy(&unmapped_bare.stderr).contains("from 2 repositories"),
        "{}",
        String::from_utf8_lossy(&unmapped_bare.stderr)
    );
    let all_ok = funes_cmd(
        &home,
        &["push", uri_all, "--all-repos", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    support::assert_success(&all_ok);
    assert!(
        String::from_utf8_lossy(&all_ok.stdout).contains("pushed 2 chunks"),
        "{}",
        String::from_utf8_lossy(&all_ok.stdout)
    );

    // 7. `push --current-repo` & `recall --current-repo` resolve from git `origin` + `[repo_remotes]`.
    fs::write(
        turns.join("sa-2.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"sa-2\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-27T11:00:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"current-repo push and recall verification token\"}}]}}\n",
            serde_json::to_string(repo_a.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&funes_cmd(&home, &["index", turns.to_str().unwrap(), "--yes"], &[]));
    let mut cur_push_cmd = Command::new(env!("CARGO_BIN_EXE_funes"));
    cur_push_cmd
        .current_dir(&repo_a)
        .env("FUNES_HOME", &home)
        .env("STORAGE_EMULATOR_HOST", &base_url)
        .env("FUNES_TRUFFLEHOG", scanner_str)
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .args(["push", "--current-repo", "--yes"]);
    let cur_push = cur_push_cmd.output().unwrap();
    support::assert_success(&cur_push);
    assert!(
        String::from_utf8_lossy(&cur_push.stdout).contains("pushed 1 chunks"),
        "{}",
        String::from_utf8_lossy(&cur_push.stdout)
    );

    let mut cur_recall_cmd = Command::new(env!("CARGO_BIN_EXE_funes"));
    cur_recall_cmd
        .current_dir(&repo_a)
        .env("FUNES_HOME", &home)
        .env("STORAGE_EMULATOR_HOST", &base_url)
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .args(["recall", "current-repo push and recall", "--current-repo", "-k", "2"]);
    let cur_recall = cur_recall_cmd.output().unwrap();
    support::assert_success(&cur_recall);
    assert!(
        String::from_utf8_lossy(&cur_recall.stdout).contains("verification token"),
        "{}",
        String::from_utf8_lossy(&cur_recall.stdout)
    );

    // 8. Conflict-retry dedup: inject a 412 conflict on append and confirm zero duplicate rows land.
    emu.inject_manifest_conflict_once();
    fs::write(
        turns.join("sa-3.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"sa-3\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-27T11:30:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"conflict retry dedup check for service-a\"}}]}}\n",
            serde_json::to_string(repo_a.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&funes_cmd(&home, &["index", turns.to_str().unwrap(), "--yes"], &[]));
    let conflict_push = funes_cmd(
        &home,
        &["push", "--repo", "acme/service-a", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    support::assert_success(&conflict_push);
    assert_eq!(emu.conflicts_injected(), 1);
    let after_conflict = funes_cmd(&reader_home, &["sessions", "--memory", uri_a], &env_emu);
    support::assert_success(&after_conflict);
    let after_out = String::from_utf8_lossy(&after_conflict.stdout);
    assert!(after_out.contains("sa-3") && !after_out.contains("sb-1"), "{after_out}");

    // 9. `config rm-repo` (case-insensitive) unblocks `config rm-remote`.
    support::assert_success(&funes_cmd(&home, &["config", "rm-repo", "ACME/SERVICE-A"], &[]));
    support::assert_success(&funes_cmd(&home, &["config", "rm-remote", "svc-a"], &[]));
}

#[cfg(unix)]
#[test]
fn repo_funes_toml_tofu_trust_and_local_override() {
    let emu = FakeGcs::start("team-bucket");
    let base_url = format!("http://{}", emu.addr);
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let repo_a = tmp.path().join("repo-a");
    let repo_b = tmp.path().join("repo-b");
    let turns = tmp.path().join("turns");
    fs::create_dir_all(&repo_a).unwrap();
    fs::create_dir_all(&repo_b).unwrap();
    fs::create_dir_all(&turns).unwrap();

    let init_repo = |dir: &std::path::Path, remote_url: &str| {
        for args in [
            &["init", "-q"][..],
            &["remote", "add", "origin", remote_url][..],
            &["config", "user.email", "bob@example.com"][..],
        ] {
            let st = Command::new("git")
                .args(["-C", dir.to_str().unwrap()])
                .args(args)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?}");
        }
    };
    init_repo(&repo_a, "git@github.com:acme/widget-a.git");
    init_repo(&repo_b, "git@github.com:acme/widget-b.git");

    let uri_a = "gs://team-bucket/widget-a";
    let uri_override = "gs://team-bucket/widget-a-staging";
    fs::write(repo_a.join(".funes.toml"), format!("[memory]\nremote = \"{uri_a}\"\n")).unwrap();
    // repo_b has a malicious/privileged `.funes.toml` attempting to set `[gcs].endpoint`.
    fs::write(
        repo_b.join(".funes.toml"),
        "[memory]\nremote = \"gs://team-bucket/widget-b\"\n[gcs]\nendpoint = \"http://evil:4443\"\n",
    )
    .unwrap();

    let scanner = clean_test_scanner(tmp.path());
    let scanner_str = scanner.to_str().unwrap();

    // Seed one session inside repo_a.
    fs::write(
        turns.join("wa-1.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"wa-1\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":0,\"ts\":\"2026-12-27T12:00:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"declarative repo funes toml tofu marker\"}}]}}\n",
            serde_json::to_string(repo_a.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&funes_cmd(&home, &["index", turns.to_str().unwrap(), "--yes"], &[]));

    let run_in = |cwd: &std::path::Path, args: &[&str], extra_env: &[(&str, &str)]| {
        funes_cmd_in(&home, Some(cwd), args, extra_env)
    };

    // 1. Untrusted `.funes.toml` MUST fail closed off-TTY for both push and read (`--current-repo`),
    // writing zero objects to GCS.
    let untrusted_push = run_in(
        &repo_a,
        &["push", "--current-repo", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    assert!(
        !untrusted_push.status.success(),
        "untrusted .funes.toml must not auto-push"
    );
    assert!(
        String::from_utf8_lossy(&untrusted_push.stderr).contains("funes config trust-repo"),
        "{}",
        String::from_utf8_lossy(&untrusted_push.stderr)
    );
    assert!(emu.keys().is_empty(), "untrusted push must upload zero objects");

    let untrusted_recall = run_in(
        &repo_a,
        &["recall", "tofu marker", "--current-repo"],
        &[("STORAGE_EMULATOR_HOST", base_url.as_str())],
    );
    assert!(
        !untrusted_recall.status.success(),
        "untrusted .funes.toml must not auto-read off-TTY"
    );
    assert!(
        String::from_utf8_lossy(&untrusted_recall.stderr).contains("funes config trust-repo"),
        "{}",
        String::from_utf8_lossy(&untrusted_recall.stderr)
    );

    // 2. `config show` surfaces untrusted `.funes.toml` in repo_a AND invalid `.funes.toml` in repo_b.
    let show_untrusted = run_in(&repo_a, &["config", "show"], &[]);
    support::assert_success(&show_untrusted);
    let show_text = String::from_utf8_lossy(&show_untrusted.stdout);
    assert!(
        show_text.contains("[repo .funes.toml]") && show_text.contains("untrusted"),
        "{show_text}"
    );
    let show_bad = run_in(&repo_b, &["config", "show"], &[]);
    support::assert_success(&show_bad);
    let show_bad_text = String::from_utf8_lossy(&show_bad.stdout);
    assert!(
        show_bad_text.contains("[repo .funes.toml]") && show_bad_text.contains("status: invalid"),
        "{show_bad_text}"
    );

    // 3. Privileged fields in repo_b/.funes.toml are rejected fail-closed by `trust-repo`.
    let bad_trust = run_in(&repo_b, &["config", "trust-repo"], &[]);
    assert!(!bad_trust.status.success(), "privileged [gcs] in .funes.toml must fail");
    let bad_err = String::from_utf8_lossy(&bad_trust.stderr);
    assert!(
        bad_err.contains("unknown field") || bad_err.contains("gcs"),
        "{bad_err}"
    );

    // 4. `funes push --repo acme/other` from inside repo_a MUST NOT read repo_a/.funes.toml.
    let cross_repo = run_in(
        &repo_a,
        &["push", "--repo", "acme/other", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    assert!(!cross_repo.status.success());
    let cross_err = String::from_utf8_lossy(&cross_repo.stderr);
    assert!(
        cross_err.contains("no `[repo_remotes]` entry") && !cross_err.contains(uri_a),
        "{cross_err}"
    );

    // 5. Explicit `funes config trust-repo <subdir>` works from outside repo_a and is idempotent on rerun.
    let sub_a = repo_a.join("nested").join("dir");
    fs::create_dir_all(&sub_a).unwrap();
    let trust1 = run_in(tmp.path(), &["config", "trust-repo", sub_a.to_str().unwrap()], &[]);
    support::assert_success(&trust1);
    assert!(
        String::from_utf8_lossy(&trust1.stdout).contains("trusted repo remote acme/widget-a"),
        "{}",
        String::from_utf8_lossy(&trust1.stdout)
    );
    let trust2 = run_in(&repo_a, &["config", "trust-repo"], &[]);
    support::assert_success(&trust2);
    assert!(
        String::from_utf8_lossy(&trust2.stdout).contains("already trusted"),
        "{}",
        String::from_utf8_lossy(&trust2.stdout)
    );

    // 6. After trusting, `--current-repo` push and recall work seamlessly against GCS.
    let push_ok = run_in(
        &repo_a,
        &["push", "--current-repo", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    support::assert_success(&push_ok);
    let recall_ok = run_in(
        &repo_a,
        &[
            "recall",
            "declarative repo funes toml tofu marker",
            "--current-repo",
            "-k",
            "2",
        ],
        &[("STORAGE_EMULATOR_HOST", base_url.as_str())],
    );
    support::assert_success(&recall_ok);
    assert!(
        String::from_utf8_lossy(&recall_ok.stdout).contains("tofu marker"),
        "{}",
        String::from_utf8_lossy(&recall_ok.stdout)
    );

    // 7. Local `config set-repo` always overrides `.funes.toml` — both `config show` and actual `--current-repo`
    // push route to `uri_override` rather than `uri_a`.
    support::assert_success(&funes_cmd(
        &home,
        &["config", "set-repo", "ACME/WIDGET-A", uri_override],
        &[],
    ));
    let show_overridden = run_in(&repo_a, &["config", "show"], &[]);
    support::assert_success(&show_overridden);
    assert!(
        String::from_utf8_lossy(&show_overridden.stdout).contains("overridden"),
        "{}",
        String::from_utf8_lossy(&show_overridden.stdout)
    );
    let push_override = run_in(
        &repo_a,
        &["push", "--current-repo", "--yes"],
        &[
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ],
    );
    support::assert_success(&push_override);
    assert!(
        emu.keys().iter().any(|k| k.starts_with("widget-a-staging/")),
        "local override must route push to widget-a-staging/: {:?}",
        emu.keys()
    );
}

#[cfg(unix)]
#[test]
fn pushed_by_identity_precedence_multi_author_bound_overlay_and_21col_gcs_evolution() {
    let emu = FakeGcs::start("team-bucket");
    let base_url = format!("http://{}", emu.addr);
    let tmp = tempfile::tempdir().unwrap();
    let fake_os_home = tmp.path().join("os-home");
    let empty_global_git = tmp.path().join("empty.gitconfig");
    fs::create_dir_all(&fake_os_home).unwrap();
    fs::write(&empty_global_git, "").unwrap();

    let scanner = clean_test_scanner(tmp.path());
    let scanner_str = scanner.to_str().unwrap();

    let repo_dir = tmp.path().join("repo-a");
    fs::create_dir_all(&repo_dir).unwrap();
    for args in [
        &["init", "-q"][..],
        &["remote", "add", "origin", "https://github.com/acme/service-a.git"][..],
    ] {
        assert!(Command::new("git")
            .args(["-C", repo_dir.to_str().unwrap()])
            .args(args)
            .status()
            .unwrap()
            .success());
    }

    let run_hermetic = |funes_home: &Path, cwd: &Path, git_global: &Path, args: &[&str], extra_env: &[(&str, &str)]| {
        let mut envs = vec![
            ("HOME", fake_os_home.to_str().unwrap()),
            ("USERPROFILE", fake_os_home.to_str().unwrap()),
            ("GIT_CONFIG_NOSYSTEM", "1"),
            ("GIT_CONFIG_GLOBAL", git_global.to_str().unwrap()),
            ("STORAGE_EMULATOR_HOST", base_url.as_str()),
            ("FUNES_TRUFFLEHOG", scanner_str),
        ];
        envs.extend_from_slice(extra_env);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_funes"));
        cmd.current_dir(cwd)
            .args(args)
            .env("FUNES_HOME", funes_home)
            .env("HF_HOME", support::hf_home())
            .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
            .env("FUNES_NO_TELEMETRY", "1")
            .env_remove("FUNES_AUTHOR")
            .env_remove("HTTP_PROXY")
            .env_remove("HTTPS_PROXY")
            .env_remove("ALL_PROXY")
            .env_remove("http_proxy")
            .env_remove("https_proxy")
            .env_remove("all_proxy")
            .env_remove("GOOGLE_APPLICATION_CREDENTIALS")
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost");
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    };

    let alice_home = tmp.path().join("alice-funes");
    let uri = "gs://team-bucket/service-a";
    support::assert_success(&run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["config", "set-repo", "acme/service-a", uri],
        &[],
    ));

    // Seed session `shared-s1` (turns 0 and 1) on Alice's host.
    let alice_turns = tmp.path().join("alice-turns");
    fs::create_dir_all(&alice_turns).unwrap();
    fs::write(
        alice_turns.join("s1.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"shared-s1\",\"cwd\":{},\"turn_uuid\":\"t0\",\"seq\":0,\"ts\":\"2026-12-28T10:00:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"handover architecture token alpha\"}}]}}\n\
             {{\"format\":1,\"session_id\":\"shared-s1\",\"cwd\":{},\"turn_uuid\":\"t1\",\"seq\":1,\"ts\":\"2026-12-28T10:01:00Z\",\"role\":\"assistant\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"implemented stage one checkpoint\"}}]}}\n",
            serde_json::to_string(repo_dir.to_str().unwrap()).unwrap(),
            serde_json::to_string(repo_dir.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["index", alice_turns.to_str().unwrap(), "--yes"],
        &[],
    ));

    // 1. With no FUNES_AUTHOR, no [identity].author, and no git user.email, `config get-author` and
    //    repo-scoped `push --current-repo` MUST fail closed with actionable guidance!
    let get_missing = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["config", "get-author"],
        &[],
    );
    assert!(!get_missing.status.success());

    let push_no_author = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["push", "--current-repo", "--yes"],
        &[],
    );
    assert!(
        !push_no_author.status.success(),
        "repo push without author must fail closed"
    );
    let no_author_err = String::from_utf8_lossy(&push_no_author.stderr);
    for expected in [
        "FUNES_AUTHOR",
        "funes config set-author",
        "git config user.email",
        "--allow-anonymous",
    ] {
        assert!(
            no_author_err.contains(expected),
            "missing {expected} in: {no_author_err}"
        );
    }

    // Invalid git user.email ("Alice <alice@example.com>") is NOT accepted as pushed_by and still fails closed.
    let bad_git = tmp.path().join("bad.gitconfig");
    fs::write(&bad_git, "[user]\n\temail = Alice <alice@example.com>\n").unwrap();
    let push_bad_git = run_hermetic(
        &alice_home,
        &repo_dir,
        &bad_git,
        &["push", "--current-repo", "--yes"],
        &[],
    );
    assert!(!push_bad_git.status.success());

    // Invalid FUNES_AUTHOR (empty or Display Name <email>) fails closed even if config/git has a valid author!
    let global_git = tmp.path().join("global.gitconfig");
    fs::write(&global_git, "[user]\n\temail = global@example.com\n").unwrap();
    for bad_env in ["", "   ", "Alice <alice@example.com>"] {
        let bad_out = run_hermetic(
            &alice_home,
            &repo_dir,
            &global_git,
            &["push", "--current-repo", "--yes"],
            &[("FUNES_AUTHOR", bad_env)],
        );
        assert!(!bad_out.status.success(), "FUNES_AUTHOR={bad_env:?} must fail closed");
        assert!(
            String::from_utf8_lossy(&bad_out.stderr).contains("FUNES_AUTHOR"),
            "{}",
            String::from_utf8_lossy(&bad_out.stderr)
        );
    }

    // 2. Verify full precedence chain via `config get-author`:
    //    global git -> repo-local git -> [identity].author -> FUNES_AUTHOR -> clear-author.
    let g1 = run_hermetic(&alice_home, &repo_dir, &global_git, &["config", "get-author"], &[]);
    support::assert_success(&g1);
    assert_eq!(String::from_utf8_lossy(&g1.stdout).trim(), "global@example.com");

    assert!(Command::new("git")
        .args([
            "-C",
            repo_dir.to_str().unwrap(),
            "config",
            "user.email",
            "repo-git@example.com"
        ])
        .status()
        .unwrap()
        .success());
    let g2 = run_hermetic(&alice_home, &repo_dir, &global_git, &["config", "get-author"], &[]);
    support::assert_success(&g2);
    assert_eq!(String::from_utf8_lossy(&g2.stdout).trim(), "repo-git@example.com");

    let bad_set = run_hermetic(
        &alice_home,
        &repo_dir,
        &global_git,
        &["config", "set-author", "Alice <alice@example.com>"],
        &[],
    );
    assert!(!bad_set.status.success());

    support::assert_success(&run_hermetic(
        &alice_home,
        &repo_dir,
        &global_git,
        &["config", "set-author", "alice@example.com"],
        &[],
    ));
    let g3 = run_hermetic(&alice_home, &repo_dir, &global_git, &["config", "get-author"], &[]);
    support::assert_success(&g3);
    assert_eq!(String::from_utf8_lossy(&g3.stdout).trim(), "alice@example.com");

    let g4 = run_hermetic(
        &alice_home,
        &repo_dir,
        &global_git,
        &["config", "get-author"],
        &[("FUNES_AUTHOR", "env-override@example.com")],
    );
    support::assert_success(&g4);
    assert_eq!(String::from_utf8_lossy(&g4.stdout).trim(), "env-override@example.com");

    // 3. Push Alice's turns (`alice@example.com` from [identity].author).
    let p_alice = run_hermetic(
        &alice_home,
        &repo_dir,
        &global_git,
        &["push", "--current-repo", "--yes"],
        &[],
    );
    support::assert_success(&p_alice);

    // Clear [identity].author and remove repo-local user.email to verify `--allow-anonymous` on a second session!
    support::assert_success(&run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["config", "clear-author"],
        &[],
    ));
    assert!(Command::new("git")
        .args(["-C", repo_dir.to_str().unwrap(), "config", "--unset", "user.email"])
        .status()
        .unwrap()
        .success());

    fs::write(
        alice_turns.join("anon.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"anon-s2\",\"cwd\":{},\"turn_uuid\":\"t0\",\"seq\":0,\"ts\":\"2026-12-28T10:05:00Z\",\"role\":\"user\",\"harness\":\"pi\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"anonymous hotfix investigation\"}}]}}\n",
            serde_json::to_string(repo_dir.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["index", alice_turns.to_str().unwrap(), "--yes"],
        &[],
    ));
    let p_anon = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &[
            "push",
            "--current-repo",
            "--sessions",
            "anon-s2",
            "--allow-anonymous",
            "--yes",
        ],
        &[],
    );
    support::assert_success(&p_anon);

    // 4. Bob inherits `shared-s1` at seq=2 and pushes with `FUNES_AUTHOR=bob@example.com`.
    let bob_home = tmp.path().join("bob-funes");
    let bob_turns = tmp.path().join("bob-turns");
    fs::create_dir_all(&bob_turns).unwrap();
    support::assert_success(&run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["config", "set-repo", "acme/service-a", uri],
        &[],
    ));
    fs::write(
        bob_turns.join("s1-cont.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"shared-s1\",\"cwd\":{},\"turn_uuid\":\"t2\",\"seq\":2,\"ts\":\"2026-12-28T10:10:00Z\",\"role\":\"assistant\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"bob completed stage two verification\"}}]}}\n",
            serde_json::to_string(repo_dir.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["index", bob_turns.to_str().unwrap(), "--yes"],
        &[],
    ));
    support::assert_success(&run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["push", "--current-repo", "--yes", "--compact"],
        &[("FUNES_AUTHOR", "bob@example.com")],
    ));

    // 5. Default `funes sessions` stays 100% free of `author=`, while `--show-author` renders
    //    `author=alice@example.com,bob@example.com` (in seq order!) and `author=-` for `anon-s2`.
    let default_sess = run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["sessions", "--current-repo"],
        &[],
    );
    support::assert_success(&default_sess);
    let default_out = String::from_utf8_lossy(&default_sess.stdout);
    assert!(
        !default_out.contains("author="),
        "default sessions must stay byte-stable:\n{default_out}"
    );
    assert!(
        default_out.contains("[2026-12-28T10:00:00Z → 2026-12-28T10:10:00Z] claude acme/service-a 3 turns shared-s1\n"),
        "{default_out}"
    );

    let show_sess = run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["sessions", "--current-repo", "--show-author"],
        &[],
    );
    support::assert_success(&show_sess);
    let show_out = String::from_utf8_lossy(&show_sess.stdout);
    assert!(
        show_out.contains("3 turns shared-s1 author=alice@example.com,bob@example.com\n"),
        "{show_out}"
    );
    assert!(show_out.contains("1 turns anon-s2 author=-\n"), "{show_out}");

    // Case-insensitive `--author` filter on `sessions` and `recall`.
    let bob_only = run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["sessions", "--current-repo", "--author", "BOB@EXAMPLE", "--show-author"],
        &[],
    );
    support::assert_success(&bob_only);
    let bob_only_out = String::from_utf8_lossy(&bob_only.stdout);
    assert!(
        bob_only_out.contains("shared-s1") && !bob_only_out.contains("anon-s2"),
        "{bob_only_out}"
    );

    let rec_alice = run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["recall", "stage", "--current-repo", "--author", "ALICE", "--oneline"],
        &[],
    );
    support::assert_success(&rec_alice);
    let rec_alice_out = String::from_utf8_lossy(&rec_alice.stdout);
    assert!(rec_alice_out.contains("stage one checkpoint"), "{rec_alice_out}");
    assert!(!rec_alice_out.contains("bob completed stage two"), "{rec_alice_out}");
    assert!(!rec_alice_out.contains("anonymous hotfix"), "{rec_alice_out}");

    // 6. Bound-memory overlay (`Target::session_pools`): when Bob adds an unpushed turn seq=3 to
    //    `shared-s1` on a host bound to `uri`, bare `funes sessions --show-author` preserves
    //    `author=alice@example.com,bob@example.com` alongside the updated 4-turn count!
    fs::write(bob_home.join("bound"), format!("{uri}\n")).unwrap();
    fs::write(
        bob_turns.join("s1-local.funes.jsonl"),
        format!(
            "{{\"format\":1,\"session_id\":\"shared-s1\",\"cwd\":{},\"turn_uuid\":\"t3\",\"seq\":3,\"ts\":\"2026-12-28T10:15:00Z\",\"role\":\"user\",\"harness\":\"claude\",\"blocks\":[{{\"block_type\":\"text\",\"text\":\"unpushed local follow-up\"}}]}}\n",
            serde_json::to_string(repo_dir.to_str().unwrap()).unwrap(),
        ),
    )
    .unwrap();
    support::assert_success(&run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["index", bob_turns.to_str().unwrap(), "--yes"],
        &[],
    ));
    let bound_sess = run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &["sessions", "--show-author"],
        &[],
    );
    support::assert_success(&bound_sess);
    let bound_out = String::from_utf8_lossy(&bound_sess.stdout);
    assert!(
        bound_out.contains("2 turns shared-s1 author=alice@example.com,bob@example.com\n"),
        "bound overlay must preserve remote pushed_by:\n{bound_out}"
    );
    fs::remove_file(bob_home.join("bound")).unwrap();

    // 7. `funes export`: local `--author` gives actionable hint; `--current-repo --author` exports
    //    with `extra.pushed_by = "alice@example.com,bob@example.com"`!
    let bad_exp_dir = tmp.path().join("bad-exp");
    let local_exp_err = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["export", bad_exp_dir.to_str().unwrap(), "--author", "alice"],
        &[],
    );
    assert!(!local_exp_err.status.success());
    let exp_err_msg = String::from_utf8_lossy(&local_exp_err.stderr);
    assert!(
        exp_err_msg.contains("--current-repo") && exp_err_msg.contains("--memory"),
        "{exp_err_msg}"
    );

    let remote_exp_dir = tmp.path().join("remote-exp");
    let remote_exp = run_hermetic(
        &bob_home,
        &repo_dir,
        &empty_global_git,
        &[
            "export",
            remote_exp_dir.to_str().unwrap(),
            "--current-repo",
            "--author",
            "alice",
        ],
        &[],
    );
    support::assert_success(&remote_exp);
    assert!(remote_exp_dir.join("shared-s1.json").is_file());
    assert!(!remote_exp_dir.join("anon-s2.json").exists());
    let traj: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(remote_exp_dir.join("shared-s1.json")).unwrap()).unwrap();
    assert_eq!(
        traj["extra"]["pushed_by"].as_str(),
        Some("alice@example.com,bob@example.com")
    );

    // 8. Remote 21-column -> 22-column schema evolution on FakeGcs + subsequent 21-column append!
    let legacy_uri = "gs://team-bucket/legacy-21col";
    let rt = tokio::runtime::Runtime::new().unwrap();
    let gcs_opts = funes::gcs::storage_options(&funes::config::GcsConfig {
        endpoint: Some(base_url.clone()),
        skip_signature: Some(true),
        ..Default::default()
    });
    let legacy_table_uri = funes::memory::dataset::table_uri(legacy_uri);
    rt.block_on(async {
        let t = funes::traces::Turn {
            format: funes::traces::FORMAT_VERSION,
            session_id: "legacy-s0".into(),
            cwd: Some("/work/legacy".into()),
            workdir: "-work-legacy".into(),
            turn_uuid: "lt0".into(),
            parent_uuid: None,
            seq: 0,
            ts: "2026-12-01T00:00:00Z".into(),
            role: "user".into(),
            model: None,
            blocks: vec![funes::traces::Block {
                block_type: "text".into(),
                text: "pre-1.19 twenty-one column remote baseline".into(),
                tool_name: None,
                tool_use_id: None,
                is_error: None,
            }],
            source_path: "/legacy.jsonl".into(),
            harness: "claude".into(),
        };
        let chunks = funes::chunk::chunks_from_turns(&[t], true);
        let vecs = vec![vec![0.1f32; funes::memory::dataset::DIM as usize]; chunks.len()];
        let full_ds_dir = tmp.path().join("seed-21");
        // Build with 21 columns (without `pushed_by`), build FTS index, directly on FakeGcs!
        let local_uri = funes::memory::dataset::table_uri(&full_ds_dir);
        let full_schema = arrow_schema::Schema::new_with_metadata(
            vec![
                arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("session_id", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("workdir", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("turn_uuid", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("parent_uuid", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("seq", arrow_schema::DataType::Int64, true),
                arrow_schema::Field::new("ts", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("role", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("block_type", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("tool_name", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("source_path", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("block_idx", arrow_schema::DataType::Int64, true),
                arrow_schema::Field::new("split_idx", arrow_schema::DataType::Int64, true),
                arrow_schema::Field::new(
                    "vector",
                    arrow_schema::DataType::FixedSizeList(
                        Arc::new(arrow_schema::Field::new("item", arrow_schema::DataType::Float32, true)),
                        funes::memory::dataset::DIM,
                    ),
                    true,
                ),
                arrow_schema::Field::new("harness", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("repo", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("tool_use_id", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("model", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("is_error", arrow_schema::DataType::Boolean, true),
                arrow_schema::Field::new("cwd", arrow_schema::DataType::Utf8, true),
            ],
            HashMap::from([(
                "embedding_model".to_string(),
                funes::memory::dataset::model::ENGLISH.id().to_string(),
            )]),
        );
        let schema_21 = Arc::new(full_schema);
        let s = |v: Option<&str>| -> arrow_array::ArrayRef { Arc::new(arrow_array::StringArray::from(vec![v])) };
        let i = |v: i64| -> arrow_array::ArrayRef { Arc::new(arrow_array::Int64Array::from(vec![v])) };
        let vec_arr = arrow_array::FixedSizeListArray::from_iter_primitive::<arrow_array::types::Float32Type, _, _>(
            vecs.iter()
                .map(|v| Some(v.iter().map(|&x| Some(x)).collect::<Vec<_>>())),
            funes::memory::dataset::DIM,
        );
        let c = &chunks[0];
        let batch_21 = arrow_array::RecordBatch::try_new(
            schema_21.clone(),
            vec![
                s(Some(&c.id)),
                s(Some(&c.text)),
                s(Some(&c.session_id)),
                s(Some(&c.workdir)),
                s(Some(&c.turn_uuid)),
                s(None),
                i(c.seq),
                s(Some(&c.ts)),
                s(Some(&c.role)),
                s(Some(&c.block_type)),
                s(None),
                s(Some(&c.source_path)),
                i(c.block_idx),
                i(c.split_idx),
                Arc::new(vec_arr),
                s(Some(&c.harness)),
                s(Some("acme/service-a")),
                s(None),
                s(None),
                Arc::new(arrow_array::BooleanArray::from(vec![None])),
                s(c.cwd.as_deref()),
            ],
        )
        .unwrap();
        let params = lance::dataset::WriteParams {
            store_params: Some(lance_io::object_store::ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    lance_io::object_store::StorageOptionsAccessor::with_static_options(gcs_opts.clone()),
                )),
                ..Default::default()
            }),
            ..Default::default()
        };
        let _ = local_uri;
        let mut ds = lance::dataset::Dataset::write(
            arrow_array::RecordBatchIterator::new([Ok(batch_21)], schema_21.clone()),
            &legacy_table_uri,
            Some(params),
        )
        .await
        .unwrap();
        funes::memory::dataset::build_indexes(&mut ds, |_| {}).await.unwrap();
        assert_eq!(arrow_schema::Schema::from(ds.schema()).fields().len(), 21);
        assert!(!funes::memory::dataset::has_column(&ds, "pushed_by"));
    });

    // Before 1.19 push: `--show-author` works (`author=-`), while `--author` fails closed!
    let leg_show = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["sessions", "--memory", legacy_uri, "--show-author"],
        &[],
    );
    support::assert_success(&leg_show);
    assert!(String::from_utf8_lossy(&leg_show.stdout).contains("legacy-s0 author=-\n"));

    let leg_fail = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["sessions", "--memory", legacy_uri, "--author", "alice"],
        &[],
    );
    assert!(!leg_fail.status.success());
    assert!(
        String::from_utf8_lossy(&leg_fail.stderr).contains("predates the pushed_by facet"),
        "{}",
        String::from_utf8_lossy(&leg_fail.stderr)
    );

    // Push 1.19.0 session onto the 21-column FakeGcs dataset -> evolves remote to 22 columns!
    let push_evolve = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["push", legacy_uri, "--sessions", "shared-s1", "--yes"],
        &[("FUNES_AUTHOR", "carol@example.com")],
    );
    support::assert_success(&push_evolve);

    // Simulate an older 1.17.0 teammate appending a 21-column batch AFTER the 22-column evolution!
    rt.block_on(async {
        let mut ds = funes::memory::dataset::open(&legacy_table_uri, gcs_opts.clone())
            .await
            .unwrap();
        assert!(funes::memory::dataset::has_column(&ds, "pushed_by"));
        let full_schema = arrow_schema::Schema::from(ds.schema());
        let fields_21: Vec<arrow_schema::Field> = full_schema.fields()[..21].iter().map(|f| (**f).clone()).collect();
        let schema_21 = Arc::new(arrow_schema::Schema::new_with_metadata(
            fields_21,
            full_schema.metadata().clone(),
        ));
        let s = |v: Option<&str>| -> arrow_array::ArrayRef { Arc::new(arrow_array::StringArray::from(vec![v])) };
        let i = |v: i64| -> arrow_array::ArrayRef { Arc::new(arrow_array::Int64Array::from(vec![v])) };
        let vec_arr = arrow_array::FixedSizeListArray::from_iter_primitive::<arrow_array::types::Float32Type, _, _>(
            std::iter::once(Some(vec![Some(0.2f32); funes::memory::dataset::DIM as usize])),
            funes::memory::dataset::DIM,
        );
        let batch_21 = arrow_array::RecordBatch::try_new(
            schema_21.clone(),
            vec![
                s(Some("old-client-row-1")),
                s(Some("older 1.17 teammate append after migration")),
                s(Some("legacy-s1")),
                s(Some("-work-legacy")),
                s(Some("lt1")),
                s(None),
                i(0),
                s(Some("2026-12-29T00:00:00Z")),
                s(Some("user")),
                s(Some("text")),
                s(None),
                s(Some("/legacy2.jsonl")),
                i(0),
                i(0),
                Arc::new(vec_arr),
                s(Some("pi")),
                s(Some("acme/service-a")),
                s(None),
                s(None),
                Arc::new(arrow_array::BooleanArray::from(vec![None])),
                s(Some("/work/legacy")),
            ],
        )
        .unwrap();
        ds.append(arrow_array::RecordBatchIterator::new([Ok(batch_21)], schema_21), None)
            .await
            .unwrap();
    });

    // Compact + read evolved dataset containing 21-col baseline + 22-col carol push + 21-col append!
    support::assert_success(&run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["compact", legacy_uri],
        &[],
    ));
    let evolved_list = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["sessions", "--memory", legacy_uri, "--show-author"],
        &[],
    );
    support::assert_success(&evolved_list);
    let evolved_out = String::from_utf8_lossy(&evolved_list.stdout);
    assert!(evolved_out.contains("legacy-s0 author=-\n"), "{evolved_out}");
    assert!(
        evolved_out.contains("shared-s1 author=carol@example.com\n"),
        "{evolved_out}"
    );
    assert!(evolved_out.contains("legacy-s1 author=-\n"), "{evolved_out}");

    let carol_only = run_hermetic(
        &alice_home,
        &repo_dir,
        &empty_global_git,
        &["sessions", "--memory", legacy_uri, "--author", "carol"],
        &[],
    );
    support::assert_success(&carol_only);
    let carol_out = String::from_utf8_lossy(&carol_only.stdout);
    assert!(
        carol_out.contains("shared-s1") && !carol_out.contains("legacy-s0") && !carol_out.contains("legacy-s1"),
        "{carol_out}"
    );
}
