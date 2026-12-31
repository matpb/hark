//! The client commands of the real binary against a stub server that records each request, and the exit code
//! of `hark doctor` with fake system tools.

#![cfg(unix)]

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

mod support;
use support::{scratch, test_models_dir};

struct Request {
    /// `METHOD /path?query`.
    line: String,
    content_type: String,
    body: String,
}

/// The stub's answer to each request line the tests expect; anything else is a 404 envelope.
fn reply(line: &str) -> (u16, &'static str) {
    const JOB: &str = r#"{"id":"job_1","status":"queued","error":null}"#;
    const PULLED: &str = r#"{"status":"installed"}"#;
    match line {
        "POST /v1/audio/transcriptions" => (200, "hello"),
        "POST /hark/v1/models/pull" => (200, PULLED),
        "POST /hark/v1/jobs" | "GET /hark/v1/jobs/job_1" => (200, JOB),
        "GET /hark/v1/jobs" | "GET /hark/v1/jobs?status=queued" => (
            200,
            r#"{"data":[{"id":"job_1","status":"queued","progress":0.5,"created_at":"2026-01-01T00:00:00Z"}]}"#,
        ),
        "GET /hark/v1/jobs/job_1/result" => (200, "hello world"),
        "GET /hark/v1/jobs/job_1/result?response_format=srt" => (200, "1\nsrt\n"),
        "DELETE /hark/v1/jobs/job_1" => (200, r#"{"id":"job_1","deleted":true}"#),
        "DELETE /hark/v1/jobs/job_2" => (200, r#"{"id":"job_2","status":"cancelled"}"#),
        _ => (404, r#"{"error":{"message":"no such job"}}"#),
    }
}

fn read_request(stream: &mut std::net::TcpStream) -> std::io::Result<Request> {
    let mut reader = BufReader::new(stream);
    let mut first = String::new();
    reader.read_line(&mut first)?;
    let line = first.rsplit_once(' ').map_or("", |(l, _)| l).to_string();
    let (mut content_type, mut length) = (String::new(), 0);
    loop {
        let mut header = String::new();
        reader.read_line(&mut header)?;
        let Some((name, value)) = header.trim_end().split_once(':') else {
            break;
        };
        match name.to_ascii_lowercase().as_str() {
            "content-type" => content_type = value.trim().to_string(),
            "content-length" => length = value.trim().parse().unwrap_or(0),
            _ => {}
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body)?;
    Ok(Request {
        line,
        content_type,
        body: String::from_utf8_lossy(&body).into_owned(),
    })
}

/// A home with a config pointing the CLI at a stub server that is already listening.
struct Rig {
    dir: PathBuf,
    seen: Arc<Mutex<Vec<Request>>>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Rig {
    fn new(tag: &str, extra: &str) -> Rig {
        let dir = std::fs::canonicalize(scratch(tag)).unwrap();
        std::fs::create_dir_all(dir.join("root")).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let config = format!(
            "[server]\nlisten = \"{addr}\"\n[jobs]\ndir = \"{d}/jobs\"\npath_roots = [\"{d}/root\"]\n\
             [models]\ndir = \"{d}/models\"\nextra_dirs = []\n{extra}",
            addr = listener.local_addr().unwrap(),
            d = dir.display(),
        );
        std::fs::write(dir.join("config.toml"), config).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let Ok(request) = read_request(&mut stream) else {
                    continue;
                };
                let (code, body) = reply(&request.line);
                log.lock().unwrap().push(request);
                let _ = write!(
                    stream,
                    "HTTP/1.1 {code} Stub\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        Rig { dir, seen }
    }

    fn file(&self, name: &str) -> String {
        let path = self.dir.join(name);
        std::fs::write(&path, b"AUDIO").unwrap();
        path.display().to_string()
    }

    /// Exit code, stdout and stderr of `hark <args> --config <this rig's>`.
    fn hark(&self, args: &[&str]) -> (Option<i32>, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_hark"))
            .args(args)
            .arg("--config")
            .arg(self.dir.join("config.toml"))
            .env("HOME", &self.dir)
            .env_remove("RUST_LOG")
            .env("NO_COLOR", "1")
            .output()
            .expect("run hark");
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    /// Runs a command that must succeed with exactly one request; returns that request and stdout.
    fn one(&self, args: &[&str]) -> (Request, String) {
        let (code, stdout, stderr) = self.hark(args);
        assert_eq!(code, Some(0), "{args:?}: {stdout}{stderr}");
        let mut seen = self.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "{args:?}");
        (seen.remove(0), stdout)
    }
}

#[test]
fn transcribe_priority_batch_reaches_the_server_as_x_priority() {
    let rig = Rig::new("cli-priority", "");
    let audio = rig.file("a.wav");
    let (request, stdout) = rig.one(&["transcribe", &audio, "--priority", "batch"]);
    assert_eq!(request.line, "POST /v1/audio/transcriptions");
    assert!(
        request
            .body
            .contains("name=\"x_priority\"\r\n\r\nbatch\r\n"),
        "{}",
        request.body
    );
    assert_eq!(stdout, "hello\n");
    let (request, _) = rig.one(&["transcribe", &audio]);
    assert!(!request.body.contains("x_priority"), "{}", request.body);
}

#[test]
fn transcribe_local_without_a_model_says_how_to_get_one() {
    let rig = Rig::new("cli-local", "");
    let audio = rig.file("a.wav");
    let (code, stdout, stderr) = rig.hark(&["transcribe", &audio, "--local"]);
    assert_eq!((code, stdout.as_str()), (Some(1), ""), "{stderr}");
    assert_eq!(
        stderr,
        "Error: The model `large-v3-turbo` is not installed; run `hark models pull large-v3-turbo`\n"
    );
    assert!(rig.seen.lock().unwrap().is_empty(), "the daemon was asked");
}

#[test]
fn models_pull_defaults_pulls_the_default_model_and_the_vad_model() {
    let rig = Rig::new("cli-defaults", "[engine]\ndefault_model = \"base\"\n");
    let (code, stdout, stderr) = rig.hark(&["models", "pull", "--defaults"]);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(
        stdout,
        "base: downloaded and verified\nsilero-v5.1.2: downloaded and verified\n"
    );
    let asked: Vec<(String, Value)> = rig
        .seen
        .lock()
        .unwrap()
        .iter()
        .map(|r| (r.line.clone(), serde_json::from_str(&r.body).unwrap()))
        .collect();
    let pull = "POST /hark/v1/models/pull".to_string();
    assert_eq!(
        asked,
        [
            (pull.clone(), json!({"id": "base"})),
            (pull, json!({"id": "silero-v5.1.2"})),
        ]
    );
}

#[test]
fn jobs_submit_sends_a_path_under_a_root_and_uploads_one_outside() {
    let rig = Rig::new("cli-submit", "");
    let inside = rig.file("root/a.wav");
    let (request, stdout) = rig.one(&[
        "jobs",
        "submit",
        &inside,
        "--model",
        "base",
        "--language",
        "en",
        "--format",
        "srt",
        "--vocabulary",
        "none",
        "--keyword",
        "Ghidra",
    ]);
    assert_eq!(request.line, "POST /hark/v1/jobs");
    assert_eq!(request.content_type, "application/json");
    assert_eq!(
        serde_json::from_str::<Value>(&request.body).unwrap(),
        json!({"path": inside, "model": "base", "language": "en", "response_format": "srt",
               "x_vocabulary": "none", "keywords": ["Ghidra"]})
    );
    assert_eq!(stdout, "id: job_1\nstatus: queued\n");

    let outside = rig.file("b.wav");
    let (request, _) = rig.one(&["jobs", "submit", &outside, "--keyword", "Ghidra"]);
    assert_eq!(request.line, "POST /hark/v1/jobs");
    assert!(
        request.content_type.starts_with("multipart/form-data;"),
        "{}",
        request.content_type
    );
    for part in [
        "name=\"model\"\r\n\r\nlarge-v3-turbo\r\n",
        "name=\"keywords[]\"\r\n\r\nGhidra\r\n",
        "name=\"file\"; filename=\"b.wav\"\r\nContent-Type: application/octet-stream\r\n\r\nAUDIO\r\n",
    ] {
        assert!(request.body.contains(part), "{part:?}: {}", request.body);
    }
}

#[test]
fn jobs_list_get_result_and_cancel_each_call_their_route() {
    let rig = Rig::new("cli-jobs", "");
    let listed = "job_1  queued      50.0%  2026-01-01T00:00:00Z\n";
    let job = "id: job_1\nstatus: queued\n";
    for (args, line, printed) in [
        (vec!["list"], "GET /hark/v1/jobs", listed),
        (
            vec!["list", "--status", "queued"],
            "GET /hark/v1/jobs?status=queued",
            listed,
        ),
        (vec!["get", "job_1"], "GET /hark/v1/jobs/job_1", job),
        (
            vec!["result", "job_1"],
            "GET /hark/v1/jobs/job_1/result",
            "hello world\n",
        ),
        (
            vec!["result", "job_1", "--format", "srt"],
            "GET /hark/v1/jobs/job_1/result?response_format=srt",
            "1\nsrt\n",
        ),
        (
            vec!["cancel", "job_1"],
            "DELETE /hark/v1/jobs/job_1",
            "deleted job_1\n",
        ),
        (
            vec!["cancel", "job_2"],
            "DELETE /hark/v1/jobs/job_2",
            "id: job_2\nstatus: cancelled\n",
        ),
    ] {
        let args = [vec!["jobs"], args].concat();
        let (request, stdout) = rig.one(&args);
        assert_eq!(request.line, line, "{args:?}");
        assert_eq!(stdout, printed, "{args:?}");
    }
    let (code, stdout, stderr) = rig.hark(&["jobs", "get", "job_9"]);
    assert_eq!((code, stdout.as_str()), (Some(1), ""), "{stderr}");
    assert_eq!(stderr, "Error: no such job (HTTP 404)\n");
}

/// Runs `hark doctor` on the CPU, with fake `ffmpeg`, `nvidia-smi` and `systemctl` and no Vulkan driver.
/// Returns the exit code and the FAIL lines.
fn doctor(tag: &str, extra_dirs: &[PathBuf]) -> (Option<i32>, Vec<String>) {
    let home = scratch(tag);
    let bin = home.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    // Links to a committed script: one written here could fail to run with "Text file busy".
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/fake-doctor-tool.sh"
    );
    for tool in ["ffmpeg", "nvidia-smi", "systemctl"] {
        std::os::unix::fs::symlink(fixture, bin.join(tool)).unwrap();
    }
    let config = format!(
        "[server]\nlisten = \"127.0.0.1:0\"\n[engine]\ndevice = \"cpu\"\n[models]\ndir = \"{d}/models\"\n\
         extra_dirs = {extra_dirs:?}\n",
        d = home.display()
    );
    std::fs::write(home.join("config.toml"), config).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_hark"))
        .args(["doctor", "--config"])
        .arg(home.join("config.toml"))
        .env("HOME", &home)
        .env(
            "PATH",
            format!("{}:{}", bin.display(), std::env::var("PATH").unwrap()),
        )
        .env("VK_DRIVER_FILES", "/nonexistent")
        .env("VK_ICD_FILENAMES", "/nonexistent")
        .env_remove("RUST_LOG")
        .output()
        .expect("run hark");
    let _ = std::fs::remove_dir_all(&home);
    let fails = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.starts_with("FAIL"))
        .map(String::from)
        .collect();
    (out.status.code(), fails)
}

#[test]
fn doctor_exits_1_on_a_fail() {
    let (code, fails) = doctor("cli-doctor-fail", &[]);
    assert_eq!(
        fails,
        [
            "FAIL  default model: large-v3-turbo (ggml-large-v3-turbo.bin) is not installed; run hark models pull large-v3-turbo"
        ]
    );
    assert_eq!(code, Some(1));
}

#[test]
#[ignore = "needs the large-v3-turbo weights, which doctor hashes against their pin"]
fn doctor_exits_0_without_a_fail() {
    let models = hark::config::expand_tilde(&test_models_dir());
    let (code, fails) = doctor("cli-doctor-ok", &[models]);
    assert_eq!(fails, Vec::<String>::new());
    assert_eq!(code, Some(0));
}
