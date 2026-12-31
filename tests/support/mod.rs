//! Shared helpers for the daemon-level tests: start the real `hark` binary and talk to it over HTTP.
#![allow(dead_code)]

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

/// Read-only model directory as a TOML array: `HARK_TEST_MODELS_DIR`, else `~/.config/Wspr/models`.
pub fn models_extra_dirs() -> String {
    let dir = test_models_dir();
    format!("[{:?}]", dir)
}

pub fn test_models_dir() -> String {
    std::env::var("HARK_TEST_MODELS_DIR").unwrap_or_else(|_| "~/.config/Wspr/models".to_string())
}

/// A port that was free a moment ago; another process can take it before the daemon binds it.
pub fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

pub fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("hark-failure-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Fails with the reason when the fake speaker helper has no `python3` to run it.
pub fn require_python3() {
    let run = Command::new("python3").arg("--version").output();
    assert!(
        run.is_ok_and(|o| o.status.success()),
        "this test needs python3 on PATH: the fake speaker-helper is a python script"
    );
}

/// Makes `helper` (a `.sh` path) a link to a committed script that starts the fake speaker helper with `env`.
/// A script written by the test itself could fail to run with "Text file busy".
#[cfg(unix)]
pub fn link_speaker_helper(helper: &Path, env: &[(&str, String)]) {
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let mut data = format!("FAKE_HELPER='{fixtures}/fake-speaker-helper.py'\n");
    for (k, v) in env {
        data.push_str(&format!("export {k}='{v}'\n"));
    }
    std::fs::write(helper.with_extension("env"), data).unwrap();
    std::os::unix::fs::symlink(format!("{fixtures}/fake-speaker-env.sh"), helper).unwrap();
}

pub struct Daemon {
    pub child: Child,
    pub port: u16,
    pub dir: PathBuf,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub struct Reply {
    pub status: u16,
    pub body: String,
}

impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }
}

pub fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(120))
        .build()
}

pub fn finish(res: Result<ureq::Response, ureq::Error>) -> Reply {
    match res {
        Ok(r) => Reply {
            status: r.status(),
            body: r.into_string().unwrap_or_default(),
        },
        Err(ureq::Error::Status(code, r)) => Reply {
            status: code,
            body: r.into_string().unwrap_or_default(),
        },
        Err(e) => panic!("transport error: {e}"),
    }
}

pub fn multipart(fields: &[(&str, &str)], file: &[u8]) -> (String, Vec<u8>) {
    let boundary = "failure-test-boundary";
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.bin\"\r\nContent-Type: application/octet-stream\r\n\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

impl Daemon {
    pub fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    pub fn get(&self, path: &str) -> Reply {
        finish(agent().get(&self.url(path)).call())
    }

    pub fn get_with(&self, path: &str, header: &str, value: &str) -> Reply {
        finish(agent().get(&self.url(path)).set(header, value).call())
    }

    pub fn transcribe(&self, file: &[u8], model: &str) -> Reply {
        let (ctype, body) = multipart(&[("model", model), ("language", "en")], file);
        finish(
            agent()
                .post(&self.url("/v1/audio/transcriptions"))
                .set("Content-Type", &ctype)
                .send_bytes(&body),
        )
    }

    /// The daemon's stdout and stderr, then `hark.log` for a daemon configured to log there.
    pub fn log(&self) -> String {
        let read = |name| std::fs::read_to_string(self.dir.join(name)).unwrap_or_default();
        read("daemon.log") + &read("hark.log")
    }

    pub fn alive(&mut self) -> bool {
        self.child.try_wait().unwrap().is_none()
    }
}

/// Config text for a daemon under `dir`. `server_extra` lands inside `[server]`, `extra` is
/// appended verbatim, `extra_dirs` is the TOML array of read-only model directories.
/// Paths are TOML literal strings, so Windows separators need no escaping.
pub fn config_text(
    dir: &Path,
    listen: &str,
    server_extra: &str,
    extra: &str,
    extra_dirs: &str,
) -> String {
    format!(
        "[server]\nlisten = \"{listen}\"\n{server_extra}\n[jobs]\ndir = '{d}/jobs'\n[models]\ndir = '{d}/models'\nextra_dirs = {extra_dirs}\n{extra}\n",
        d = dir.display()
    )
}

pub fn spawn(dir: &Path, config: &str, env: &[(&str, String)]) -> Child {
    std::fs::write(dir.join("config.toml"), config).unwrap();
    let log = std::fs::File::create(dir.join("daemon.log")).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_hark"));
    cmd.args(["serve", "--config"])
        .arg(dir.join("config.toml"))
        .stdout(Stdio::from(log.try_clone().unwrap()))
        .stderr(Stdio::from(log))
        .env_remove("RUST_LOG")
        .env("NO_COLOR", "1");
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.spawn().expect("spawn hark")
}

/// Starts a daemon and waits for `/health` to answer.
pub fn start(tag: &str, extra: &str, env: &[(&str, String)]) -> Daemon {
    start_with(tag, "", extra, "[]", env)
}

/// Like `start`, with the test model folder readable so `base` resolves to real weights.
pub fn start_with_models(tag: &str, extra: &str, env: &[(&str, String)]) -> Daemon {
    start_with(tag, "", extra, &models_extra_dirs(), env)
}

pub fn start_with(
    tag: &str,
    server_extra: &str,
    extra: &str,
    extra_dirs: &str,
    env: &[(&str, String)],
) -> Daemon {
    let dir = scratch(tag);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let port = free_port();
    let cfg = config_text(
        &dir,
        &format!("127.0.0.1:{port}"),
        server_extra,
        extra,
        extra_dirs,
    );
    start_in(dir, port, &cfg, env)
}

/// Starts a daemon in a prepared `dir` on the `port` named in `config` and waits for /health.
pub fn start_in(dir: PathBuf, port: u16, config: &str, env: &[(&str, String)]) -> Daemon {
    wait_ready(dir, port, config, env, |d| {
        agent()
            .get(&d.url("/health"))
            .call()
            .is_ok_and(|r| r.status() == 200)
    })
}

/// Like `start_in`, but returns once the daemon holds its port, without waiting for a preload.
pub fn spawn_bound(dir: PathBuf, port: u16, config: &str, env: &[(&str, String)]) -> Daemon {
    wait_ready(dir, port, config, env, |_| true)
}

/// Spawns the daemon until it holds a port and `ready` answers true; a port that another process
/// took is replaced by a new one, so callers read the port from the result.
fn wait_ready(
    dir: PathBuf,
    port: u16,
    config: &str,
    env: &[(&str, String)],
    ready: impl Fn(&Daemon) -> bool,
) -> Daemon {
    let mut config = config.to_string();
    let child = spawn(&dir, &config, env);
    let mut d = Daemon { child, port, dir };
    let mut attempts = 1;
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        if !d.alive() {
            let log = d.log();
            assert!(
                attempts < 5 && log.contains("is already in use"),
                "daemon exited early:\n{log}"
            );
            attempts += 1;
            let port = free_port();
            config = config.replace(&format!(":{}\"", d.port), &format!(":{port}\""));
            d.port = port;
            d.child = spawn(&d.dir, &config, env);
        } else if d.log().contains("vocabulary profile loaded") && ready(&d) {
            // That line follows the bind, so what answers on the port is this child.
            return d;
        }
        assert!(Instant::now() < deadline, "daemon not ready:\n{}", d.log());
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Runs a daemon that must refuse to start; returns its exit status and output.
pub fn start_refused(tag: &str, listen: &str, server_extra: &str) -> (bool, String) {
    let dir = scratch(tag);
    let mut child = spawn(
        &dir,
        &config_text(&dir, listen, server_extra, "", "[]"),
        &[],
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break Some(s);
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let mut log = String::new();
    std::fs::File::open(dir.join("daemon.log"))
        .unwrap()
        .read_to_string(&mut log)
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    (status.is_some_and(|s| !s.success()), log)
}
