//! Signals and settings of `hark serve`, checked on the real binary with no model and a fake `ffmpeg`.

#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

mod support;
use support::*;

/// A daemon dir with a fake `base` file and an empty home, so nothing of the user's is read.
fn seeded(tag: &str) -> PathBuf {
    let dir = scratch(tag);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    std::fs::create_dir_all(dir.join("home")).unwrap();
    std::fs::write(dir.join("models").join("ggml-base.bin"), b"fake weights").unwrap();
    dir
}

fn start_seeded(dir: PathBuf, server: &str, extra: &str, path: Option<String>) -> Daemon {
    let port = free_port();
    let cfg = config_text(&dir, &format!("127.0.0.1:{port}"), server, extra, "[]");
    let mut env = vec![("HOME", dir.join("home").display().to_string())];
    env.extend(path.map(|p| ("PATH", p)));
    start_in(dir, port, &cfg, &env)
}

#[test]
fn sighup_reloads_the_vocabulary_from_the_config_file() {
    let mut d = start_seeded(seeded("sighup"), "", "[engine]\npreload = false\n", None);
    let ask = |d: &Daemon| {
        let (ctype, body) = multipart(&[("model", "tiny"), ("x_vocabulary", "added")], b"x");
        finish(
            agent()
                .post(&d.url("/v1/audio/transcriptions"))
                .set("Content-Type", &ctype)
                .send_bytes(&body),
        )
    };
    let before = ask(&d);
    assert_eq!(before.status, 400, "{}", before.body);
    assert_eq!(
        before.json()["error"]["message"],
        "vocabulary profile `added` does not exist"
    );

    let config = d.dir.join("config.toml");
    let mut text = std::fs::read_to_string(&config).unwrap();
    text.push_str("[vocabulary.added]\nterms = [\"Ghidra\"]\nwspr_config = \"\"\n");
    std::fs::write(&config, text).unwrap();
    // SAFETY: signalling the child this test spawned.
    unsafe { libc::kill(d.child.id() as i32, libc::SIGHUP) };

    let end = Instant::now() + Duration::from_secs(20);
    loop {
        assert!(d.alive(), "SIGHUP ended the daemon:\n{}", d.log());
        let r = ask(&d);
        // The profile now resolves, so the request gets as far as the missing model.
        if r.status == 404 {
            assert_eq!(r.json()["error"]["code"], "model_not_found", "{}", r.body);
            break;
        }
        assert!(
            Instant::now() < end,
            "never reloaded: {}\n{}",
            r.body,
            d.log()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The preload runs before the daemon answers, so its trace is in the log once /health does.
#[test]
fn preload_false_loads_nothing_at_start() {
    for preload in [false, true] {
        let extra =
            format!("[engine]\ndefault_model = \"base\"\ndevice = \"cpu\"\npreload = {preload}\n");
        let d = start_seeded(seeded(&format!("preload-{preload}")), "", &extra, None);
        // The weights are fake, so an attempt to load them is logged as a failure.
        assert_eq!(
            d.log().contains("preload failed"),
            preload,
            "preload = {preload}:\n{}",
            d.log()
        );
        let status = d.get("/hark/v1/status").json();
        assert_eq!(status["models"], serde_json::json!([]), "{status}");
    }
}

#[test]
fn the_log_file_is_created_for_its_owner_only() {
    // SAFETY: only sets this test process's file creation mask, which the daemon inherits.
    unsafe { libc::umask(0o022) };
    let dir = seeded("logfile");
    let log_file = dir.join("hark.log");
    let server = format!("log_file = \"{}\"", log_file.display());
    let _d = start_seeded(dir, &server, "[engine]\npreload = false\n", None);
    let mode = std::fs::metadata(&log_file).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600, "mode {mode:o}");
    let written = std::fs::read_to_string(&log_file).unwrap();
    assert!(written.contains("vocabulary profile loaded"), "{written}");
}

/// A committed script: one written here could fail to run with "Text file busy".
const FFMPEG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fake-failing-ffmpeg.sh"
);

/// A daemon whose `ffmpeg` is the fake one.
fn with_fake_ffmpeg(tag: &str, server: &str) -> Daemon {
    let dir = seeded(tag);
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::os::unix::fs::symlink(FFMPEG, bin.join("ffmpeg")).unwrap();
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    start_seeded(dir, server, "[engine]\npreload = false\n", Some(path))
}

fn decode_error(d: &Daemon, upload: &[u8]) -> String {
    let r = d.transcribe(upload, "base");
    assert_eq!(r.status, 400, "{}\n{}", r.body, d.log());
    assert_eq!(r.json()["error"]["code"], "invalid_audio", "{}", r.body);
    r.json()["error"]["message"].as_str().unwrap().to_string()
}

#[test]
fn the_server_ffmpeg_timeout_applies_to_the_sync_route() {
    let d = with_fake_ffmpeg("ffmpeg-timeout", "ffmpeg_timeout_secs = 1");
    assert_eq!(
        decode_error(&d, b"slow"),
        "could not decode audio: ffmpeg did not finish within 1 s"
    );
}

#[test]
fn a_decoder_message_reaches_the_client_without_its_path() {
    let d = with_fake_ffmpeg("ffmpeg-path", "");
    assert_eq!(
        decode_error(&d, b"other"),
        "could not decode audio: ffmpeg could not decode the file: cannot open <path> bad magic"
    );
}
