//! A job that fails while the daemon is stopping is resumed. A fake `ffmpeg` on PATH plays the decoder.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use hark::config::Config;
use hark::engine::{DecodeOptions, EngineError, ModelRef, Transcriber};
use hark::jobs::{JobManager, JobOptions, JobRecord, Source, Status, new_job_id};
use hark::models::Registry;
use hark::pipeline::{Segment, Transcription};

/// A committed script: one written here could fail to run with "Text file busy".
const FFMPEG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fake-restart-ffmpeg.sh"
);

/// Puts the fake on PATH once, before any test of this binary starts a process.
fn fake_ffmpeg() {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fake-ffmpeg");
        std::fs::create_dir_all(&dir).unwrap();
        // Renamed into place: another run of this binary may be using the link.
        let staged = dir.join(format!("ffmpeg.{}", std::process::id()));
        let _ = std::fs::remove_file(&staged);
        std::os::unix::fs::symlink(FFMPEG, &staged).unwrap();
        std::fs::rename(&staged, dir.join("ffmpeg")).unwrap();
        let path = std::env::var_os("PATH").unwrap_or_default();
        let paths = std::iter::once(dir.clone()).chain(std::env::split_paths(&path));
        let joined = std::env::join_paths(paths).unwrap();
        // SAFETY: every test waits on this cell before it touches the environment or spawns.
        unsafe { std::env::set_var("PATH", joined) };
        dir
    });
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Answers one segment; with `hold` set the call waits for `release` and then fails.
#[derive(Default)]
struct Eng {
    hold: bool,
    entered: AtomicBool,
    release: AtomicBool,
}

impl Transcriber for Eng {
    fn transcribe(
        &self,
        _: &ModelRef,
        _: &[f32],
        _: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        if self.hold {
            self.entered.store(true, Ordering::SeqCst);
            wait_until("the release", || self.release.load(Ordering::SeqCst));
            return Err(EngineError::Run("the helper was killed".into()));
        }
        Ok(Transcription {
            segments: vec![Segment {
                id: 0,
                seek_cs: 0,
                start: 0.0,
                end: 1.0,
                text: " done".into(),
                tokens: vec![1],
                avg_logprob: -0.1,
                no_speech_prob: 0.0,
                words: Vec::new(),
            }],
            ..Default::default()
        })
    }
}

struct Rig {
    base: PathBuf,
    cfg: Arc<Config>,
    registry: Arc<Registry>,
}

impl Rig {
    fn new(tag: &str) -> Rig {
        fake_ffmpeg();
        let base =
            std::env::temp_dir().join(format!("hark-job-restart-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let models = base.join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("ggml-base.bin"), b"fake").unwrap();
        let mut cfg = Config::default();
        cfg.jobs.dir = base.join("jobs").display().to_string();
        Rig {
            base,
            cfg: Arc::new(cfg),
            registry: Arc::new(Registry::new(vec![models], Default::default())),
        }
    }

    /// Opens and starts a manager; a child forked by another test may hold the store lock briefly.
    fn start(&self, engine: Arc<Eng>) -> Arc<JobManager> {
        let mut opened = None;
        wait_until("the jobs directory", || {
            match JobManager::open(self.cfg.clone(), self.registry.clone(), engine.clone()) {
                Ok(m) => opened = Some(m),
                Err(e) => assert_eq!(e.kind(), std::io::ErrorKind::WouldBlock, "{e}"),
            }
            opened.is_some()
        });
        let m = opened.unwrap();
        m.start();
        m
    }

    fn submit(&self, m: &JobManager, upload: &str) -> String {
        let id = new_job_id().unwrap();
        let file = m.stage_upload(&id, upload.as_bytes()).unwrap();
        let options = JobOptions {
            model: "base".into(),
            language: None,
            prompt: None,
            vocabulary: Vec::new(),
            keywords: Vec::new(),
            corrections: Vec::new(),
            temperature: 0.0,
            vad: None,
            granularities: Vec::new(),
            response_format: None,
            diarize: false,
        };
        m.submit(id.clone(), options, Source::Upload { file })
            .unwrap();
        id
    }

    fn file(&self, id: &str, name: &str) -> PathBuf {
        self.base.join("jobs").join(id).join(name)
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

fn wait_for(m: &JobManager, id: &str, want: Status) -> JobRecord {
    wait_until("the job status", || m.get(id).unwrap().status == want);
    m.get(id).unwrap()
}

fn decoder_pid(path: &Path) -> String {
    wait_until("the fake ffmpeg", || path.exists());
    std::fs::read_to_string(path).unwrap().trim().to_string()
}

/// Sends `signal` to `pid`; true when it got there. A syscall and not the `kill` program: a stop
/// must follow the decoder's end within the second the daemon waits for one.
fn signal(pid: &str, signal: libc::c_int) -> bool {
    let pid: libc::pid_t = pid.parse().unwrap();
    // SAFETY: kill takes no pointers.
    unsafe { libc::kill(pid, signal) == 0 }
}

/// Signal 0 reaches a process until its parent has collected its exit status.
fn reaped(pid: &str) -> bool {
    !signal(pid, 0)
}

fn terminate(pid: &str) {
    assert!(signal(pid, libc::SIGTERM));
}

/// Ends the running decoder with `end`, stops the manager right after, then restarts it.
fn stop_after_the_decoder(tag: &str, upload: &str, end: impl FnOnce(&Rig, &str, &str)) {
    let r = Rig::new(tag);
    let m = r.start(Arc::default());
    let id = r.submit(&m, upload);
    let pid = decoder_pid(&r.file(&id, "upload.bin.pid"));
    end(&r, &id, &pid);
    wait_until("the decoder to be collected", || reaped(&pid));
    m.stop();
    assert_eq!(m.get(&id).unwrap().status, Status::Running);
    assert!(r.file(&id, "upload.bin").is_file(), "the upload is gone");
    drop(m);

    let m = r.start(Arc::default());
    let rec = wait_for(&m, &id, Status::Succeeded);
    assert_eq!(rec.error, None);
    assert_eq!(rec.audio_seconds, Some(1.0));
    m.stop();
}

#[test]
fn a_decoder_killed_just_before_a_stop_leaves_the_job_to_resume() {
    stop_after_the_decoder("signal", "signal", |_, _, pid| terminate(pid));
}

#[test]
fn a_decoder_exiting_255_just_before_a_stop_leaves_the_job_to_resume() {
    stop_after_the_decoder("exit255", "exit255", |r, id, _| {
        std::fs::write(r.file(id, "upload.bin.go"), b"").unwrap();
    });
}

#[test]
fn a_chunk_error_during_a_stop_leaves_the_job_to_resume() {
    let r = Rig::new("chunk");
    let engine = Arc::new(Eng {
        hold: true,
        ..Default::default()
    });
    let m = r.start(engine.clone());
    let id = r.submit(&m, "ok");
    wait_until("the chunk", || engine.entered.load(Ordering::SeqCst));
    m.begin_shutdown();
    engine.release.store(true, Ordering::SeqCst);
    m.stop();
    assert_eq!(m.get(&id).unwrap().status, Status::Running);
    assert!(r.file(&id, "audio.f32").is_file(), "the audio is gone");
    drop(m);

    let m = r.start(Arc::default());
    let rec = wait_for(&m, &id, Status::Succeeded);
    assert_eq!(rec.error, None);
    m.stop();
}

#[test]
fn a_corrupt_upload_fails_the_job_and_removes_the_audio() {
    let r = Rig::new("corrupt");
    let m = r.start(Arc::default());
    let id = r.submit(&m, "corrupt");
    let rec = wait_for(&m, &id, Status::Failed);
    assert_eq!(
        rec.error.as_deref(),
        Some(
            "could not decode audio: ffmpeg could not decode the file: Invalid data found when processing input"
        )
    );
    m.stop();
    assert!(!r.file(&id, "upload.bin").exists());
    assert!(!r.file(&id, "audio.f32").exists());
}

#[test]
fn a_decoder_error_reaches_the_job_without_the_path() {
    let r = Rig::new("path");
    let m = r.start(Arc::default());
    let id = r.submit(&m, "model-path");
    let rec = wait_for(&m, &id, Status::Failed);
    assert_eq!(
        rec.error.as_deref(),
        Some(
            "could not decode audio: ffmpeg could not decode the file: cannot open <path> bad magic"
        )
    );
    m.stop();
}

#[test]
fn a_decoder_killed_without_a_stop_fails_the_job_and_removes_the_audio() {
    let r = Rig::new("killed");
    let m = r.start(Arc::default());
    let id = r.submit(&m, "signal");
    terminate(&decoder_pid(&r.file(&id, "upload.bin.pid")));
    let rec = wait_for(&m, &id, Status::Failed);
    assert_eq!(
        rec.error.as_deref(),
        Some("could not decode audio: ffmpeg could not decode the file: ")
    );
    m.stop();
    assert!(!r.file(&id, "upload.bin").exists());
    assert!(!r.file(&id, "audio.f32").exists());
}
