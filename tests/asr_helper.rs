//! The Cohere engine against the fake `asr-helper` and a fake whisper backend (no GPU).

#![cfg(target_os = "linux")]

mod support;

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use hark::asr_helper::{HelperBackend, HelperConfig, Timing};
use hark::config::Config;
use hark::engine::{
    DecodeOptions, EngineError, JobChunk, ModelRef, TranscribeRequest, Transcriber, WhisperEngine,
};
use hark::jobs::JobManager;
use hark::models::Registry;
use hark::pipeline::{self, Segment, Span, Word};
use hark::scheduler::{
    Backend, ChunkFailure, ChunkOut, ChunkTask, Lane, LoadReport, SchedulerConfig,
};
use hark::server::{AppState, router};
use hark::vocabulary::VocabularyStore;

const FAKE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fake-asr-helper.py"
);
const FAKE_SPEAKER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fake-speaker-helper.py"
);
const WARMUP_BYTES: &[u8] = include_bytes!("../assets/warmup.s16le");
const COHERE: &str = "cohere-transcribe-2";
const COHERE_FILE: &str = "cohere-transcribe-2.0-Q8_0.gguf";
const TURBO: &str = "large-v3-turbo";
const SAID: &str = "Hello there. How are you?";
const SCHED: SchedulerConfig = SchedulerConfig {
    states: 1,
    max_interactive_waiting: 8,
};

fn scratch(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("hark-asr-{}-{tag}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    dir
}

fn lines(dir: &Path, name: &str) -> Vec<Value> {
    std::fs::read_to_string(dir.join(name))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

fn pids(dir: &Path) -> Vec<u64> {
    lines(dir, "starts.jsonl")
        .iter()
        .map(|s| s["pid"].as_u64().unwrap())
        .collect()
}

/// The runs the fake received after each child's warm-up.
fn runs(dir: &Path) -> Vec<Value> {
    lines(dir, "ops.jsonl")
        .into_iter()
        .filter(|o| o["op"] == "run" && o["warmup"] == false)
        .collect()
}

fn cancels(dir: &Path) -> Vec<Value> {
    lines(dir, "ops.jsonl")
        .into_iter()
        .filter(|o| o["op"] == "cancel")
        .collect()
}

fn alive(pid: u64) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .is_ok_and(|s| !s.rsplit(')').next().unwrap().trim_start().starts_with('Z'))
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < end, "timed out waiting until {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn config(dir: &Path, env: &[(&str, &str)], free: &Arc<AtomicU64>, timing: Timing) -> HelperConfig {
    let mut all = vec![("FAKE_ASR_DIR".to_string(), dir.display().to_string())];
    all.extend(env.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    let free = free.clone();
    HelperConfig {
        helper: FAKE.into(),
        device: Some("cpu".into()),
        timing,
        free_mib: Box::new(move || Some(free.load(Ordering::SeqCst))),
        reserve_mib: Box::new(|| 0),
        default_model: None,
        env: all,
    }
}

fn plenty() -> Arc<AtomicU64> {
    Arc::new(AtomicU64::new(1 << 20))
}

fn model_ref(dir: &Path) -> ModelRef {
    let path = dir.join("models").join(COHERE_FILE);
    std::fs::write(&path, b"x").unwrap();
    ModelRef { id: COHERE, path }
}

/// A backend with its model loaded.
fn loaded(tag: &str, env: &[(&str, &str)], timing: Timing) -> (HelperBackend, PathBuf) {
    let dir = scratch(tag);
    let backend = HelperBackend::new(config(&dir, env, &plenty(), timing));
    backend.load(&model_ref(&dir), 1).unwrap();
    (backend, dir)
}

fn task(samples: usize) -> ChunkTask {
    ChunkTask {
        audio: Arc::new(vec![0.25; samples]),
        span: Span {
            start: 0,
            end: samples,
        },
        pieces: Arc::default(),
        opts: Arc::default(),
        language: Some("en".into()),
    }
}

fn run(backend: &HelperBackend, samples: usize) -> Result<ChunkOut, ChunkFailure> {
    backend.run(0, &task(samples), &AtomicBool::new(false))
}

fn text(out: &ChunkOut) -> String {
    let text: String = out.segments.iter().map(|s| s.text.as_str()).collect();
    text.trim().to_string()
}

fn transient(result: Result<ChunkOut, ChunkFailure>) -> String {
    match result {
        Err(ChunkFailure::Transient(why)) => why,
        other => panic!("not transient: {other:?}"),
    }
}

#[test]
fn a_load_warms_the_child_up_before_the_first_request() {
    let (backend, dir) = loaded("warm", &[], Timing::default());
    let ops = lines(&dir, "ops.jsonl");
    assert_eq!(ops.len(), 1, "{ops:?}");
    let samples = WARMUP_BYTES.len() / 2 * 4;
    assert!((11.0..13.0).contains(&(samples as f64 / 16_000.0)));
    assert_eq!(ops[0]["warmup"], true);
    assert_eq!(ops[0]["samples"], samples);
    assert_eq!(ops[0]["bytes"], samples * 4);
    assert_eq!(ops[0]["language"], Value::Null);
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    let ops = lines(&dir, "ops.jsonl");
    assert_eq!(ops.len(), 2, "{ops:?}");
    assert_eq!(
        (&ops[1]["samples"], &ops[1]["language"], &ops[1]["first"]),
        (&json!(32_000), &json!("en"), &json!(0.25))
    );
    assert!(ops[1]["id"].as_u64() > ops[0]["id"].as_u64());
    let model = dir.join("models").join(COHERE_FILE).display().to_string();
    let argv = &lines(&dir, "starts.jsonl")[0]["argv"];
    assert_eq!(*argv, json!(["--model", model, "--device", "cpu"]));
}

#[test]
fn a_bad_start_is_a_load_error_and_leaves_no_child() {
    let short = Timing {
        hello: Duration::from_millis(300),
        warmup: Duration::from_millis(300),
        ..Timing::default()
    };
    let cases = [
        (
            "FAKE_ASR_HELLO",
            "error",
            "device_unavailable: no such device",
        ),
        (
            "FAKE_ASR_HELLO",
            "protocol",
            "the asr helper speaks protocol 2, not 1",
        ),
        (
            "FAKE_ASR_HELLO",
            "device",
            "the asr helper loaded on \"other device\", not \"cpu\"",
        ),
        (
            "FAKE_ASR_HELLO",
            "silent",
            "the asr helper sent no hello within 0.3 s",
        ),
        (
            "FAKE_ASR_HELLO",
            "noise",
            "the asr helper sent an unreadable hello",
        ),
        (
            "FAKE_ASR_HELLO",
            "exit",
            "the asr helper exited before its hello",
        ),
        (
            "FAKE_ASR_WARMUP",
            "failed",
            "the warm-up run failed: failed: boom",
        ),
        (
            "FAKE_ASR_WARMUP",
            "hang",
            "the warm-up run failed: the asr helper passed the deadline of a run",
        ),
        (
            "FAKE_ASR_WARMUP",
            "crash",
            "the warm-up run failed: the asr helper exited during a run",
        ),
    ];
    for (var, value, why) in cases {
        let dir = scratch("start");
        let backend = HelperBackend::new(config(&dir, &[(var, value)], &plenty(), short));
        match backend.load(&model_ref(&dir), 1) {
            Err(EngineError::Load(m)) => assert_eq!(m, format!("{COHERE}: {why}"), "{value}"),
            other => panic!("{value}: {:?}", other.map(|r| r.load_ms)),
        }
        for pid in pids(&dir) {
            assert!(!alive(pid), "{value}: child {pid} left");
        }
    }
}

#[test]
fn a_helper_that_cannot_start_says_why_and_spawns_nothing() {
    let dir = scratch("cannot");
    let model = model_ref(&dir);
    let load = |mut change: HelperConfig, model: &ModelRef, edit: fn(&mut HelperConfig)| {
        edit(&mut change);
        match HelperBackend::new(change).load(model, 1) {
            Err(EngineError::Load(m)) => m,
            other => panic!("{:?}", other.map(|r| r.load_ms)),
        }
    };
    let base = || config(&dir, &[], &plenty(), Timing::default());
    assert_eq!(
        load(base(), &model, |c| c.device = None),
        format!("{COHERE}: the asr helper needs a GPU and hark runs on the CPU")
    );
    assert_eq!(
        load(base(), &model, |c| c.helper =
            "/nonexistent/asr-helper".into()),
        format!("{COHERE}: the asr helper is not installed")
    );
    let absent = ModelRef {
        id: COHERE,
        path: dir.join("absent.gguf"),
    };
    assert_eq!(
        load(base(), &absent, |_| ()),
        format!("{COHERE}: the model file is not installed")
    );
    assert_eq!(pids(&dir), Vec::<u64>::new());
}

#[test]
fn the_helper_starts_only_with_3112_mib_free() {
    let dir = scratch("memory");
    let free = Arc::new(AtomicU64::new(3111));
    let backend = HelperBackend::new(config(&dir, &[], &free, Timing::default()));
    let model = model_ref(&dir);
    match backend.load(&model, 1) {
        Err(EngineError::NoGpuMemory {
            model,
            need_mib,
            free_mib,
        }) => assert_eq!((model.as_str(), need_mib, free_mib), (COHERE, 3112, 3111)),
        other => panic!("{:?}", other.map(|r| r.load_ms)),
    }
    assert_eq!(pids(&dir), Vec::<u64>::new());
    free.store(3112, Ordering::SeqCst);
    assert_eq!(backend.load(&model, 1).unwrap().states, 1);
    assert_eq!(pids(&dir).len(), 1);
}

#[test]
fn a_hang_is_killed_after_four_seconds_plus_a_tenth_of_the_audio() {
    let timing = Timing {
        run_base: Duration::from_millis(300),
        ..Timing::default()
    };
    assert_eq!(Timing::default().run_base, Duration::from_secs(4));
    assert_eq!(Timing::default().run_per_audio, 0.1);
    let (backend, dir) = loaded("hang", &[("FAKE_ASR_PLAN", "hang")], timing);
    let started = Instant::now();
    let why = transient(run(&backend, 160_000));
    let took = started.elapsed();
    assert_eq!(why, "the asr helper passed the deadline of a run");
    assert!(took >= Duration::from_millis(1300), "{took:?}");
    assert!(took < Duration::from_secs(10), "{took:?}");
    assert!(!alive(pids(&dir)[0]));
}

/// Runs with the abort flag raised once the fake holds the run.
fn run_and_cancel(backend: &HelperBackend, dir: &Path) -> Result<ChunkOut, ChunkFailure> {
    let abort = Arc::new(AtomicBool::new(false));
    let before = runs(dir).len();
    std::thread::scope(|s| {
        s.spawn(|| {
            until("the run arrives", || runs(dir).len() > before);
            abort.store(true, Ordering::SeqCst);
        });
        backend.run(0, &task(32_000), &abort)
    })
}

#[test]
fn a_cancel_is_sent_once_and_both_answers_to_it_count() {
    let timing = Timing {
        cancel_grace: Duration::from_millis(300),
        ..Timing::default()
    };
    let plan = [("FAKE_ASR_PLAN", "cancelled,late,hang,unasked_cancelled")];
    let (backend, dir) = loaded("cancel", &plan, timing);
    assert_eq!(
        run_and_cancel(&backend, &dir).unwrap_err(),
        ChunkFailure::Aborted
    );
    assert_eq!(cancels(&dir).len(), 1);
    assert_eq!(cancels(&dir)[0]["id"], runs(&dir)[0]["id"]);
    // The result that crossed the cancel is kept.
    assert_eq!(text(&run_and_cancel(&backend, &dir).unwrap()), SAID);
    assert_eq!(pids(&dir).len(), 1);
    assert_eq!(
        transient(run_and_cancel(&backend, &dir)),
        "the asr helper did not answer a cancel"
    );
    assert!(!alive(pids(&dir)[0]));
    assert_eq!(
        transient(run(&backend, 32_000)),
        "the asr helper sent a reply that does not fit the run"
    );
    assert_eq!(pids(&dir).len(), 2);
    assert!(!alive(pids(&dir)[1]));
}

#[test]
fn a_stale_id_or_noise_kills_the_child_and_reaches_no_other_request() {
    for kind in ["stale", "noise"] {
        let plan = format!("{kind},ok");
        let (backend, dir) = loaded(kind, &[("FAKE_ASR_PLAN", &plan)], Timing::default());
        assert_eq!(
            transient(run(&backend, 32_000)),
            "the asr helper sent a reply that does not fit the run",
            "{kind}"
        );
        assert!(!alive(pids(&dir)[0]));
        assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
        assert_eq!(pids(&dir).len(), 2);
    }
    // A second reply to a finished run kills the idle child.
    let plan = [("FAKE_ASR_PLAN", "double,ok")];
    let (backend, dir) = loaded("double", &plan, Timing::default());
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    until("the child is killed", || !alive(pids(&dir)[0]));
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    assert_eq!(pids(&dir).len(), 2);
}

#[test]
fn an_error_reply_fails_the_run_and_keeps_the_child() {
    let plan = [("FAKE_ASR_PLAN", "failed,truncated,refuse")];
    let (backend, dir) = loaded("error", &plan, Timing::default());
    assert_eq!(
        run(&backend, 32_000).unwrap_err(),
        ChunkFailure::Failed("failed: boom".into())
    );
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    assert_eq!(pids(&dir).len(), 1);
    // Refused before the audio was read: the refusal stands and the child goes.
    assert_eq!(
        run(&backend, 480_000).unwrap_err(),
        ChunkFailure::Failed("invalid_audio: too long".into())
    );
    assert!(!alive(pids(&dir)[0]));
}

#[test]
fn text_without_segments_is_spread_over_the_audio() {
    let plan = [("FAKE_ASR_PLAN", "text_only")];
    let (backend, _dir) = loaded("textonly", &plan, Timing::default());
    let out = run(&backend, 32_000).unwrap();
    assert_eq!(text(&out), "only text");
    assert_eq!((out.segments[0].start, out.segments[0].end), (0.0, 2.0));
}

#[test]
fn a_child_that_stops_reading_cannot_block_the_caller() {
    let timing = Timing {
        run_base: Duration::from_millis(300),
        ..Timing::default()
    };
    let (backend, dir) = loaded("noread", &[("FAKE_ASR_PLAN", "no_read")], timing);
    let started = Instant::now();
    assert_eq!(
        transient(run(&backend, 480_000)),
        "the asr helper passed the deadline of a run"
    );
    assert!(started.elapsed() < Duration::from_secs(15));
    assert!(!alive(pids(&dir)[0]));
}

#[test]
fn the_child_survives_the_thread_that_loaded_it() {
    let dir = scratch("thread");
    let backend = Arc::new(HelperBackend::new(config(
        &dir,
        &[],
        &plenty(),
        Timing::default(),
    )));
    let (loader, model) = (backend.clone(), model_ref(&dir));
    std::thread::spawn(move || loader.load(&model, 1).unwrap().states)
        .join()
        .unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    assert_eq!(pids(&dir).len(), 1);
}

#[test]
fn unload_park_evict_and_drop_close_the_child_and_reap_it() {
    let calls: [fn(&HelperBackend); 4] = [
        |b| b.unload(),
        |b| b.park(),
        |b| b.evict(COHERE),
        |b| b.drop_active(),
    ];
    for call in calls {
        let (backend, dir) = loaded("unload", &[], Timing::default());
        call(&backend);
        let pid = pids(&dir)[0];
        assert!(!Path::new(&format!("/proc/{pid}")).exists());
    }
    let (backend, dir) = loaded("drop", &[], Timing::default());
    drop(backend);
    assert!(!Path::new(&format!("/proc/{}", pids(&dir)[0])).exists());
    // A child that ignores the closed stdin is killed once the grace is over.
    let timing = Timing {
        exit_grace: Duration::from_millis(300),
        ..Timing::default()
    };
    assert_eq!(Timing::default().exit_grace, Duration::from_secs(2));
    let (backend, dir) = loaded("stubborn", &[("FAKE_ASR_IGNORE_EOF", "1")], timing);
    let started = Instant::now();
    backend.unload();
    assert!(started.elapsed() >= Duration::from_millis(300));
    assert!(!Path::new(&format!("/proc/{}", pids(&dir)[0])).exists());
}

#[test]
fn stderr_is_drained() {
    let timing = Timing {
        hello: Duration::from_secs(20),
        ..Timing::default()
    };
    let env = [("FAKE_ASR_STDERR_BYTES", "2000000")];
    let (backend, _dir) = loaded("stderr", &env, timing);
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
}

/// Run by the next test in a process of its own, which is then killed.
#[test]
fn orphan_parent() {
    let Ok(dir) = std::env::var("HARK_TEST_ORPHAN_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let env = [("FAKE_ASR_IGNORE_EOF", "1")];
    let backend = HelperBackend::new(config(&dir, &env, &plenty(), Timing::default()));
    backend.load(&model_ref(&dir), 1).unwrap();
    std::fs::write(dir.join("loaded"), b"").unwrap();
    std::thread::sleep(Duration::from_secs(60));
}

#[test]
fn a_killed_daemon_takes_the_child_with_it() {
    let dir = scratch("orphan");
    let mut parent = Command::new(std::env::current_exe().unwrap())
        .args(["orphan_parent", "--exact"])
        .env("HARK_TEST_ORPHAN_DIR", &dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    until("the child is loaded", || dir.join("loaded").exists());
    let pid = pids(&dir)[0];
    assert!(alive(pid));
    parent.kill().unwrap();
    parent.wait().unwrap();
    until("the helper dies", || !alive(pid));
}

#[test]
fn pieces_are_sent_back_to_back_and_times_come_back_absolute() {
    let spoken = json!([{"start": 0.0, "end": 3.0, "text": "one. two.", "words": [
        {"word": "one.", "start": 0.2, "end": 0.6},
        {"word": "two.", "start": 1.5, "end": 1.9}]}])
    .to_string();
    let env = [("FAKE_ASR_SEGMENTS", spoken.as_str())];
    let (backend, dir) = loaded("pieces", &env, Timing::default());
    let pieces = vec![
        Span {
            start: 16_000,
            end: 32_000,
        },
        Span {
            start: 160_000,
            end: 176_000,
        },
    ];
    let mut two = task(192_000);
    two.span = Span {
        start: 16_000,
        end: 176_000,
    };
    two.pieces = Arc::new(pieces.clone());
    let out = backend.run(0, &two, &AtomicBool::new(false)).unwrap();
    let compacted = pipeline::compact(&two.audio, &pieces);
    assert_eq!(runs(&dir)[0]["samples"], compacted.audio.len());
    let at = |t: f64| pipeline::map_time(&compacted.map, t);
    let words: Vec<(f64, f64)> = out
        .segments
        .iter()
        .flat_map(|s| s.words.iter().map(|w| (w.start, w.end)))
        .collect();
    assert_eq!(words, [(at(0.2), at(0.6)), (at(1.5), at(1.9))]);
    assert!(words[0].0 > 1.0 && words[1].0 > 9.0, "{words:?}");
    assert_eq!(out.segments[0].seek_cs, 100);
    assert_eq!(out.detected, None);

    let mut late = task(192_000);
    late.span = Span {
        start: 32_000,
        end: 80_000,
    };
    let out = backend.run(0, &late, &AtomicBool::new(false)).unwrap();
    assert_eq!(runs(&dir)[1]["samples"], 48_000);
    assert_eq!(out.segments[0].start, 2.2);
    assert_eq!(out.segments[0].seek_cs, 200);
}

/// Answers with fixed words and records which model was asked.
struct Whisper {
    says: &'static str,
    fails: bool,
    model: Mutex<String>,
    heard: Arc<Mutex<Vec<String>>>,
}

impl Backend for Whisper {
    fn load(&self, model: &ModelRef, states: usize) -> Result<LoadReport, EngineError> {
        *self.model.lock().unwrap() = model.id.to_string();
        Ok(LoadReport {
            states,
            ..Default::default()
        })
    }

    fn unload(&self) {}

    fn run(&self, _: usize, _: &ChunkTask, _: &AtomicBool) -> Result<ChunkOut, ChunkFailure> {
        let model = self.model.lock().unwrap().clone();
        self.heard.lock().unwrap().push(model);
        if self.fails {
            return Err(ChunkFailure::Failed("whisper broke".into()));
        }
        let words: Vec<Word> = self
            .says
            .split_whitespace()
            .enumerate()
            .map(|(i, w)| Word {
                word: w.into(),
                start: 0.1 + i as f64 * 0.4,
                end: 0.5 + i as f64 * 0.4,
            })
            .collect();
        Ok(ChunkOut {
            segments: vec![Segment {
                id: 0,
                seek_cs: 0,
                start: 0.1,
                end: words.last().map_or(0.1, |w| w.end),
                text: format!(" {}", self.says),
                tokens: vec![1],
                avg_logprob: -0.5,
                no_speech_prob: 0.0,
                words,
            }],
            detected: None,
        })
    }
}

struct Opts {
    default_model: &'static str,
    env: Vec<(&'static str, &'static str)>,
    free: Arc<AtomicU64>,
    timing: Timing,
    turbo: bool,
    whisper_says: &'static str,
    whisper_fails: bool,
    tune: fn(&mut HelperConfig),
    /// The helper's scheduler; whisper's stays `SCHED`.
    helper_sched: SchedulerConfig,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            default_model: COHERE,
            env: Vec::new(),
            free: plenty(),
            timing: Timing::default(),
            turbo: true,
            whisper_says: "whisper answer",
            whisper_fails: false,
            tune: |_| (),
            helper_sched: SCHED,
        }
    }
}

struct Rig {
    app: Router,
    engine: Arc<WhisperEngine<Whisper>>,
    dir: PathBuf,
    /// The model of every fake whisper run.
    heard: Arc<Mutex<Vec<String>>>,
    /// Seconds added to the breaker's clock.
    later: Arc<AtomicU64>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Rig {
    fn heard(&self) -> Vec<String> {
        self.heard.lock().unwrap().clone()
    }

    fn fallbacks(&self) -> Value {
        serde_json::to_value(self.engine.fallbacks()).unwrap()
    }
}

fn counts(language: u64, no_memory: u64, unavailable: u64, failed: u64, breaker: u64) -> Value {
    json!({"language": language, "no_memory": no_memory, "unavailable": unavailable,
        "failed": failed, "breaker": breaker, "breaker_open": false})
}

fn rig(tag: &str, o: Opts) -> Rig {
    let dir = scratch(tag);
    let models = dir.join("models");
    model_ref(&dir);
    std::fs::write(models.join("ggml-base.bin"), b"x").unwrap();
    if o.turbo {
        std::fs::write(models.join("ggml-large-v3-turbo.bin"), b"x").unwrap();
    }
    std::fs::write(models.join("Nemotron-3-Diarization.q8_0.gguf"), b"x").unwrap();
    let speaker = dir.join("speaker.sh");
    let turns = r#"[{"slot":1,"start":0.0,"end":1.0},{"slot":0,"start":1.0,"end":2.0}]"#;
    std::fs::write(
        &speaker,
        format!("#!/bin/sh\nexport FAKE_TURNS='{turns}'\nexec python3 '{FAKE_SPEAKER}' \"$@\"\n"),
    )
    .unwrap();
    std::fs::set_permissions(&speaker, std::fs::Permissions::from_mode(0o755)).unwrap();

    let mut cfg = Config::default();
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.models.dir = models.display().to_string();
    cfg.models.extra_dirs = Vec::new();
    cfg.engine.default_model = o.default_model.into();
    cfg.diarization.enabled = true;
    cfg.diarization.helper = speaker.display().to_string();
    cfg.diarization.device = "cpu".into();
    let registry = Arc::new(Registry::from_config(&cfg));

    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = Arc::new(AtomicU64::new(0));
    let whisper = Whisper {
        says: o.whisper_says,
        fails: o.whisper_fails,
        model: Mutex::default(),
        heard: heard.clone(),
    };
    let mut helper = config(&dir, &o.env, &o.free, o.timing);
    (o.tune)(&mut helper);
    let helper = HelperBackend::new(helper);
    let (started, offset) = (Instant::now(), later.clone());
    let engine = Arc::new(
        WhisperEngine::with_backend(whisper, SCHED)
            .with_helper(helper, (*registry).clone(), o.helper_sched)
            .with_clock(move || started + Duration::from_secs(offset.load(Ordering::SeqCst))),
    );
    let cfg = Arc::new(cfg);
    let jobs = JobManager::open(cfg.clone(), registry.clone(), engine.clone()).unwrap();
    jobs.start();
    let state = AppState::new(
        cfg.clone(),
        registry,
        engine.clone(),
        Arc::new(VocabularyStore::new(&cfg.vocabulary)),
        jobs,
    );
    Rig {
        app: router(state),
        engine,
        dir,
        heard,
        later,
    }
}

fn wav(seconds: f64) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cur = std::io::Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
        for i in 0..(16_000.0 * seconds) as u32 {
            w.write_sample(((i % 100) as i16) * 10).unwrap();
        }
        w.finalize().unwrap();
    }
    cur.into_inner()
}

fn upload(path: &str, fields: &[(&str, &str)], seconds: f64) -> Request<Body> {
    let (ctype, body) = support::multipart(fields, &wav(seconds));
    Request::post(path)
        .header("content-type", ctype)
        .body(Body::from(body))
        .unwrap()
}

struct Answer {
    status: StatusCode,
    model: Option<String>,
    body: String,
}

impl Answer {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }
}

async fn send(r: &Rig, request: Request<Body>) -> Answer {
    let response = r.app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let model = response
        .headers()
        .get("x-hark-model")
        .map(|v| v.to_str().unwrap().to_string());
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    Answer {
        status,
        model,
        body: String::from_utf8(bytes.to_vec()).unwrap(),
    }
}

async fn post(r: &Rig, fields: &[(&str, &str)]) -> Answer {
    send(r, upload("/v1/audio/transcriptions", fields, 2.0)).await
}

async fn get(r: &Rig, path: &str) -> Answer {
    send(r, Request::get(path).body(Body::empty()).unwrap()).await
}

fn assert_text(a: &Answer, model: &str, text: &str) {
    assert_eq!(a.status, StatusCode::OK, "{}", a.body);
    assert_eq!(a.model.as_deref(), Some(model), "{}", a.body);
    assert_eq!(a.json()["text"], text, "{}", a.body);
}

fn assert_error(a: &Answer, status: u16, code: &str) {
    assert_eq!(a.status.as_u16(), status, "{}", a.body);
    assert_eq!(a.json()["error"]["code"], code, "{}", a.body);
    assert_eq!(a.model, None);
}

const ALIAS: (&str, &str) = ("model", "whisper-1");
const NAMED: (&str, &str) = ("model", COHERE);

#[tokio::test(flavor = "multi_thread")]
async fn every_response_format_answers_from_cohere() {
    let r = rig("formats", Opts::default());
    for model in [ALIAS, NAMED] {
        let json_answer = post(&r, &[model]).await;
        assert_text(&json_answer, COHERE, SAID);
        assert_eq!(
            json_answer.json()["usage"],
            json!({"type": "duration", "seconds": 2.0})
        );
        for (format, body) in [
            ("text", format!("{SAID}\n")),
            (
                "srt",
                "1\n00:00:00,100 --> 00:00:00,900\nHello there.\n\n\
                 2\n00:00:00,900 --> 00:00:01,900\nHow are you?\n\n"
                    .to_string(),
            ),
            (
                "vtt",
                "WEBVTT\n\n00:00:00.100 --> 00:00:00.900\nHello there.\n\n\
                 00:00:00.900 --> 00:00:01.900\nHow are you?\n\n"
                    .to_string(),
            ),
        ] {
            let a = post(&r, &[model, ("response_format", format)]).await;
            assert_eq!(a.status, StatusCode::OK, "{}", a.body);
            assert_eq!(a.model.as_deref(), Some(COHERE), "{format}");
            assert_eq!(a.body.trim_end(), body.trim_end(), "{format}");
        }
        let spoken = post(&r, &[model, ("response_format", "diarized_json")]).await;
        assert_text(&spoken, COHERE, SAID);
        let segment = |id: &str, start: f64, end: f64, text: &str, speaker: &str| {
            json!({"type": "transcript.text.segment", "id": id, "start": start, "end": end,
                "text": text, "speaker": speaker})
        };
        assert_eq!(
            spoken.json()["segments"],
            json!([
                segment("seg_001", 0.1, 0.9, "Hello there.", "A"),
                segment("seg_002", 1.2, 1.9, "How are you?", "B"),
            ])
        );
    }
    assert_eq!(r.heard(), Vec::<String>::new());
    assert_eq!(pids(&r.dir).len(), 1);
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn verbose_json_has_sentence_segments_and_stripped_words() {
    let r = rig("words", Opts::default());
    let a = post(
        &r,
        &[
            NAMED,
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "segment"),
        ],
    )
    .await;
    assert_eq!(a.status, StatusCode::OK, "{}", a.body);
    let v = a.json();
    assert_eq!(v["language"], "");
    assert_eq!(v["text"], SAID);
    let segment = |id: u64, start: f64, end: f64, text: &str| {
        (json!(id), json!(start), json!(end), json!(text))
    };
    let got: Vec<_> = v["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            assert_eq!(s["tokens"], json!([]));
            assert_eq!(s["avg_logprob"], 0.0);
            assert_eq!(s["no_speech_prob"], 0.0);
            assert_eq!(s["seek"], 0);
            (
                s["id"].clone(),
                s["start"].clone(),
                s["end"].clone(),
                s["text"].clone(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            segment(0, 0.1, 0.9, " Hello there."),
            segment(1, 0.9, 1.9, " How are you?"),
        ]
    );
    let word = |w: &str, start: f64, end: f64| json!({"word": w, "start": start, "end": end});
    assert_eq!(
        v["words"],
        json!([
            word("Hello", 0.1, 0.5),
            word("there", 0.5, 0.9),
            word("How", 1.2, 1.4),
            word("are", 1.4, 1.6),
            word("you", 1.6, 1.9),
        ])
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_crash_is_retried_on_a_new_child() {
    let env = vec![("FAKE_ASR_PLAN", "crash,ok")];
    let r = rig(
        "crash1",
        Opts {
            env,
            ..Opts::default()
        },
    );
    assert_text(&post(&r, &[ALIAS]).await, COHERE, SAID);
    assert_eq!(pids(&r.dir).len(), 2);
    let runs = runs(&r.dir);
    assert!(runs[1]["id"].as_u64() > runs[0]["id"].as_u64(), "{runs:?}");
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_crash_goes_to_whisper_for_an_alias_and_fails_the_named_model() {
    let env = vec![("FAKE_ASR_PLAN", "crash")];
    let r = rig(
        "crash2",
        Opts {
            env,
            ..Opts::default()
        },
    );
    assert_text(&post(&r, &[ALIAS]).await, TURBO, "whisper answer");
    assert_eq!(r.heard(), [TURBO]);
    assert_eq!(runs(&r.dir).len(), 2);
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 1, 0));
    assert_error(&post(&r, &[NAMED]).await, 500, "transcription_failed");
    assert_eq!(r.heard(), [TURBO]);
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 1, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stale_reply_is_never_returned() {
    let env = vec![("FAKE_ASR_PLAN", "stale,ok")];
    let r = rig(
        "stale-http",
        Opts {
            env,
            ..Opts::default()
        },
    );
    assert_text(&post(&r, &[NAMED]).await, COHERE, SAID);
    assert_eq!(pids(&r.dir).len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_language_cohere_lacks_goes_to_whisper_or_is_refused() {
    let r = rig("language", Opts::default());
    for language in ["zh", "ja"] {
        let a = post(&r, &[ALIAS, ("language", language)]).await;
        assert_text(&a, TURBO, "whisper answer");
    }
    assert_eq!(r.fallbacks(), counts(2, 0, 0, 0, 0));
    // Too short to reach an engine, and refused all the same.
    for seconds in [2.0, 0.01] {
        let fields = [NAMED, ("language", "zh")];
        let a = send(&r, upload("/v1/audio/transcriptions", &fields, seconds)).await;
        assert_error(&a, 400, "unsupported_language");
        assert_eq!(a.json()["error"]["param"], "language");
    }
    assert_eq!(
        pids(&r.dir),
        Vec::<u64>::new(),
        "nothing reached the helper"
    );
    let a = post(&r, &[NAMED, ("language", "fr")]).await;
    assert_text(&a, COHERE, SAID);
    assert_eq!(runs(&r.dir)[0]["language"], "fr");
    // The engine itself refuses a named request too.
    let request = TranscribeRequest {
        id: "r".into(),
        lane: Lane::Interactive,
        model: model_ref(&r.dir),
        audio: Arc::new(vec![0.0; 32_000]),
        opts: DecodeOptions {
            language: Some("ja".into()),
            ..Default::default()
        },
        cancel: Arc::default(),
        named: true,
    };
    assert!(matches!(
        r.engine.run(&request),
        Err(EngineError::UnsupportedLanguage { model: COHERE, language }) if language == "ja"
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn without_gpu_memory_an_alias_gets_whisper_and_the_named_model_a_503() {
    let free = Arc::new(AtomicU64::new(100));
    let r = rig(
        "oom",
        Opts {
            free: free.clone(),
            ..Opts::default()
        },
    );
    assert_text(&post(&r, &[ALIAS]).await, TURBO, "whisper answer");
    assert_eq!(r.fallbacks(), counts(0, 1, 0, 0, 0));
    assert_error(&post(&r, &[NAMED]).await, 503, "insufficient_gpu_memory");
    assert_eq!(pids(&r.dir), Vec::<u64>::new());
    free.store(4000, Ordering::SeqCst);
    assert_text(&post(&r, &[NAMED]).await, COHERE, SAID);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_helper_that_cannot_load_counts_as_unavailable() {
    let env = vec![("FAKE_ASR_HELLO", "error")];
    let r = rig(
        "unavailable",
        Opts {
            env,
            ..Opts::default()
        },
    );
    assert_text(&post(&r, &[ALIAS]).await, TURBO, "whisper answer");
    assert_eq!(r.fallbacks(), counts(0, 0, 1, 0, 0));
    assert_error(&post(&r, &[NAMED]).await, 503, "model_unavailable");
    // A missing model file does the same through the alias; the named id stays a 404.
    std::fs::remove_file(r.dir.join("models").join(COHERE_FILE)).unwrap();
    assert_text(&post(&r, &[ALIAS]).await, TURBO, "whisper answer");
    assert_eq!(post(&r, &[NAMED]).await.status, StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_whisper_that_cannot_stand_in_gives_its_own_error() {
    let env = vec![("FAKE_ASR_PLAN", "failed")];
    let opts = Opts {
        env: env.clone(),
        whisper_fails: true,
        ..Opts::default()
    };
    let r = rig("both", opts);
    let a = post(&r, &[ALIAS]).await;
    assert_error(&a, 500, "transcription_failed");
    assert!(a.body.contains("whisper broke"), "{}", a.body);
    let opts = Opts {
        env,
        turbo: false,
        ..Opts::default()
    };
    let r = rig("noturbo", opts);
    assert_error(&post(&r, &[ALIAS]).await, 503, "model_unavailable");
    assert_eq!(r.heard(), Vec::<String>::new());
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelled_and_busy_requests_never_fall_back() {
    let r = rig("busy", Opts::default());
    r.engine.set_deleting(COHERE, true);
    assert_error(&post(&r, &[ALIAS]).await, 409, "model_busy");
    r.engine.set_deleting(COHERE, false);
    let request = TranscribeRequest {
        id: "r".into(),
        lane: Lane::Interactive,
        model: model_ref(&r.dir),
        audio: Arc::new(vec![0.0; 32_000]),
        opts: DecodeOptions::default(),
        cancel: Arc::new(AtomicBool::new(true)),
        named: false,
    };
    assert!(matches!(
        r.engine.run(&request),
        Err(EngineError::Cancelled)
    ));
    assert_eq!(r.heard(), Vec::<String>::new());
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn three_failures_open_the_breaker_for_five_minutes() {
    let env = vec![("FAKE_ASR_PLAN", "failed,failed,failed,ok")];
    let r = rig(
        "breaker",
        Opts {
            env,
            ..Opts::default()
        },
    );
    for _ in 0..3 {
        assert_text(&post(&r, &[ALIAS]).await, TURBO, "whisper answer");
    }
    let mut open = counts(0, 0, 0, 3, 0);
    open["breaker_open"] = json!(true);
    assert_eq!(r.fallbacks(), open);
    assert_text(&post(&r, &[ALIAS]).await, TURBO, "whisper answer");
    assert_eq!(runs(&r.dir).len(), 3, "the helper is left alone");
    assert_eq!(r.fallbacks()["breaker"], 1);
    let status = get(&r, "/hark/v1/status").await.json();
    open["breaker"] = json!(1);
    assert_eq!(status["fallbacks"], open);
    assert_eq!(status["degraded"], false);
    // A job submitted now runs on whisper from the start.
    let id = submit(&r, &[ALIAS]).await;
    assert_eq!(wait_job(&r, &id, "succeeded").await["model"], TURBO);
    assert_eq!(r.fallbacks()["breaker"], 2);
    // The named model still tries the helper.
    r.later.store(299, Ordering::SeqCst);
    assert_text(&post(&r, &[NAMED]).await, COHERE, SAID);
    assert_eq!(r.fallbacks()["breaker_open"], true);
    r.later.store(301, Ordering::SeqCst);
    assert_eq!(r.fallbacks()["breaker_open"], false);
    assert_text(&post(&r, &[ALIAS]).await, COHERE, SAID);
    assert_eq!(r.fallbacks()["breaker"], 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn prompt_vocabulary_and_keywords_are_ignored() {
    let opts = Opts {
        whisper_says: "Hello there.",
        env: vec![(
            "FAKE_ASR_SEGMENTS",
            r#"[{"start":0.0,"end":2.0,"text":"Hello there.","words":[{"word":"Hello","start":0.1,"end":0.5},{"word":"there.","start":0.5,"end":0.9}]}]"#,
        )],
        ..Opts::default()
    };
    let r = rig("echo", opts);
    let echo = [("keywords[]", "Hello"), ("keywords[]", "there")];
    // Whisper's echo guard drops these words; Cohere never saw the keywords.
    let prompt = ("prompt", "Hello there.");
    let whisper = post(&r, &[("model", "base"), echo[0], echo[1], prompt]).await;
    assert_text(&whisper, "base", "");
    let cohere = post(&r, &[NAMED, echo[0], echo[1], prompt]).await;
    assert_text(&cohere, COHERE, "Hello there.");
    let long = format!("{:x<50}", "k");
    let many: Vec<(&str, &str)> = std::iter::once(NAMED)
        .chain((0..100).map(|_| ("keywords[]", long.as_str())))
        .collect();
    let a = post(&r, &many).await;
    assert_text(&a, COHERE, "Hello there.");
    let sent = runs(&r.dir);
    let mut keys: Vec<&String> = sent[0].as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "bytes", "first", "id", "language", "op", "pid", "samples", "warmup"
        ]
    );
}

fn batch_chunk(r: &Rig) -> JobChunk {
    JobChunk {
        job_id: "job".into(),
        index: 0,
        last: true,
        model: model_ref(&r.dir),
        audio: Arc::new(vec![0.0; 48_000]),
        span: Span {
            start: 0,
            end: 48_000,
        },
        opts: Arc::default(),
        language: None,
        cancel: Arc::default(),
    }
}

#[test]
fn an_interactive_request_cancels_a_batch_chunk_which_still_completes() {
    let env = vec![("FAKE_ASR_PLAN", "cancelled,ok")];
    let r = rig(
        "preempt",
        Opts {
            env,
            ..Opts::default()
        },
    );
    let chunk = batch_chunk(&r);
    std::thread::scope(|s| {
        let batch = s.spawn(|| r.engine.run_job_chunk(&chunk));
        until("the batch chunk runs", || runs(&r.dir).len() == 1);
        let out = r
            .engine
            .transcribe(&chunk.model, &[0.0; 32_000], &DecodeOptions::default())
            .unwrap();
        assert_eq!(out.text(), SAID);
        assert_eq!(text(&batch.join().unwrap().unwrap()), SAID);
    });
    let samples: Vec<u64> = runs(&r.dir)
        .iter()
        .map(|o| o["samples"].as_u64().unwrap())
        .collect();
    assert_eq!(samples, [48_000, 32_000, 48_000]);
    assert_eq!(cancels(&r.dir)[0]["id"], runs(&r.dir)[0]["id"]);
    assert_eq!(pids(&r.dir).len(), 1);
}

async fn submit(r: &Rig, fields: &[(&str, &str)]) -> String {
    let a = send(r, upload("/hark/v1/jobs", fields, 2.0)).await;
    assert_eq!(a.status, StatusCode::ACCEPTED, "{}", a.body);
    a.json()["id"].as_str().unwrap().to_string()
}

async fn wait_job(r: &Rig, id: &str, want: &str) -> Value {
    for _ in 0..2000 {
        let v = get(r, &format!("/hark/v1/jobs/{id}")).await.json();
        if v["status"] == want {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let last = get(r, &format!("/hark/v1/jobs/{id}")).await.body;
    panic!("job {id} never reached {want}: {last}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_job_runs_end_to_end_on_one_engine() {
    let r = rig("job", Opts::default());
    for (fields, model, said) in [
        (vec![ALIAS], COHERE, SAID),
        (vec![NAMED], COHERE, SAID),
        (vec![ALIAS, ("language", "zh")], TURBO, "whisper answer"),
    ] {
        let id = submit(&r, &fields).await;
        assert_eq!(wait_job(&r, &id, "succeeded").await["model"], model);
        let a = get(&r, &format!("/hark/v1/jobs/{id}/result")).await;
        assert_eq!(a.status, StatusCode::OK, "{}", a.body);
        assert_eq!(a.json()["text"], said);
    }
    assert_eq!(r.fallbacks(), counts(1, 0, 0, 0, 0));
    let fields = [NAMED, ("language", "zh")];
    let a = send(&r, upload("/hark/v1/jobs", &fields, 2.0)).await;
    assert_error(&a, 400, "unsupported_language");
    assert_eq!(a.json()["error"]["param"], "language");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_job_chunk_that_fails_after_its_retry_fails_the_job() {
    let env = vec![("FAKE_ASR_PLAN", "crash")];
    let r = rig(
        "jobfail",
        Opts {
            env,
            ..Opts::default()
        },
    );
    let id = submit(&r, &[ALIAS]).await;
    wait_job(&r, &id, "failed").await;
    assert_eq!(runs(&r.dir).len(), 2);
    assert_eq!(
        r.heard(),
        Vec::<String>::new(),
        "a job never changes engine"
    );
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_default_switches_to_cohere_and_back() {
    let cohere = rig("to", Opts::default());
    assert_text(&post(&cohere, &[ALIAS]).await, COHERE, SAID);
    assert_text(
        &post(&cohere, &[("model", "base")]).await,
        "base",
        "whisper answer",
    );
    let opts = Opts {
        default_model: "base",
        ..Opts::default()
    };
    let back = rig("back", opts);
    assert_text(&post(&back, &[ALIAS]).await, "base", "whisper answer");
    assert_eq!(pids(&back.dir), Vec::<u64>::new());
    assert_text(&post(&back, &[NAMED]).await, COHERE, SAID);
}

#[test]
fn dropping_the_engine_leaves_no_child() {
    let r = rig("dropped", Opts::default());
    let model = model_ref(&r.dir);
    r.engine
        .transcribe(&model, &[0.0; 32_000], &DecodeOptions::default())
        .unwrap();
    let engine = WhisperEngine::with_backend(
        Whisper {
            says: "",
            fails: false,
            model: Mutex::default(),
            heard: Arc::default(),
        },
        SCHED,
    )
    .with_helper(
        HelperBackend::new(config(&r.dir, &[], &plenty(), Timing::default())),
        Registry::new(Vec::new(), Default::default()),
        SCHED,
    );
    engine
        .transcribe(&model, &[0.0; 32_000], &DecodeOptions::default())
        .unwrap();
    let pid = pids(&r.dir)[1];
    assert!(alive(pid));
    drop(engine);
    assert!(!Path::new(&format!("/proc/{pid}")).exists());
}

#[test]
fn a_cohere_default_without_helper_or_model_logs_errors_and_still_starts() {
    let engine = |model: &str| format!("[engine]\ndefault_model = \"{model}\"\ndevice = \"cpu\"\n");
    let env = [("HARK_ASR_HELPER", "/nonexistent/asr-helper".to_string())];
    let d = support::start("asr-missing", &engine(COHERE), &env);
    let log = d.log();
    let errors: Vec<&str> = log.lines().filter(|l| l.contains(" ERROR ")).collect();
    for want in [
        "the asr helper is not at /nonexistent/asr-helper; cohere-transcribe-2 cannot run",
        "cohere-transcribe-2 (cohere-transcribe-2.0-Q8_0.gguf) is not installed",
    ] {
        assert!(errors.iter().any(|l| l.contains(want)), "{want}:\n{log}");
    }
    assert_eq!(
        d.get("/hark/v1/status").json()["fallbacks"],
        counts(0, 0, 0, 0, 0)
    );
    // An alias with no whisper to stand in answers with whisper's error.
    let a = d.transcribe(&wav(1.0), "whisper-1");
    assert_eq!(a.status, 503, "{}", a.body);
    assert!(d.log().contains("answering with whisper instead of cohere"));

    let d = support::start("asr-back", &engine("base"), &env);
    assert!(!d.log().contains("asr helper"), "{}", d.log());
}

fn helper_gone(c: &mut HelperConfig) {
    c.helper = "/nonexistent/asr-helper".into();
}

/// An interactive request made through an alias.
fn alias_request(r: &Rig, cancel: Arc<AtomicBool>) -> TranscribeRequest {
    TranscribeRequest {
        id: "r".into(),
        lane: Lane::Interactive,
        model: model_ref(&r.dir),
        audio: Arc::new(vec![0.0; 32_000]),
        opts: DecodeOptions::default(),
        cancel,
        named: false,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_alias_job_settles_on_whisper_when_cohere_cannot_run() {
    /// Tag, what breaks before the rig and after it, and the counters.
    type Case = (&'static str, fn(&mut Opts), fn(&Path), Value);
    let cases: [Case; 4] = [
        (
            "nohelper",
            |o| o.tune = helper_gone,
            |_| (),
            counts(0, 0, 1, 0, 0),
        ),
        (
            "nomodel",
            |_| (),
            |dir| std::fs::remove_file(dir.join("models").join(COHERE_FILE)).unwrap(),
            counts(0, 0, 1, 0, 0),
        ),
        (
            "nodevice",
            |o| o.tune = |c| c.device = None,
            |_| (),
            counts(0, 0, 1, 0, 0),
        ),
        (
            "noroom",
            |o| o.free = Arc::new(AtomicU64::new(3111)),
            |_| (),
            counts(0, 1, 0, 0, 0),
        ),
    ];
    for (tag, set, after, counted) in cases {
        let mut opts = Opts::default();
        set(&mut opts);
        let r = rig(tag, opts);
        after(&r.dir);
        let id = submit(&r, &[ALIAS]).await;
        let job = wait_job(&r, &id, "succeeded").await;
        assert_eq!(job["model"], TURBO, "{tag}");
        let a = get(&r, &format!("/hark/v1/jobs/{id}/result")).await;
        assert_eq!(a.json()["text"], "whisper answer", "{tag}");
        assert_eq!(r.heard(), [TURBO], "{tag}");
        assert_eq!(r.fallbacks(), counted, "{tag}");
        assert_eq!(pids(&r.dir), Vec::<u64>::new(), "{tag}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_named_job_never_settles_on_whisper() {
    let opts = Opts {
        tune: helper_gone,
        free: Arc::new(AtomicU64::new(100)),
        ..Opts::default()
    };
    let r = rig("namedjob", opts);
    let id = submit(&r, &[NAMED]).await;
    let job = wait_job(&r, &id, "failed").await;
    assert_eq!(job["model"], COHERE);
    assert_eq!(
        job["error"],
        format!("could not load model: {COHERE}: the asr helper is not installed")
    );
    assert_eq!(r.heard(), Vec::<String>::new());
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_job_beside_a_live_child_stays_on_cohere_whatever_the_memory() {
    let free = Arc::new(AtomicU64::new(1 << 20));
    let r = rig(
        "livejob",
        Opts {
            free: free.clone(),
            ..Opts::default()
        },
    );
    r.engine.load_model(&model_ref(&r.dir)).unwrap();
    free.store(100, Ordering::SeqCst);
    let id = submit(&r, &[ALIAS]).await;
    assert_eq!(wait_job(&r, &id, "succeeded").await["model"], COHERE);
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 0, 0));
    // Once the child is gone the same memory sends the next job to whisper.
    assert!(r.engine.unload_model(COHERE).unwrap());
    let id = submit(&r, &[ALIAS]).await;
    assert_eq!(wait_job(&r, &id, "succeeded").await["model"], TURBO);
    assert_eq!(r.fallbacks(), counts(0, 1, 0, 0, 0));
}

#[test]
fn a_cancel_stops_a_respawn_and_reaps_the_child() {
    assert_eq!(Timing::default().hello, Duration::from_secs(30));
    assert_eq!(Timing::default().warmup, Duration::from_secs(30));
    for (var, plan) in [
        ("FAKE_ASR_HELLO_PLAN", "ok,silent,ok"),
        ("FAKE_ASR_WARMUP", "ok,hang,ok"),
    ] {
        let env = [(var, plan), ("FAKE_ASR_PLAN", "crash,ok")];
        let (backend, dir) = loaded("respawn", &env, Timing::default());
        transient(run(&backend, 32_000));
        let abort = AtomicBool::new(false);
        let started = Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| {
                until("the child is respawned", || {
                    let warming = lines(&dir, "ops.jsonl")
                        .iter()
                        .filter(|o| o["warmup"] == true)
                        .count();
                    pids(&dir).len() == 2 && (var != "FAKE_ASR_WARMUP" || warming == 2)
                });
                abort.store(true, Ordering::SeqCst);
            });
            assert_eq!(
                backend.run(0, &task(32_000), &abort).unwrap_err(),
                ChunkFailure::Aborted
            );
        });
        assert!(started.elapsed() < Duration::from_secs(2), "{plan}");
        assert!(!alive(pids(&dir)[1]), "{plan}");
        assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    }
}

#[test]
fn a_cancelled_request_stops_the_respawn_and_leaves_the_breaker_alone() {
    let env = vec![
        ("FAKE_ASR_HELLO_PLAN", "ok,silent"),
        ("FAKE_ASR_PLAN", "crash"),
    ];
    let r = rig(
        "cancelspawn",
        Opts {
            env,
            ..Opts::default()
        },
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let request = alias_request(&r, cancel.clone());
    let started = Instant::now();
    std::thread::scope(|s| {
        s.spawn(|| {
            until("the child is respawned", || pids(&r.dir).len() == 2);
            cancel.store(true, Ordering::SeqCst);
        });
        assert!(matches!(
            r.engine.run(&request),
            Err(EngineError::Cancelled)
        ));
    });
    until("the respawned child is reaped", || !alive(pids(&r.dir)[1]));
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(r.heard(), Vec::<String>::new());
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 0, 0));
}

#[test]
fn a_close_stops_a_load_and_a_later_load_works() {
    for (var, plan) in [
        ("FAKE_ASR_HELLO_PLAN", "silent,ok"),
        ("FAKE_ASR_WARMUP", "hang"),
    ] {
        let dir = scratch("closeload");
        let env = [(var, plan)];
        let config = config(&dir, &env, &plenty(), Timing::default());
        let backend = HelperBackend::new(config);
        let model = model_ref(&dir);
        std::thread::scope(|s| {
            let load = s.spawn(|| backend.load(&model, 1).map(|r| r.states));
            until("the child is up", || {
                pids(&dir).len() == 1
                    && (var != "FAKE_ASR_WARMUP" || !lines(&dir, "ops.jsonl").is_empty())
            });
            let started = Instant::now();
            backend.close();
            assert!(started.elapsed() < Duration::from_secs(2), "{plan}");
            assert!(!alive(pids(&dir)[0]), "{plan}");
            match load.join().unwrap() {
                Err(EngineError::Load(m)) => {
                    assert_eq!(m, format!("{COHERE}: the load was stopped"), "{plan}")
                }
                other => panic!("{plan}: {other:?}"),
            }
        });
        if var == "FAKE_ASR_HELLO_PLAN" {
            assert_eq!(backend.load(&model, 1).unwrap().states, 1);
            assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
        }
    }
}

#[test]
fn dropping_the_engine_stops_a_load() {
    let dir = scratch("dropload");
    let env = [("FAKE_ASR_HELLO", "silent")];
    let engine = WhisperEngine::with_backend(
        Whisper {
            says: "",
            fails: false,
            model: Mutex::default(),
            heard: Arc::default(),
        },
        SCHED,
    )
    .with_helper(
        HelperBackend::new(config(&dir, &env, &plenty(), Timing::default())),
        Registry::new(Vec::new(), Default::default()),
        SCHED,
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let request = TranscribeRequest {
        id: "r".into(),
        lane: Lane::Interactive,
        model: model_ref(&dir),
        audio: Arc::new(vec![0.0; 32_000]),
        opts: DecodeOptions::default(),
        cancel: cancel.clone(),
        named: true,
    };
    // The cancelled request returns at once and leaves the load running.
    std::thread::scope(|s| {
        s.spawn(|| {
            until("the child is up", || pids(&dir).len() == 1);
            cancel.store(true, Ordering::SeqCst);
        });
        assert!(matches!(engine.run(&request), Err(EngineError::Cancelled)));
    });
    let pid = pids(&dir)[0];
    assert!(alive(pid));
    let started = Instant::now();
    drop(engine);
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(!alive(pid));
}

#[test]
fn one_failed_load_counts_once_however_many_requests_it_failed() {
    let env = vec![("FAKE_ASR_HELLO_PLAN", "held,error")];
    let r = rig(
        "shared-load",
        Opts {
            env,
            ..Opts::default()
        },
    );
    let ask = || r.engine.run(&alias_request(&r, Arc::default()));
    std::thread::scope(|s| {
        let asked: Vec<_> = (0..3).map(|_| s.spawn(ask)).collect();
        until("three requests wait for the load", || {
            pids(&r.dir).len() == 1 && r.engine.status().queues.interactive == 3
        });
        std::fs::write(r.dir.join("release"), b"").unwrap();
        for request in asked {
            assert_eq!(request.join().unwrap().unwrap().model, Some(TURBO));
        }
    });
    assert_eq!(pids(&r.dir).len(), 1);
    assert_eq!(r.fallbacks(), counts(0, 0, 3, 0, 0));
    assert_eq!(ask().unwrap().model, Some(TURBO));
    assert_eq!(r.fallbacks(), counts(0, 0, 4, 0, 0), "two loads failed");
    assert_eq!(ask().unwrap().model, Some(TURBO));
    let mut open = counts(0, 0, 5, 0, 0);
    open["breaker_open"] = json!(true);
    assert_eq!(r.fallbacks(), open);
    assert_eq!(pids(&r.dir).len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_respawn_refused_for_memory_keeps_its_type() {
    let free = Arc::new(AtomicU64::new(1 << 20));
    let env = vec![("FAKE_ASR_PLAN", "crash,failed")];
    let r = rig(
        "respawn-oom",
        Opts {
            env,
            free: free.clone(),
            ..Opts::default()
        },
    );
    r.engine.load_model(&model_ref(&r.dir)).unwrap();
    free.store(100, Ordering::SeqCst);
    // The first attempt crashes the child, the retry is refused a new one.
    assert_text(&post(&r, &[ALIAS]).await, TURBO, "whisper answer");
    assert_eq!(r.fallbacks(), counts(0, 1, 0, 0, 0));
    let a = post(&r, &[NAMED]).await;
    assert_error(&a, 503, "insufficient_gpu_memory");
    assert_eq!(pids(&r.dir).len(), 1);
    // A later run that fails on a new child is a run failure, not the old refusal.
    free.store(1 << 20, Ordering::SeqCst);
    assert_error(&post(&r, &[NAMED]).await, 500, "transcription_failed");
    assert_eq!(pids(&r.dir).len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_respawn_that_cannot_load_keeps_its_type() {
    let env = vec![
        ("FAKE_ASR_HELLO_PLAN", "ok,error"),
        ("FAKE_ASR_PLAN", "crash"),
    ];
    let r = rig(
        "respawn-load",
        Opts {
            env,
            ..Opts::default()
        },
    );
    assert_text(&post(&r, &[ALIAS]).await, TURBO, "whisper answer");
    assert_eq!(r.fallbacks(), counts(0, 0, 1, 0, 0));
    assert_error(&post(&r, &[NAMED]).await, 503, "model_unavailable");
    let id = submit(&r, &[NAMED]).await;
    assert_eq!(
        wait_job(&r, &id, "failed").await["error"],
        format!("could not load model: {COHERE}: device_unavailable: no such device")
    );
}

#[test]
fn the_memory_gate_leaves_room_for_the_reserve() {
    let dir = scratch("reserve");
    let free = Arc::new(AtomicU64::new(4111));
    let reserve = Arc::new(AtomicU64::new(1000));
    let mut helper = config(&dir, &[], &free, Timing::default());
    let asked = reserve.clone();
    helper.reserve_mib = Box::new(move || asked.load(Ordering::SeqCst));
    let backend = HelperBackend::new(helper);
    let model = model_ref(&dir);
    match backend.load(&model, 1) {
        Err(EngineError::NoGpuMemory {
            need_mib, free_mib, ..
        }) => assert_eq!((need_mib, free_mib), (4112, 4111)),
        other => panic!("{:?}", other.map(|r| r.load_ms)),
    }
    assert_eq!(pids(&dir), Vec::<u64>::new());
    free.store(4112, Ordering::SeqCst);
    assert_eq!(backend.load(&model, 1).unwrap().states, 1);
    // A resident default reserves nothing.
    reserve.store(0, Ordering::SeqCst);
    free.store(3112, Ordering::SeqCst);
    assert_eq!(backend.load(&model, 1).unwrap().states, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_helper_leaves_no_path_in_any_error() {
    let r = rig(
        "nopath",
        Opts {
            tune: helper_gone,
            ..Opts::default()
        },
    );
    let a = post(&r, &[NAMED]).await;
    assert_error(&a, 503, "model_unavailable");
    assert!(!a.body.contains('/'), "{}", a.body);
    let status = get(&r, "/hark/v1/status").await.json();
    assert_eq!(
        status["last_error"]["message"],
        format!("could not load model: {COHERE}: the asr helper is not installed")
    );
    let id = submit(&r, &[NAMED]).await;
    let error = wait_job(&r, &id, "failed").await["error"].clone();
    assert!(!error.as_str().unwrap().contains('/'), "{error}");
}

#[test]
fn a_path_in_the_childs_own_error_is_not_passed_on() {
    let message = ("FAKE_ASR_MESSAGE", "cannot open /srv/models/x.gguf now");
    let dir = scratch("childpath");
    let env = [message, ("FAKE_ASR_HELLO", "error")];
    let helper = config(&dir, &env, &plenty(), Timing::default());
    match HelperBackend::new(helper).load(&model_ref(&dir), 1) {
        Err(EngineError::Load(m)) => assert_eq!(
            m,
            format!("{COHERE}: device_unavailable: cannot open <path> now")
        ),
        other => panic!("{:?}", other.map(|r| r.load_ms)),
    }
    let env = [message, ("FAKE_ASR_PLAN", "failed")];
    let (backend, _dir) = loaded("childpath-run", &env, Timing::default());
    assert_eq!(
        run(&backend, 32_000).unwrap_err(),
        ChunkFailure::Failed("failed: cannot open <path> now".into())
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_default_is_not_told_to_use_the_default() {
    let refused = "not enough free GPU memory to load cohere-transcribe-2 (the default model): \
                   needs about 3112 MiB, 100 MiB free; try again later";
    let beside = "not enough free GPU memory to load cohere-transcribe-2 beside the default model: \
                  needs about 3112 MiB, 100 MiB free; try again later or use the default model";
    type Tune = fn(&mut HelperConfig);
    let cases: [(&str, Tune, &str); 2] = [
        ("is-default", |c| c.default_model = Some(COHERE), refused),
        ("beside-default", |c| c.default_model = Some(TURBO), beside),
    ];
    for (tag, tune, want) in cases {
        let opts = Opts {
            tune,
            free: Arc::new(AtomicU64::new(100)),
            ..Opts::default()
        };
        let r = rig(tag, opts);
        let a = post(&r, &[NAMED]).await;
        assert_error(&a, 503, "insufficient_gpu_memory");
        assert_eq!(a.json()["error"]["message"], want, "{tag}");
        let status = get(&r, "/hark/v1/status").await.json();
        assert_eq!(status["last_error"]["message"], want, "{tag}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_job_chunk_feeds_the_breaker() {
    let env = vec![("FAKE_ASR_PLAN", "failed")];
    let r = rig(
        "jobbreaker",
        Opts {
            env,
            ..Opts::default()
        },
    );
    for n in 1..=3 {
        assert_eq!(r.fallbacks()["breaker_open"], false, "before job {n}");
        let id = submit(&r, &[NAMED]).await;
        wait_job(&r, &id, "failed").await;
    }
    assert_eq!(r.fallbacks()["breaker_open"], true);
}

#[tokio::test(flavor = "multi_thread")]
async fn errors_of_the_whisper_stand_in_never_feed_the_breaker() {
    let env = vec![("FAKE_ASR_PLAN", "failed")];
    let r = rig(
        "standin",
        Opts {
            env,
            whisper_fails: true,
            ..Opts::default()
        },
    );
    for _ in 0..3 {
        let a = post(&r, &[ALIAS, ("language", "zh")]).await;
        assert_error(&a, 500, "transcription_failed");
        let id = submit(&r, &[ALIAS, ("language", "zh")]).await;
        wait_job(&r, &id, "failed").await;
    }
    assert_eq!(r.fallbacks(), counts(6, 0, 0, 0, 0));
    // Two helper failures, each with a failing stand-in: still one short of the breaker.
    for _ in 0..2 {
        assert_error(&post(&r, &[ALIAS]).await, 500, "transcription_failed");
    }
    assert_eq!(r.fallbacks(), counts(6, 0, 0, 2, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_busy_helper_never_falls_back() {
    let r = rig(
        "helperbusy",
        Opts {
            helper_sched: SchedulerConfig {
                states: 1,
                max_interactive_waiting: 0,
            },
            ..Opts::default()
        },
    );
    for _ in 0..3 {
        assert_error(&post(&r, &[ALIAS]).await, 429, "rate_limit_exceeded");
    }
    assert!(matches!(
        r.engine.run(&alias_request(&r, Arc::default())),
        Err(EngineError::Busy { .. })
    ));
    assert_eq!(r.heard(), Vec::<String>::new());
    assert_eq!(r.fallbacks(), counts(0, 0, 0, 0, 0));
}
