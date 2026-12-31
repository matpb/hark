//! The Cohere engine against the fake `asr-helper` and a fake whisper backend (no GPU).

#![cfg(target_os = "linux")]

mod support;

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
use hark::server::{AppState, Shutdown, router, serve_on};
use hark::vocabulary::VocabularyStore;

const FAKE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fake-asr-helper.py"
);
/// A committed script: one written by a test could not be run while a forked process still held it
/// open for writing.
const FAKE_SPEAKER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fake-speaker-two-turns.sh"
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

/// The bound of a wait for an event; generous, for a loaded machine.
const WAIT: Duration = Duration::from_secs(60);
/// How long stopping a start may take, far below the limits that would end it otherwise.
const STOPPED_WITHIN: Duration = Duration::from_secs(20);

/// Limits no healthy child reaches, however loaded the machine; a case that needs one to pass sets it.
fn patient() -> Timing {
    Timing {
        hello: WAIT,
        warmup: WAIT,
        run_base: WAIT,
        cancel_grace: WAIT,
        ..Timing::default()
    }
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + WAIT;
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
        device_ordinal: 0,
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
    let (backend, dir) = loaded("warm", &[], patient());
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
fn a_second_gpu_of_one_name_is_asked_for_by_its_ordinal() {
    let dir = scratch("ordinal");
    let mut helper = config(&dir, &[], &plenty(), patient());
    helper.device_ordinal = 1;
    let backend = HelperBackend::new(helper);
    backend.load(&model_ref(&dir), 1).unwrap();
    let model = dir.join("models").join(COHERE_FILE).display().to_string();
    let argv = &lines(&dir, "starts.jsonl")[0]["argv"];
    assert_eq!(
        *argv,
        json!(["--model", model, "--device", "cpu", "--device-ordinal", "1"])
    );
}

#[test]
fn a_bad_start_is_a_load_error_and_leaves_no_child() {
    let soon = Duration::from_millis(300);
    // The silent child has to record its pid before the hello limit ends it.
    let started_by = Duration::from_secs(10);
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
            "the asr helper sent no hello within 10 s",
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
        let mut timing = patient();
        match value {
            "silent" => timing.hello = started_by,
            "hang" => timing.warmup = soon,
            _ => {}
        }
        let backend = HelperBackend::new(config(&dir, &[(var, value)], &plenty(), timing));
        match backend.load(&model_ref(&dir), 1) {
            Err(EngineError::Load(m)) => assert_eq!(m, format!("{COHERE}: {why}"), "{value}"),
            other => panic!("{value}: {:?}", other.map(|r| r.load_ms)),
        }
        let started = pids(&dir);
        assert_eq!(started.len(), 1, "{value}: the child recorded no pid");
        assert!(!alive(started[0]), "{value}: child {} left", started[0]);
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
    let base = || config(&dir, &[], &plenty(), patient());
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
    let backend = HelperBackend::new(config(&dir, &[], &free, patient()));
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
    let (backend, dir) = loaded("hang", &[("FAKE_ASR_PLAN", "hang")], Timing::default());
    let started = Instant::now();
    let why = transient(run(&backend, 160_000));
    let took = started.elapsed();
    assert_eq!(why, "the asr helper passed the deadline of a run");
    // Ten seconds of audio: four seconds plus one.
    assert!(took >= Duration::from_secs(5), "{took:?}");
    assert!(took < Duration::from_secs(30), "{took:?}");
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
    let plan = [("FAKE_ASR_PLAN", "cancelled,late,unasked_cancelled")];
    let (backend, dir) = loaded("cancel", &plan, patient());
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
        transient(run(&backend, 32_000)),
        "the asr helper sent a reply that does not fit the run"
    );
    assert!(!alive(pids(&dir)[0]));

    let timing = Timing {
        cancel_grace: Duration::from_millis(300),
        ..patient()
    };
    let (backend, dir) = loaded("unanswered", &[("FAKE_ASR_PLAN", "hang,ok")], timing);
    assert_eq!(
        transient(run_and_cancel(&backend, &dir)),
        "the asr helper did not answer a cancel"
    );
    assert!(!alive(pids(&dir)[0]));
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    assert_eq!(pids(&dir).len(), 2);
}

#[test]
fn a_stale_id_or_noise_kills_the_child_and_reaches_no_other_request() {
    for kind in ["stale", "noise"] {
        let plan = format!("{kind},ok");
        let (backend, dir) = loaded(kind, &[("FAKE_ASR_PLAN", &plan)], patient());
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
    let (backend, dir) = loaded("double", &plan, patient());
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    until("the child is killed", || !alive(pids(&dir)[0]));
    assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    assert_eq!(pids(&dir).len(), 2);
}

#[test]
fn an_error_reply_fails_the_run_and_keeps_the_child() {
    let plan = [("FAKE_ASR_PLAN", "failed,truncated,refuse")];
    let (backend, dir) = loaded("error", &plan, patient());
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
    let (backend, _dir) = loaded("textonly", &plan, patient());
    let out = run(&backend, 32_000).unwrap();
    assert_eq!(text(&out), "only text");
    assert_eq!((out.segments[0].start, out.segments[0].end), (0.0, 2.0));
}

#[test]
fn a_child_that_stops_reading_cannot_block_the_caller() {
    let timing = Timing {
        run_base: Duration::from_millis(300),
        ..patient()
    };
    let (backend, dir) = loaded("noread", &[("FAKE_ASR_PLAN", "no_read")], timing);
    let started = Instant::now();
    assert_eq!(
        transient(run(&backend, 480_000)),
        "the asr helper passed the deadline of a run"
    );
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(!alive(pids(&dir)[0]));
}

#[test]
fn the_child_survives_the_thread_that_loaded_it() {
    let dir = scratch("thread");
    let backend = Arc::new(HelperBackend::new(config(&dir, &[], &plenty(), patient())));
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
        let (backend, dir) = loaded("unload", &[], patient());
        call(&backend);
        let pid = pids(&dir)[0];
        assert!(!Path::new(&format!("/proc/{pid}")).exists());
    }
    let (backend, dir) = loaded("drop", &[], patient());
    drop(backend);
    assert!(!Path::new(&format!("/proc/{}", pids(&dir)[0])).exists());
    // A child that ignores the closed stdin is killed once the grace is over.
    let timing = Timing {
        exit_grace: Duration::from_millis(300),
        ..patient()
    };
    let (backend, dir) = loaded("stubborn", &[("FAKE_ASR_IGNORE_EOF", "1")], timing);
    let started = Instant::now();
    backend.unload();
    assert!(started.elapsed() >= Duration::from_millis(300));
    assert!(!Path::new(&format!("/proc/{}", pids(&dir)[0])).exists());
}

#[test]
fn stderr_is_drained() {
    let env = [("FAKE_ASR_STDERR_BYTES", "2000000")];
    let (backend, _dir) = loaded("stderr", &env, patient());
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
    let backend = HelperBackend::new(config(&dir, &env, &plenty(), patient()));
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
    let (backend, dir) = loaded("pieces", &env, patient());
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

/// Answers with fixed words and records which model was loaded and asked.
#[derive(Default)]
struct Whisper {
    says: &'static str,
    model: Mutex<String>,
    heard: Arc<Mutex<Vec<String>>>,
    loads: Arc<Mutex<Vec<String>>>,
    /// Loads wait while this is set.
    hold: Arc<AtomicBool>,
    /// Loads fail while this is set.
    broken: Arc<AtomicBool>,
}

impl Backend for Whisper {
    fn load(&self, model: &ModelRef, states: usize) -> Result<LoadReport, EngineError> {
        self.loads.lock().unwrap().push(model.id.to_string());
        until("the load is let go", || !self.hold.load(Ordering::SeqCst));
        if self.broken.load(Ordering::SeqCst) {
            return Err(EngineError::Load("cannot read /srv/x.bin".into()));
        }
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
    whisper_says: &'static str,
    tune: fn(&mut HelperConfig),
    /// The helper's scheduler; whisper's stays `SCHED`.
    helper_sched: SchedulerConfig,
    self_load: Option<Duration>,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            default_model: COHERE,
            env: Vec::new(),
            free: plenty(),
            timing: patient(),
            whisper_says: "whisper answer",
            tune: |_| (),
            helper_sched: SCHED,
            self_load: None,
        }
    }
}

struct Rig {
    state: AppState,
    app: Router,
    engine: Arc<WhisperEngine<Whisper>>,
    dir: PathBuf,
    /// The model of every fake whisper run.
    heard: Arc<Mutex<Vec<String>>>,
    /// The model of every fake whisper load.
    loads: Arc<Mutex<Vec<String>>>,
    free: Arc<AtomicU64>,
    hold: Arc<AtomicBool>,
    broken: Arc<AtomicBool>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.engine.begin_shutdown();
        let _ = self.engine.unload_model(COHERE);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Rig {
    fn heard(&self) -> Vec<String> {
        self.heard.lock().unwrap().clone()
    }

    fn untouched(&self) {
        assert_eq!(self.heard(), Vec::<String>::new(), "whisper ran");
        assert_eq!(
            *self.loads.lock().unwrap(),
            Vec::<String>::new(),
            "whisper was loaded"
        );
    }

    fn failures(&self) -> Value {
        serde_json::to_value(self.engine.cohere().failures).unwrap()
    }

    fn state(&self) -> &'static str {
        self.engine.default_model_state().state
    }

    /// Whether the status lists Cohere, and as active.
    fn cohere_active(&self) -> Option<bool> {
        let models = self.engine.status().models;
        models.iter().find(|m| m.id == COHERE).map(|m| m.active)
    }
}

fn failures(language: u64, memory: u64, unavailable: u64, crashed: u64, failed: u64) -> Value {
    json!({"unsupported_language": language, "insufficient_gpu_memory": memory,
        "model_unavailable": unavailable, "model_crashed": crashed, "transcription_failed": failed})
}

fn rig(tag: &str, o: Opts) -> Rig {
    let dir = scratch(tag);
    let models = dir.join("models");
    model_ref(&dir);
    std::fs::write(models.join("ggml-base.bin"), b"x").unwrap();
    std::fs::write(models.join("ggml-large-v3-turbo.bin"), b"x").unwrap();
    std::fs::write(models.join("Nemotron-3-Diarization.q8_0.gguf"), b"x").unwrap();
    let mut cfg = Config::default();
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.models.dir = models.display().to_string();
    cfg.models.extra_dirs = Vec::new();
    cfg.engine.default_model = o.default_model.into();
    cfg.aliases.insert("cohere".into(), COHERE.into());
    cfg.diarization.enabled = true;
    cfg.diarization.helper = FAKE_SPEAKER.into();
    cfg.diarization.device = "cpu".into();
    let registry = Arc::new(Registry::from_config(&cfg));

    let heard = Arc::new(Mutex::new(Vec::new()));
    let loads = Arc::new(Mutex::new(Vec::new()));
    let hold = Arc::new(AtomicBool::new(false));
    let broken = Arc::new(AtomicBool::new(false));
    let whisper = || Whisper {
        says: o.whisper_says,
        model: Mutex::default(),
        heard: heard.clone(),
        loads: loads.clone(),
        hold: hold.clone(),
        broken: broken.clone(),
    };
    let mut helper = config(&dir, &o.env, &o.free, o.timing);
    helper.default_model = Some(o.default_model);
    (o.tune)(&mut helper);
    let helper = HelperBackend::new(helper);
    let mut engine = WhisperEngine::with_backends(whisper(), whisper(), o.default_model, SCHED)
        .with_helper(helper, o.helper_sched);
    if let Some(every) = o.self_load {
        engine = engine.with_self_load(every);
    }
    let engine = Arc::new(engine);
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
        app: router(state.clone()),
        state,
        engine,
        dir,
        heard,
        loads,
        free: o.free,
        hold,
        broken,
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
    request_id: String,
    retry_after: Option<String>,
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
    let header = |name: &str| {
        let value = response.headers().get(name);
        value.map(|v| v.to_str().unwrap().to_string())
    };
    let model = header("x-hark-model");
    let request_id = header("x-request-id").unwrap_or_default();
    let retry_after = header("retry-after");
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    Answer {
        status,
        model,
        request_id,
        retry_after,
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
/// An alias the config adds.
const CUSTOM: (&str, &str) = ("model", "cohere");
/// Every way of asking for Cohere.
const EVERY: [(&str, &str); 3] = [ALIAS, CUSTOM, NAMED];
/// How often the self-load looks in tests.
const TICK: Duration = Duration::from_millis(20);
const NO_ROOM: &str = "not enough free GPU memory to load cohere-transcribe-2 (the default model): \
    needs about 3112 MiB, 100 MiB free; try again later";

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
    r.untouched();
    assert_eq!(pids(&r.dir).len(), 1);
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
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
    for model in EVERY {
        let env = vec![("FAKE_ASR_PLAN", "crash,ok")];
        let r = rig(
            "crash1",
            Opts {
                env,
                ..Opts::default()
            },
        );
        assert_text(&post(&r, &[model]).await, COHERE, SAID);
        assert_eq!(pids(&r.dir).len(), 2);
        let runs = runs(&r.dir);
        assert!(runs[1]["id"].as_u64() > runs[0]["id"].as_u64(), "{runs:?}");
        assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
        assert_eq!(r.state(), "ready");
        r.untouched();
    }
}

/// Every way of asking fails alike, sync and as a job, and whisper is never touched.
async fn fails_through_every_name(r: &Rig, status: u16, code: &str, message: &str) {
    for model in EVERY {
        let a = post(r, &[model]).await;
        assert_error(&a, status, code);
        let want = match code {
            "model_unavailable" => format!("{message} (request {})", a.request_id),
            _ => message.to_string(),
        };
        assert_eq!(a.json()["error"]["message"], want, "{model:?}");
        let retry = (code == "insufficient_gpu_memory").then_some("30");
        assert_eq!(a.retry_after.as_deref(), retry);
        let id = submit(r, &[model]).await;
        let job = wait_job(r, &id, "failed").await;
        assert_eq!(job["error"], message, "{model:?}");
        assert_eq!(job["model"], COHERE);
    }
    r.untouched();
    let last = r.engine.cohere().last_failure.expect("a last failure");
    assert_eq!((last.reason, last.message.as_str()), (code, message));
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
async fn a_language_cohere_lacks_is_refused_through_every_name() {
    let r = rig("language", Opts::default());
    let refused = "cohere-transcribe-2 does not support the language `sv`";
    for model in EVERY {
        let fields = [model, ("language", "sv")];
        // Too short to reach an engine, and refused all the same.
        for seconds in [2.0, 0.01] {
            let a = send(&r, upload("/v1/audio/transcriptions", &fields, seconds)).await;
            assert_error(&a, 400, "unsupported_language");
            assert_eq!(a.json()["error"]["param"], "language");
            assert_eq!(a.json()["error"]["message"], refused);
        }
        let a = send(&r, upload("/hark/v1/jobs", &fields, 2.0)).await;
        assert_error(&a, 400, "unsupported_language");
        assert_eq!(a.json()["error"]["param"], "language");
        assert_eq!(a.json()["error"]["message"], refused);
    }
    r.untouched();
    assert_eq!(r.failures(), failures(9, 0, 0, 0, 0));
    assert_eq!(
        pids(&r.dir),
        Vec::<u64>::new(),
        "nothing reached the helper"
    );
    let a = post(&r, &[NAMED, ("language", "fr")]).await;
    assert_text(&a, COHERE, SAID);
    assert_eq!(runs(&r.dir)[0]["language"], "fr");
    // The engine itself refuses it too.
    let request = TranscribeRequest {
        opts: DecodeOptions {
            language: Some("ja".into()),
            ..Default::default()
        },
        ..request(&r, Arc::default())
    };
    assert!(matches!(
        r.engine.run(&request),
        Err(EngineError::UnsupportedLanguage { model: COHERE, language }) if language == "ja"
    ));
    assert_eq!(r.failures(), failures(10, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn without_gpu_memory_every_name_gets_a_503_with_retry_after() {
    let opts = Opts {
        free: Arc::new(AtomicU64::new(100)),
        ..Opts::default()
    };
    let r = rig("oom", opts);
    fails_through_every_name(&r, 503, "insufficient_gpu_memory", NO_ROOM).await;
    assert_eq!(r.failures(), failures(0, 6, 0, 0, 0));
    assert_eq!(pids(&r.dir), Vec::<u64>::new());
    r.free.store(4000, Ordering::SeqCst);
    assert_text(&post(&r, &[ALIAS]).await, COHERE, SAID);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_helper_that_is_missing_or_cannot_start_says_why_through_every_name() {
    type Case = (
        &'static str,
        &'static str,
        fn(&mut HelperConfig),
        &'static str,
    );
    let cases: [Case; 3] = [
        (
            "nohelper",
            "ok",
            helper_gone,
            "the asr helper is not installed",
        ),
        (
            "nostart",
            "error",
            |_| (),
            "device_unavailable: no such device",
        ),
        (
            "nodevice",
            "ok",
            |c| c.device = None,
            "the asr helper needs a GPU and hark runs on the CPU",
        ),
    ];
    for (tag, hello, tune, why) in cases {
        let opts = Opts {
            env: vec![("FAKE_ASR_HELLO", hello)],
            tune,
            ..Opts::default()
        };
        let r = rig(tag, opts);
        let message = format!("{COHERE} could not be loaded: {why}");
        fails_through_every_name(&r, 503, "model_unavailable", &message).await;
        assert_eq!(r.failures(), failures(0, 0, 6, 0, 0), "{tag}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_model_file_answers_like_any_model_that_is_not_installed() {
    let r = rig("nomodel", Opts::default());
    std::fs::remove_file(r.dir.join("models").join(COHERE_FILE)).unwrap();
    for (field, name) in [
        (ALIAS, "whisper-1"),
        (CUSTOM, "cohere"),
        (NAMED, COHERE),
        (("model", "small"), "small"),
    ] {
        let want = format!("The model `{name}` is not installed");
        for path in ["/v1/audio/transcriptions", "/hark/v1/jobs"] {
            let a = send(&r, upload(path, &[field], 2.0)).await;
            assert_error(&a, 404, "model_not_found");
            assert_eq!(a.json()["error"]["message"], want, "{path}");
        }
    }
    r.untouched();
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn two_lost_children_are_model_crashed_through_every_name() {
    let soon = Timing {
        run_base: Duration::from_millis(200),
        ..patient()
    };
    for (plan, why, timing) in [
        ("crash", "the asr helper exited during a run", patient()),
        ("hang", "the asr helper passed the deadline of a run", soon),
    ] {
        let opts = Opts {
            env: vec![("FAKE_ASR_PLAN", plan)],
            timing,
            ..Opts::default()
        };
        let r = rig(plan, opts);
        let message = format!("{COHERE} crashed twice on this request: {why}");
        fails_through_every_name(&r, 500, "model_crashed", &message).await;
        assert_eq!(pids(&r.dir).len(), 12, "each tried twice, on a child each");
        assert_eq!(r.failures(), failures(0, 0, 0, 6, 0), "{plan}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_error_reply_stays_transcription_failed() {
    let opts = Opts {
        env: vec![("FAKE_ASR_PLAN", "failed")],
        ..Opts::default()
    };
    let r = rig("failed", opts);
    let message = "transcription failed: failed: boom";
    fails_through_every_name(&r, 500, "transcription_failed", message).await;
    assert_eq!((runs(&r.dir).len(), pids(&r.dir).len()), (6, 1));
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 6));
    // One lost child and then an error from a live one is not two crashes.
    let opts = Opts {
        env: vec![("FAKE_ASR_PLAN", "crash,failed")],
        ..Opts::default()
    };
    let r = rig("crashfailed", opts);
    assert_error(&post(&r, &[ALIAS]).await, 500, "transcription_failed");
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 1));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_start_and_then_one_lost_child_is_not_two_crashes() {
    let opts = Opts {
        env: vec![
            ("FAKE_ASR_HELLO_PLAN", "ok,error,ok"),
            ("FAKE_ASR_PLAN", "crash"),
        ],
        ..Opts::default()
    };
    let r = rig("startcrash", opts);
    r.engine.load_model(&model_ref(&r.dir)).unwrap();
    // Loaded as far as the scheduler knows, with the child lost while idle.
    let killed = std::process::Command::new("kill")
        .args(["-KILL", &pids(&r.dir)[0].to_string()])
        .status()
        .unwrap();
    assert!(killed.success());
    until("the loss is seen", || r.state() == "failed");
    assert_eq!(r.engine.default_model_state().reason, Some("model_crashed"));
    assert_eq!(r.cohere_active(), Some(false));
    assert_error(&post(&r, &[ALIAS]).await, 500, "transcription_failed");
    assert_eq!((pids(&r.dir).len(), runs(&r.dir).len()), (3, 1));
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 1));
}

#[tokio::test(flavor = "multi_thread")]
async fn whisper_by_name_works_under_a_cohere_default() {
    let r = rig("byname", Opts::default());
    for model in [TURBO, "base"] {
        let a = post(&r, &[("model", model)]).await;
        assert_text(&a, model, "whisper answer");
    }
    // Whisper takes the languages Cohere lacks.
    let a = post(&r, &[("model", TURBO), ("language", "sv")]).await;
    assert_text(&a, TURBO, "whisper answer");
    assert_eq!(r.heard(), [TURBO, "base", TURBO]);
    assert_eq!(pids(&r.dir), Vec::<u64>::new());
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
    assert_eq!(r.state(), "not_loaded");
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelled_and_busy_requests_are_not_failures() {
    let r = rig("busy", Opts::default());
    r.engine.set_deleting(COHERE, true);
    assert_error(&post(&r, &[ALIAS]).await, 409, "model_busy");
    r.engine.set_deleting(COHERE, false);
    assert!(matches!(
        r.engine.run(&request(&r, Arc::new(AtomicBool::new(true)))),
        Err(EngineError::Cancelled)
    ));
    r.untouched();
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_busy_helper_is_a_429_and_not_a_failure() {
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
    for model in EVERY {
        assert_error(&post(&r, &[model]).await, 429, "rate_limit_exceeded");
    }
    assert!(matches!(
        r.engine.run(&request(&r, Arc::default())),
        Err(EngineError::Busy { .. })
    ));
    r.untouched();
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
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
    for model in EVERY {
        let id = submit(&r, &[model]).await;
        assert_eq!(wait_job(&r, &id, "succeeded").await["model"], COHERE);
        let a = get(&r, &format!("/hark/v1/jobs/{id}/result")).await;
        assert_eq!(a.status, StatusCode::OK, "{}", a.body);
        assert_eq!(a.json()["text"], SAID);
    }
    r.untouched();
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_job_chunk_survives_one_crash() {
    let env = vec![("FAKE_ASR_PLAN", "crash,ok")];
    let r = rig(
        "jobcrash",
        Opts {
            env,
            ..Opts::default()
        },
    );
    let id = submit(&r, &[ALIAS]).await;
    wait_job(&r, &id, "succeeded").await;
    let a = get(&r, &format!("/hark/v1/jobs/{id}/result")).await;
    assert_eq!(a.json()["text"], SAID);
    assert_eq!(runs(&r.dir).len(), 2);
    r.untouched();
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
    assert_eq!(back.state(), "ready");
    assert_eq!(pids(&back.dir), Vec::<u64>::new());
    let a = post(&back, &[ALIAS, ("language", "sv")]).await;
    assert_text(&a, "base", "whisper answer");
    assert_text(&post(&back, &[NAMED]).await, COHERE, SAID);
    assert_text(&post(&back, &[CUSTOM]).await, COHERE, SAID);
    assert_eq!(back.failures(), failures(0, 0, 0, 0, 0));
}

#[tokio::test(flavor = "multi_thread")]
async fn cohere_beside_a_whisper_default_fails_without_whisper() {
    let opts = Opts {
        default_model: "base",
        tune: helper_gone,
        ..Opts::default()
    };
    let r = rig("beside", opts);
    for model in [CUSTOM, NAMED] {
        let a = post(&r, &[model]).await;
        assert_error(&a, 503, "model_unavailable");
    }
    r.untouched();
    assert_eq!(r.failures(), failures(0, 0, 2, 0, 0));
    // The default's own state is not Cohere's.
    assert_eq!(r.state(), "not_loaded");
}

#[test]
fn dropping_the_engine_leaves_no_child() {
    let r = rig("dropped", Opts::default());
    let model = model_ref(&r.dir);
    r.engine
        .transcribe(&model, &[0.0; 32_000], &DecodeOptions::default())
        .unwrap();
    let engine = WhisperEngine::with_backend(Whisper::default(), SCHED).with_helper(
        HelperBackend::new(config(&r.dir, &[], &plenty(), patient())),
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
    let status = d.get("/hark/v1/status").json();
    assert_eq!(status["default_model_state"]["state"], "not_loaded");
    // The missing model file answers an alias as it answers any model that is not installed.
    let a = d.transcribe(&wav(1.0), "whisper-1");
    assert_eq!(a.status, 404, "{}", a.body);
    assert_eq!(a.json()["error"]["code"], "model_not_found");

    let d = support::start("asr-back", &engine("base"), &env);
    assert!(!d.log().contains("asr helper"), "{}", d.log());
}

fn helper_gone(c: &mut HelperConfig) {
    c.helper = "/nonexistent/asr-helper".into();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_live_child_serves_whatever_the_free_memory_says() {
    let r = rig("live-child", Opts::default());
    assert_text(&post(&r, &[ALIAS]).await, COHERE, SAID);
    r.free.store(100, Ordering::SeqCst);
    let id = submit(&r, &[ALIAS]).await;
    assert_eq!(wait_job(&r, &id, "succeeded").await["model"], COHERE);
    r.untouched();
}

/// An interactive request for Cohere, as the engine gets it.
fn request(r: &Rig, cancel: Arc<AtomicBool>) -> TranscribeRequest {
    TranscribeRequest {
        id: "r".into(),
        lane: Lane::Interactive,
        model: model_ref(&r.dir),
        audio: Arc::new(vec![0.0; 32_000]),
        opts: DecodeOptions::default(),
        cancel,
    }
}

#[test]
fn a_cancel_stops_a_respawn_and_reaps_the_child() {
    for (var, plan) in [
        ("FAKE_ASR_HELLO_PLAN", "ok,silent,ok"),
        ("FAKE_ASR_WARMUP", "ok,hang,ok"),
    ] {
        let env = [(var, plan), ("FAKE_ASR_PLAN", "crash,ok")];
        let (backend, dir) = loaded("respawn", &env, patient());
        transient(run(&backend, 32_000));
        let abort = AtomicBool::new(false);
        let cancelled = std::sync::OnceLock::new();
        std::thread::scope(|s| {
            s.spawn(|| {
                until("the child is respawned", || {
                    let warming = lines(&dir, "ops.jsonl")
                        .iter()
                        .filter(|o| o["warmup"] == true)
                        .count();
                    pids(&dir).len() == 2 && (var != "FAKE_ASR_WARMUP" || warming == 2)
                });
                cancelled.set(Instant::now()).unwrap();
                abort.store(true, Ordering::SeqCst);
            });
            assert_eq!(
                backend.run(0, &task(32_000), &abort).unwrap_err(),
                ChunkFailure::Aborted
            );
        });
        let took = cancelled.get().expect("a cancel").elapsed();
        assert!(took < STOPPED_WITHIN, "{plan}: {took:?}");
        assert!(!alive(pids(&dir)[1]), "{plan}");
        assert_eq!(text(&run(&backend, 32_000).unwrap()), SAID);
    }
}

#[test]
fn a_cancelled_request_stops_the_respawn_and_is_not_a_failure() {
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
    let request = request(&r, cancel.clone());
    let cancelled = std::sync::OnceLock::new();
    std::thread::scope(|s| {
        s.spawn(|| {
            until("the child is respawned", || pids(&r.dir).len() == 2);
            cancelled.set(Instant::now()).unwrap();
            cancel.store(true, Ordering::SeqCst);
        });
        assert!(matches!(
            r.engine.run(&request),
            Err(EngineError::Cancelled)
        ));
    });
    until("the respawned child is reaped", || !alive(pids(&r.dir)[1]));
    let took = cancelled.get().expect("a cancel").elapsed();
    assert!(took < STOPPED_WITHIN, "{took:?}");
    r.untouched();
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
}

#[test]
fn a_close_stops_a_load_and_a_later_load_works() {
    for (var, plan) in [
        ("FAKE_ASR_HELLO_PLAN", "silent,ok"),
        ("FAKE_ASR_WARMUP", "hang"),
    ] {
        let dir = scratch("closeload");
        let env = [(var, plan)];
        let config = config(&dir, &env, &plenty(), patient());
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
            assert!(started.elapsed() < STOPPED_WITHIN, "{plan}");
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
    let engine = WhisperEngine::with_backend(Whisper::default(), SCHED).with_helper(
        HelperBackend::new(config(&dir, &env, &plenty(), patient())),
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
    assert!(started.elapsed() < STOPPED_WITHIN);
    assert!(!alive(pid));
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
    let a = post(&r, &[ALIAS]).await;
    assert_error(&a, 503, "insufficient_gpu_memory");
    assert_error(&post(&r, &[NAMED]).await, 503, "insufficient_gpu_memory");
    assert_eq!(pids(&r.dir).len(), 1);
    // A later run that fails on a new child is a run failure, not the old refusal.
    free.store(1 << 20, Ordering::SeqCst);
    assert_error(&post(&r, &[NAMED]).await, 500, "transcription_failed");
    assert_eq!(pids(&r.dir).len(), 2);
    r.untouched();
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
    let message = format!("{COHERE} could not be loaded: device_unavailable: no such device");
    fails_through_every_name(&r, 503, "model_unavailable", &message).await;
}

#[test]
fn the_memory_gate_leaves_room_for_the_reserve() {
    let dir = scratch("reserve");
    let free = Arc::new(AtomicU64::new(4111));
    let reserve = Arc::new(AtomicU64::new(1000));
    let mut helper = config(&dir, &[], &free, patient());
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
    assert!(!status.to_string().contains("nonexistent"), "{status}");
    let id = submit(&r, &[NAMED]).await;
    let error = wait_job(&r, &id, "failed").await["error"].clone();
    assert!(!error.as_str().unwrap().contains('/'), "{error}");
}

#[test]
fn a_path_in_the_childs_own_error_is_not_passed_on() {
    let message = ("FAKE_ASR_MESSAGE", "cannot open /srv/models/x.gguf now");
    let dir = scratch("childpath");
    let env = [message, ("FAKE_ASR_HELLO", "error")];
    let helper = config(&dir, &env, &plenty(), patient());
    match HelperBackend::new(helper).load(&model_ref(&dir), 1) {
        Err(EngineError::Load(m)) => assert_eq!(
            m,
            format!("{COHERE}: device_unavailable: cannot open <path> now")
        ),
        other => panic!("{:?}", other.map(|r| r.load_ms)),
    }
    let env = [message, ("FAKE_ASR_PLAN", "failed")];
    let (backend, _dir) = loaded("childpath-run", &env, patient());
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

/// Asked through the API, as a client would.
async fn status(r: &Rig) -> Value {
    let a = get(r, "/hark/v1/status").await;
    assert_eq!(a.status, StatusCode::OK, "{}", a.body);
    a.json()
}

async fn unload(r: &Rig) {
    let path = format!("/hark/v1/models/{COHERE}/unload");
    let request = Request::post(path).header("host", "127.0.0.1:8797");
    let a = send(r, request.body(Body::empty()).unwrap()).await;
    assert_eq!(a.status, StatusCode::OK, "{}", a.body);
}

fn model_state(state: &str) -> Value {
    json!({"state": state, "reason": null, "message": null, "need_mib": null, "free_mib": null})
}

fn waiting(free_mib: u64) -> Value {
    json!({"state": "waiting_for_gpu_memory", "reason": "insufficient_gpu_memory",
        "message": NO_ROOM.replace("100 MiB free", &format!("{free_mib} MiB free")),
        "need_mib": 3112, "free_mib": free_mib})
}

fn failed(reason: &str, message: &str) -> Value {
    json!({"state": "failed", "reason": reason, "message": message,
        "need_mib": null, "free_mib": null})
}

async fn load(r: &Rig) -> Answer {
    let path = format!("/hark/v1/models/{COHERE}/load");
    let request = Request::post(path).header("host", "127.0.0.1:8797");
    send(r, request.body(Body::empty()).unwrap()).await
}

/// Kills the newest child while it is idle and waits until it is dead.
fn kill_child(dir: &Path) {
    let pid = *pids(dir).last().expect("a child");
    let killed = Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .status()
        .unwrap();
    assert!(killed.success());
    until("the child is dead", || !alive(pid));
}

/// The message of a `model_unavailable` reply, without its request id.
fn unavailable_message(a: &Answer) -> String {
    let message = a.json()["error"]["message"].as_str().unwrap().to_string();
    let (text, id) = message.split_once(" (request ").expect("a request id");
    assert!(id.ends_with(')'), "{message}");
    text.to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn loading_a_model_whose_child_is_gone_starts_one_or_says_why() {
    let opts = Opts {
        env: vec![("FAKE_ASR_HELLO_PLAN", "ok,ok,error")],
        ..Opts::default()
    };
    let r = rig("reload", opts);
    assert_eq!(load(&r).await.status, StatusCode::OK);
    kill_child(&r.dir);
    let a = load(&r).await;
    assert_eq!(a.status, StatusCode::OK, "{}", a.body);
    assert_eq!(a.json(), json!({"id": COHERE, "loaded": true}));
    assert_eq!(r.state(), "ready");
    assert_eq!(pids(&r.dir).len(), 2);
    assert!(alive(pids(&r.dir)[1]));
    // A live child is left alone.
    assert_eq!(load(&r).await.status, StatusCode::OK);
    assert_eq!(pids(&r.dir).len(), 2);

    kill_child(&r.dir);
    r.free.store(100, Ordering::SeqCst);
    let a = load(&r).await;
    assert_error(&a, 503, "insufficient_gpu_memory");
    assert_eq!(a.json()["error"]["message"], NO_ROOM);
    assert!(matches!(
        r.engine.preload(&model_ref(&r.dir)),
        Err(EngineError::NoGpuMemory {
            need_mib: 3112,
            free_mib: 100,
            ..
        })
    ));
    assert_eq!(pids(&r.dir).len(), 2);

    r.free.store(4000, Ordering::SeqCst);
    let why = "device_unavailable: no such device";
    let a = load(&r).await;
    assert_error(&a, 503, "model_unavailable");
    assert_eq!(
        unavailable_message(&a),
        format!("{COHERE} could not be loaded: {why}")
    );
    match r.engine.preload(&model_ref(&r.dir)) {
        Err(EngineError::Unavailable { model, why: said }) => {
            assert_eq!((model, said.as_str()), (COHERE, why));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(pids(&r.dir).len(), 4);
    r.untouched();
}

/// Several looks of the self-load.
fn some_ticks() {
    std::thread::sleep(TICK * 15);
}

#[tokio::test(flavor = "multi_thread")]
async fn status_has_the_cohere_counts_and_the_last_failure() {
    let r = rig("status", Opts::default());
    let s = status(&r).await;
    assert_eq!(s["default_model_state"], model_state("not_loaded"));
    assert_eq!(
        s["cohere"],
        json!({"failures": failures(0, 0, 0, 0, 0), "last_failure": null})
    );
    assert_text(&post(&r, &[ALIAS]).await, COHERE, SAID);
    let s = status(&r).await;
    assert_eq!(s["default_model_state"], model_state("ready"));
    assert_eq!(r.cohere_active(), Some(true));
    assert_error(
        &post(&r, &[ALIAS, ("language", "sv")]).await,
        400,
        "unsupported_language",
    );
    let s = status(&r).await;
    assert_eq!(s["cohere"]["failures"], failures(1, 0, 0, 0, 0));
    let last = &s["cohere"]["last_failure"];
    assert_eq!(last.as_object().unwrap().len(), 3, "{last}");
    assert_eq!(last["reason"], "unsupported_language");
    assert_eq!(
        last["message"],
        "cohere-transcribe-2 does not support the language `sv`"
    );
    let time = last["time"].as_str().unwrap();
    let shape: String = time
        .chars()
        .map(|c| if c.is_ascii_digit() { '0' } else { c })
        .collect();
    assert_eq!(shape, "0000-00-00T00:00:00Z", "{time}");
    // An unload through the API is not a failure.
    unload(&r).await;
    assert_eq!(
        status(&r).await["default_model_state"],
        model_state("not_loaded")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cohere_default_reports_loading_then_ready() {
    let opts = Opts {
        env: vec![("FAKE_ASR_HELLO", "held_ok")],
        ..Opts::default()
    };
    let r = rig("loading", opts);
    let engine = r.engine.clone();
    let model = model_ref(&r.dir);
    let load = std::thread::spawn(move || engine.load_model(&model));
    until("the child starts", || pids(&r.dir).len() == 1);
    assert_eq!(
        status(&r).await["default_model_state"],
        model_state("loading")
    );
    assert_ne!(r.cohere_active(), Some(true));
    std::fs::write(r.dir.join("release"), b"").unwrap();
    load.join().unwrap().unwrap();
    assert_eq!(
        status(&r).await["default_model_state"],
        model_state("ready")
    );
    assert_eq!(r.cohere_active(), Some(true));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cohere_default_that_failed_says_so_and_is_not_active() {
    let r = rig(
        "stfailed",
        Opts {
            tune: helper_gone,
            ..Opts::default()
        },
    );
    r.engine.preload(&model_ref(&r.dir)).unwrap_err();
    assert_eq!(
        status(&r).await["default_model_state"],
        failed(
            "model_unavailable",
            "cohere-transcribe-2 could not be loaded: the asr helper is not installed"
        )
    );
    // Loaded, then gone for good: the scheduler counts it, the status does not call it active.
    let env = vec![("FAKE_ASR_PLAN", "crash")];
    let r = rig(
        "stcrash",
        Opts {
            env,
            ..Opts::default()
        },
    );
    assert_error(&post(&r, &[ALIAS]).await, 500, "model_crashed");
    assert_eq!(
        status(&r).await["default_model_state"],
        failed(
            "model_crashed",
            "cohere-transcribe-2 crashed: the asr helper exited during a run"
        )
    );
    assert_eq!(r.cohere_active(), Some(false));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_whisper_default_reports_not_loaded_loading_ready_and_failed() {
    let opts = Opts {
        default_model: "base",
        ..Opts::default()
    };
    let r = rig("stwhisper", opts);
    let state = |s: Value| s["default_model_state"].clone();
    assert_eq!(state(status(&r).await), model_state("not_loaded"));
    let base = ModelRef {
        id: "base",
        path: r.dir.join("models/ggml-base.bin"),
    };
    r.broken.store(true, Ordering::SeqCst);
    r.engine.load_model(&base).unwrap_err();
    assert_eq!(
        state(status(&r).await),
        failed(
            "model_unavailable",
            "could not load model: cannot read <path>"
        )
    );
    r.broken.store(false, Ordering::SeqCst);
    r.hold.store(true, Ordering::SeqCst);
    let (engine, model) = (r.engine.clone(), base.clone());
    let load = std::thread::spawn(move || engine.load_model(&model));
    until("whisper loads", || r.loads.lock().unwrap().len() == 2);
    assert_eq!(state(status(&r).await), model_state("loading"));
    r.hold.store(false, Ordering::SeqCst);
    load.join().unwrap().unwrap();
    assert_eq!(state(status(&r).await), model_state("ready"));
    assert!(r.engine.unload_model("base").unwrap());
    assert_eq!(state(status(&r).await), model_state("not_loaded"));
    // Whisper's own error text is as it was.
    r.broken.store(true, Ordering::SeqCst);
    let a = post(&r, &[ALIAS]).await;
    assert_error(&a, 503, "model_unavailable");
    assert_eq!(
        a.json()["error"]["message"],
        format!("model could not be loaded (request {})", a.request_id)
    );
    assert_eq!(r.failures(), failures(0, 0, 0, 0, 0));
}

fn self_loading(free: u64) -> Opts {
    Opts {
        free: Arc::new(AtomicU64::new(free)),
        self_load: Some(TICK),
        ..Opts::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_default_refused_at_preload_loads_once_there_is_room() {
    let r = rig("self-preload", self_loading(100));
    assert!(matches!(
        r.engine.preload(&model_ref(&r.dir)),
        Err(EngineError::NoGpuMemory { .. })
    ));
    assert_eq!(status(&r).await["default_model_state"], waiting(100));
    some_ticks();
    assert_eq!(pids(&r.dir), Vec::<u64>::new(), "started while refused");
    r.free.store(200, Ordering::SeqCst);
    until("the free memory is seen", || {
        r.engine.default_model_state().free_mib == Some(200)
    });
    assert_eq!(status(&r).await["default_model_state"], waiting(200));
    r.free.store(4000, Ordering::SeqCst);
    until("the child loads by itself", || {
        r.state() == "ready" && r.cohere_active() == Some(true)
    });
    some_ticks();
    assert_eq!((pids(&r.dir).len(), runs(&r.dir).len()), (1, 0));
    assert_eq!(r.cohere_active(), Some(true));
    r.untouched();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_respawn_refused_after_a_crash_happens_once_there_is_room() {
    let mut opts = self_loading(1 << 20);
    opts.env = vec![("FAKE_ASR_PLAN", "crash,ok")];
    let r = rig("self-respawn", opts);
    r.engine.load_model(&model_ref(&r.dir)).unwrap();
    r.free.store(100, Ordering::SeqCst);
    assert_error(&post(&r, &[ALIAS]).await, 503, "insufficient_gpu_memory");
    // The scheduler still counts the model loaded.
    assert_eq!(status(&r).await["default_model_state"], waiting(100));
    assert_eq!(r.cohere_active(), Some(false));
    some_ticks();
    assert_eq!(pids(&r.dir).len(), 1, "started while refused");
    r.free.store(4000, Ordering::SeqCst);
    until("the child is respawned", || r.state() == "ready");
    assert_eq!((pids(&r.dir).len(), runs(&r.dir).len()), (2, 1));
    assert_eq!(r.cohere_active(), Some(true));
    assert_text(&post(&r, &[ALIAS]).await, COHERE, SAID);
    assert_eq!(pids(&r.dir).len(), 2);
    r.untouched();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_default_refused_in_a_request_loads_once_there_is_room() {
    let r = rig("self-request", self_loading(100));
    assert_error(&post(&r, &[ALIAS]).await, 503, "insufficient_gpu_memory");
    r.free.store(4000, Ordering::SeqCst);
    until("the child loads by itself", || r.state() == "ready");
    assert_eq!(pids(&r.dir).len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_does_not_wait_for_the_next_look() {
    let mut opts = self_loading(100);
    opts.self_load = Some(Duration::from_secs(3600));
    let r = rig("self-slow", opts);
    assert_error(&post(&r, &[ALIAS]).await, 503, "insufficient_gpu_memory");
    r.free.store(4000, Ordering::SeqCst);
    assert_text(&post(&r, &[ALIAS]).await, COHERE, SAID);
}

#[test]
fn an_engine_waiting_for_memory_drops_at_once() {
    let dir = scratch("self-idle");
    let free = Arc::new(AtomicU64::new(100));
    let engine =
        WhisperEngine::with_backends(Whisper::default(), Whisper::default(), COHERE, SCHED)
            .with_helper(
                HelperBackend::new(config(&dir, &[], &free, patient())),
                SCHED,
            )
            .with_self_load(Duration::from_secs(60));
    engine.preload(&model_ref(&dir)).unwrap_err();
    assert_eq!(engine.default_model_state().state, "waiting_for_gpu_memory");
    let stopping = Instant::now();
    drop(engine);
    // Below the minute until the next look.
    assert!(stopping.elapsed() < Duration::from_secs(30));
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn nothing_loads_after_an_api_unload_or_during_a_delete() {
    // Refused before it was ever loaded.
    let r = rig("self-unload", self_loading(100));
    r.engine.preload(&model_ref(&r.dir)).unwrap_err();
    unload(&r).await;
    assert_eq!(
        status(&r).await["default_model_state"],
        model_state("not_loaded")
    );
    r.free.store(4000, Ordering::SeqCst);
    some_ticks();
    assert_eq!(pids(&r.dir), Vec::<u64>::new());
    // Loaded, its child lost and the respawn refused.
    let mut opts = self_loading(1 << 20);
    opts.env = vec![("FAKE_ASR_PLAN", "crash")];
    let r = rig("self-unload2", opts);
    r.engine.load_model(&model_ref(&r.dir)).unwrap();
    r.free.store(100, Ordering::SeqCst);
    assert_error(&post(&r, &[ALIAS]).await, 503, "insufficient_gpu_memory");
    unload(&r).await;
    r.free.store(4000, Ordering::SeqCst);
    some_ticks();
    assert_eq!(pids(&r.dir).len(), 1);
    // Being deleted.
    let r = rig("self-delete", self_loading(100));
    r.engine.preload(&model_ref(&r.dir)).unwrap_err();
    r.engine.set_deleting(COHERE, true);
    r.free.store(4000, Ordering::SeqCst);
    some_ticks();
    r.engine.set_deleting(COHERE, false);
    some_ticks();
    assert_eq!(pids(&r.dir), Vec::<u64>::new());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unload_during_a_background_load_still_holds() {
    let mut opts = self_loading(100);
    opts.env = vec![("FAKE_ASR_HELLO", "held_ok")];
    let r = rig("self-race", opts);
    r.engine.preload(&model_ref(&r.dir)).unwrap_err();
    r.free.store(4000, Ordering::SeqCst);
    until("the background load starts", || pids(&r.dir).len() == 1);
    let engine = r.engine.clone();
    let unload = std::thread::spawn(move || engine.unload_model(COHERE));
    std::thread::sleep(TICK * 5);
    std::fs::write(r.dir.join("release"), b"").unwrap();
    assert!(unload.join().unwrap().unwrap(), "it was loaded");
    until("the child is gone", || !alive(pids(&r.dir)[0]));
    some_ticks();
    assert_eq!(pids(&r.dir).len(), 1);
    assert_eq!(r.state(), "not_loaded");
}

#[tokio::test(flavor = "multi_thread")]
async fn only_a_refusal_for_memory_is_retried_and_only_when_asked_to() {
    let mut opts = self_loading(1 << 20);
    opts.env = vec![("FAKE_ASR_HELLO", "error")];
    let r = rig("self-error", opts);
    r.engine.preload(&model_ref(&r.dir)).unwrap_err();
    some_ticks();
    assert_eq!(pids(&r.dir).len(), 1);
    // Without `preload`, and for a whisper default, nothing is looked at.
    let never = Opts {
        free: Arc::new(AtomicU64::new(100)),
        ..Opts::default()
    };
    let mut beside = self_loading(100);
    beside.default_model = "base";
    for (tag, opts) in [("self-off", never), ("self-beside", beside)] {
        let r = rig(tag, opts);
        r.engine.load_model(&model_ref(&r.dir)).unwrap_err();
        r.free.store(4000, Ordering::SeqCst);
        some_ticks();
        assert_eq!(pids(&r.dir), Vec::<u64>::new(), "{tag}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn nothing_loads_in_the_background_once_shutdown_began() {
    let r = rig("self-stop", self_loading(100));
    r.engine.preload(&model_ref(&r.dir)).unwrap_err();
    r.engine.begin_shutdown();
    r.free.store(4000, Ordering::SeqCst);
    some_ticks();
    assert_eq!(pids(&r.dir), Vec::<u64>::new());
    // A request still being drained loads for itself.
    assert_text(&post(&r, &[ALIAS]).await, COHERE, SAID);
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_the_engine_stops_a_background_load() {
    let r = rig("self-drop", Opts::default());
    let env = [("FAKE_ASR_HELLO", "held")];
    let engine =
        WhisperEngine::with_backends(Whisper::default(), Whisper::default(), COHERE, SCHED)
            .with_helper(
                HelperBackend::new(config(&r.dir, &env, &r.free, patient())),
                SCHED,
            )
            .with_self_load(TICK);
    r.free.store(100, Ordering::SeqCst);
    engine.preload(&model_ref(&r.dir)).unwrap_err();
    r.free.store(4000, Ordering::SeqCst);
    until("the background load starts", || pids(&r.dir).len() == 1);
    let pid = pids(&r.dir)[0];
    let stopping = Instant::now();
    drop(engine);
    assert!(stopping.elapsed() < STOPPED_WITHIN);
    assert!(!alive(pid));
}

/// Runs as its own process: the daemon's signal handlers are process wide.
#[test]
#[ignore = "run by a_stopping_daemon_loads_nothing_in_the_background"]
fn stopping_daemon() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let shutdown = Shutdown::install().unwrap();
        let r = rig("self-signal", self_loading(100));
        r.engine.preload(&model_ref(&r.dir)).unwrap_err();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let server = tokio::spawn(serve_on(listener, r.state.clone(), shutdown));
        let signalled = std::process::Command::new("kill")
            .args(["-TERM", &std::process::id().to_string()])
            .status()
            .unwrap();
        assert!(signalled.success());
        server.await.unwrap().unwrap();
        r.free.store(4000, Ordering::SeqCst);
        some_ticks();
        assert_eq!(pids(&r.dir), Vec::<u64>::new());
    });
}

#[test]
fn a_stopping_daemon_loads_nothing_in_the_background() {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "stopping_daemon", "--ignored"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("1 passed"), "{text}");
}

/// Keeps every log line of the test binary once one test asks for it.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Log {
    fn warnings(&self, about: &str) -> Vec<String> {
        String::from_utf8_lossy(&self.0.lock().unwrap())
            .lines()
            .filter(|l| l.contains("WARN") && l.contains(about))
            .map(str::to_string)
            .collect()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn every_failed_cohere_request_logs_one_warning_with_its_reason() {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::set_global_default(subscriber).unwrap();
    let opts = Opts {
        free: Arc::new(AtomicU64::new(100)),
        ..Opts::default()
    };
    let r = rig("logged", opts);
    for (language, code) in [
        ("en", "insufficient_gpu_memory"),
        ("sv", "unsupported_language"),
    ] {
        let a = post(&r, &[ALIAS, ("language", language)]).await;
        let lines = log.warnings(&a.request_id);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("cohere request failed"), "{lines:?}");
        assert!(lines[0].contains(code), "{lines:?}");
    }
    let id = submit(&r, &[ALIAS]).await;
    wait_job(&r, &id, "failed").await;
    let lines = log.warnings("cohere request failed");
    let of_job: Vec<_> = lines.iter().filter(|l| l.contains(&id)).collect();
    assert_eq!(of_job.len(), 1, "{lines:?}");
}
