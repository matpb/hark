use std::sync::mpsc::{self, Receiver, Sender};

use super::*;
#[cfg(target_os = "linux")]
use crate::asr_helper::tests::{HeldGate, WAIT as HELPER_WAIT, lose_child, pids, until};
#[cfg(target_os = "linux")]
use crate::asr_helper::{HelperConfig, Timing};
use crate::scheduler::LastError;
use crate::scheduler::{ChunkFailure, LoadReport};
use std::time::Instant;

/// The bound of a wait for an event; generous, for a loaded machine.
const WAIT: Duration = Duration::from_secs(30);
#[cfg(target_os = "linux")]
const COHERE: &str = "cohere-transcribe-2";

struct Gate {
    entered: Sender<()>,
    release: Receiver<()>,
}

impl Gate {
    /// The gate to plant, the signal that it was reached, and the handle that opens it.
    fn new() -> (Gate, Receiver<()>, Sender<()>) {
        let (entered, seen) = mpsc::channel();
        let (open, release) = mpsc::channel();
        (Gate { entered, release }, seen, open)
    }

    fn wait(slot: &Mutex<Option<Gate>>) {
        let gate = slot.lock().unwrap().take();
        if let Some(g) = gate {
            g.entered.send(()).unwrap();
            g.release.recv_timeout(WAIT).expect("the gate opens");
        }
    }
}

#[derive(Default)]
struct Fake {
    events: Mutex<Vec<String>>,
    load_gate: Mutex<Option<Gate>>,
    run_gate: Mutex<Option<Gate>>,
    no_room: AtomicBool,
    lose_states: AtomicBool,
    says: Vec<Segment>,
}

impl Fake {
    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }

    fn push(&self, e: String) {
        self.events.lock().unwrap().push(e);
    }
}

impl Backend for Fake {
    fn load(&self, m: &ModelRef, states: usize) -> Result<LoadReport, EngineError> {
        Gate::wait(&self.load_gate);
        self.push(format!("load {}", m.id));
        if self.no_room.load(Ordering::SeqCst) {
            return Err(EngineError::NoGpuMemory {
                model: m.id.into(),
                need_mib: 4063,
                free_mib: 900,
            });
        }
        Ok(LoadReport {
            load_ms: 7,
            states,
            vram_per_state_mib: None,
            fell_back: None,
        })
    }
    fn unload(&self) {
        self.push("unload".into());
    }
    fn park(&self) {
        self.push("park".into());
    }
    fn evict(&self, id: &str) {
        self.push(format!("evict {id}"));
    }
    fn drop_active(&self) {
        self.push("drop_active".into());
    }
    fn run(
        &self,
        _state: usize,
        _task: &ChunkTask,
        _abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure> {
        Gate::wait(&self.run_gate);
        if self.lose_states.load(Ordering::SeqCst) {
            return Err(ChunkFailure::StateLost("gone".into()));
        }
        Ok(ChunkOut {
            segments: self.says.clone(),
            detected: None,
        })
    }
}

fn model(id: &'static str) -> ModelRef {
    ModelRef {
        id,
        path: format!("/models/{id}.bin").into(),
    }
}

fn pinned(primary: Fake, guests: Fake) -> WhisperEngine<Fake> {
    WhisperEngine::with_backends(
        primary,
        guests,
        "base",
        SchedulerConfig {
            states: 1,
            max_interactive_waiting: 8,
        },
    )
}

fn guest_backend(e: &WhisperEngine<Fake>) -> &Fake {
    e.guests.as_ref().expect("pinned").backend()
}

fn say(e: &WhisperEngine<Fake>, id: &'static str) -> Result<Transcription, EngineError> {
    e.transcribe(&model(id), &vec![0.0; 32_000], &DecodeOptions::default())
}

fn resident(e: &WhisperEngine<Fake>) -> Vec<(String, bool)> {
    e.status()
        .models
        .into_iter()
        .map(|m| (m.id, m.active))
        .collect()
}

fn entry(id: &str) -> (String, bool) {
    (id.to_string(), true)
}

fn until_resident(e: &WhisperEngine<Fake>, want: &[(String, bool)]) {
    let end = Instant::now() + WAIT;
    while resident(e) != want {
        assert!(Instant::now() < end, "still {:?}", resident(e));
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Waits for `want` to be recorded: a model leaves the status before the backend is told.
fn until_event(backend: &Fake, want: &str) {
    let end = Instant::now() + WAIT;
    while !backend.events().iter().any(|e| e == want) {
        assert!(Instant::now() < end, "no {want}: {:?}", backend.events());
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// An engine whose helper is the fake program, with a model file for it under a fresh dir.
#[cfg(target_os = "linux")]
fn with_fake_helper(e: WhisperEngine<Fake>, tag: &str) -> (WhisperEngine<Fake>, ModelRef) {
    crate::require::python3();
    let dir = std::env::temp_dir().join(format!("hark-engine-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cohere.gguf");
    std::fs::write(&path, b"x").unwrap();
    let helper = HelperBackend::new(HelperConfig {
        helper: concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/fake-asr-helper.py"
        )
        .into(),
        device: Some("cpu".into()),
        device_ordinal: 0,
        timing: Timing::default(),
        free_mib: Box::new(|| None),
        reserve_mib: Box::new(|| 0),
        default_model: None,
        env: Vec::new(),
    });
    let cfg = SchedulerConfig {
        states: 2,
        max_interactive_waiting: 8,
    };
    let model = ModelRef {
        id: "cohere-transcribe-2",
        path,
    };
    (e.with_helper(helper, cfg), model)
}

#[cfg(target_os = "linux")]
#[test]
fn a_cohere_default_keeps_the_helper_while_whisper_idles_out() {
    let cfg = SchedulerConfig {
        states: 1,
        max_interactive_waiting: 8,
    };
    let e =
        WhisperEngine::with_backends(Fake::default(), Fake::default(), "cohere-transcribe-2", cfg);
    let (e, cohere) = with_fake_helper(e, "pin");
    assert!(e.guests.is_none());
    // The reference: what an unpinned engine does with whisper under the same limits.
    let unpinned = WhisperEngine::with_backend(Fake::default(), cfg);
    for engine in [&e, &unpinned] {
        engine.configure_residency(2, Some(Duration::from_millis(100)));
    }
    e.preload(&cohere).unwrap();
    for engine in [&e, &unpinned] {
        say(engine, "base").unwrap();
    }
    until_resident(&e, &[entry("cohere-transcribe-2")]);
    until_resident(&unpinned, &[]);
    // The helper was last used before whisper was, so its limit would have passed first.
    for engine in [&e, &unpinned] {
        until_event(engine.sched.backend(), "drop_active");
    }
    assert_eq!(resident(&e), [entry("cohere-transcribe-2")]);
    assert_eq!(e.sched.backend().events()[0], "load base");
    assert_eq!(
        e.sched.backend().events(),
        unpinned.sched.backend().events()
    );
    assert!(!e.status().degraded);
}

#[cfg(target_os = "linux")]
#[test]
fn beside_a_whisper_default_the_helper_idles_out_and_admin_calls_reach_it() {
    let (e, cohere) = with_fake_helper(pinned(Fake::default(), Fake::default()), "idle");
    e.load_model(&model("base")).unwrap();
    let slots = e.status().running.len();
    // No idle limit while something has to stay resident between two calls.
    e.configure_residency(2, None);
    e.load_model(&cohere).unwrap();
    assert_eq!(resident(&e), [entry("base"), entry("cohere-transcribe-2")]);
    assert_eq!(
        e.status().running.len(),
        slots,
        "an idle helper slot is not listed"
    );
    e.configure_residency(2, Some(Duration::from_millis(200)));
    until_resident(&e, &[entry("base")]);
    e.configure_residency(2, None);
    e.load_model(&cohere).unwrap();
    assert!(matches!(e.unload_model("cohere-transcribe-2"), Ok(true)));
    until_resident(&e, &[entry("base")]);
    e.set_deleting("cohere-transcribe-2", true);
    assert!(matches!(
        e.load_model(&cohere),
        Err(EngineError::ModelBusy(id)) if id == "cohere-transcribe-2"
    ));
    e.set_deleting("cohere-transcribe-2", false);
    e.load_model(&cohere).unwrap();
}

#[test]
fn scheduler_limits_pass_the_config_on_and_zero_means_never() {
    let mut cfg = Config::default().engine;
    (cfg.max_loaded_models, cfg.idle_unload_secs) = (3, 0);
    cfg.recycle_after_chunks = 0;
    let never = Limits {
        max_loaded: 3,
        idle: None,
        recycle_after: 0,
        recycle_quiet: Duration::ZERO,
    };
    assert_eq!(scheduler_limits(&cfg, false, true), never);
    for n in [1, 7, 1_000_000_000] {
        (cfg.idle_unload_secs, cfg.recycle_after_chunks) = (n, n);
        let given = Limits {
            idle: Some(Duration::from_secs(n)),
            recycle_after: n,
            ..never
        };
        assert_eq!(scheduler_limits(&cfg, false, true), given);
        let cpu = Limits {
            recycle_after: 0,
            ..given
        };
        assert_eq!(scheduler_limits(&cfg, false, false), cpu);
        let pinned = Limits {
            recycle_quiet: Duration::from_secs(60),
            ..given
        };
        assert_eq!(scheduler_limits(&cfg, true, true), pinned);
    }
}

#[test]
fn the_limits_reach_the_schedulers_that_apply_them() {
    let limits = Limits {
        max_loaded: 3,
        idle: Some(Duration::from_secs(90)),
        recycle_after: 7,
        recycle_quiet: Duration::from_secs(60),
    };
    let e = pinned(Fake::default(), Fake::default());
    e.apply_limits(limits);
    let primary = (1, None, 7, Duration::from_secs(60));
    assert_eq!(e.sched.limits(), primary);
    let guests = (2, limits.idle, 0, Duration::ZERO);
    assert_eq!(e.guests.as_ref().unwrap().limits(), guests);
    let e = WhisperEngine::with_backend(
        Fake::default(),
        SchedulerConfig {
            states: 1,
            max_interactive_waiting: 8,
        },
    );
    e.apply_limits(limits);
    let all = (3, limits.idle, 7, Duration::from_secs(60));
    assert_eq!(e.sched.limits(), all);
}

#[cfg(target_os = "linux")]
#[test]
fn from_config_gives_the_schedulers_the_idle_limit_and_the_pinned_quiet_time() {
    let mut cfg = Config::default();
    cfg.engine.device = Device::Cpu;
    cfg.vad.enabled = false;
    let registry = Registry::new(Vec::new(), Default::default());
    let minute = Duration::from_secs(60);
    for (secs, idle) in [(0, None), (1234, Some(Duration::from_secs(1234)))] {
        cfg.engine.idle_unload_secs = secs;
        for (default, pin, primary_idle, quiet, helper_idle) in [
            ("large-v3-turbo", true, None, minute, idle),
            ("large-v3-turbo", false, idle, Duration::ZERO, idle),
            ("cohere-transcribe-2", true, idle, Duration::ZERO, None),
        ] {
            cfg.engine.default_model = default.into();
            cfg.engine.pin_default_model = pin;
            let e = WhisperEngine::from_config(&cfg, &registry);
            let case = format!("{default} {pin} {secs}");
            let (_, got_idle, _, got_quiet) = e.sched.limits();
            assert_eq!((got_idle, got_quiet), (primary_idle, quiet), "{case}");
            if let Some(guests) = &e.guests {
                assert_eq!(guests.limits().1, idle, "{case}");
            }
            let helper = e.helper.as_ref().unwrap();
            assert_eq!(helper.sched.limits().1, helper_idle, "{case}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn from_config_puts_whisper_beside_a_cohere_default() {
    let mut cfg = Config::default();
    cfg.engine.device = Device::Cpu;
    cfg.vad.enabled = false;
    let registry = Registry::new(Vec::new(), Default::default());
    for (default, pin, guests, pinned_id) in [
        (
            "cohere-transcribe-2",
            true,
            false,
            Some("cohere-transcribe-2"),
        ),
        ("cohere-transcribe-2", false, false, None),
        ("large-v3-turbo", true, true, Some("large-v3-turbo")),
        ("large-v3-turbo", false, false, None),
    ] {
        cfg.engine.default_model = default.into();
        cfg.engine.pin_default_model = pin;
        let e = WhisperEngine::from_config(&cfg, &registry);
        assert_eq!(e.guests.is_some(), guests, "{default} {pin}");
        assert_eq!(e.pinned_id, pinned_id, "{default} {pin}");
        assert!(e.helper.is_some());
        let need = &e.sched.backend().shared.primary_need_mib;
        assert_eq!(need.load(Ordering::SeqCst), 0, "{default} {pin}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn from_config_self_loads_only_a_pinned_preloaded_cohere_default() {
    let mut cfg = Config::default();
    cfg.engine.device = Device::Cpu;
    cfg.vad.enabled = false;
    let registry = Registry::new(Vec::new(), Default::default());
    for (default, pin, preload, on) in [
        ("cohere-transcribe-2", true, true, true),
        ("cohere-transcribe-2", true, false, false),
        ("cohere-transcribe-2", false, true, false),
        ("large-v3-turbo", true, true, false),
    ] {
        cfg.engine.default_model = default.into();
        cfg.engine.pin_default_model = pin;
        cfg.engine.preload = preload;
        let e = WhisperEngine::from_config(&cfg, &registry);
        let helper = e.helper.as_ref().unwrap();
        assert_eq!(helper.self_load.is_some(), on, "{default} {pin} {preload}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn the_helper_is_told_the_default_and_what_a_pinned_whisper_still_needs() {
    let dir = std::env::temp_dir().join(format!("hark-engine-{}-reserve", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ggml-large-v3-turbo.bin"), b"x").unwrap();
    let mut cfg = Config::default();
    cfg.engine.device = Device::Cpu;
    cfg.engine.states = 2;
    cfg.vad.enabled = false;
    let registry = Registry::new(vec![dir.clone()], Default::default());
    for (default, pin, reserve) in [
        ("large-v3-turbo", true, 2000),
        ("large-v3-turbo", false, 0),
        ("cohere-transcribe-2", true, 0),
        ("cohere-transcribe-2", false, 0),
    ] {
        cfg.engine.default_model = default.into();
        cfg.engine.pin_default_model = pin;
        let e = WhisperEngine::from_config(&cfg, &registry);
        let helper = e.helper.as_ref().unwrap().sched.backend();
        assert_eq!(helper.default_model(), Some(default));
        assert_eq!(helper.reserve_mib(), reserve, "{default} {pin}");
        let shared = &e.sched.backend().shared;
        shared.primary_resident.store(true, Ordering::SeqCst);
        assert_eq!(helper.reserve_mib(), 0, "{default} {pin}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn corrections_reach_every_format() {
    let word = |w: &str, start: f64, end: f64| pipeline::Word {
        word: w.into(),
        start,
        end,
    };
    let said = Segment {
        id: 0,
        seek_cs: 0,
        start: 0.0,
        end: 1.5,
        text: " Open okpi now".into(),
        tokens: Vec::new(),
        avg_logprob: 0.0,
        no_speech_prob: 0.0,
        words: vec![
            word("Open", 0.0, 0.5),
            word("okpi", 0.5, 1.0),
            word("now", 1.0, 1.5),
        ],
    };
    let e = WhisperEngine::with_backend(
        Fake {
            says: vec![said],
            ..Fake::default()
        },
        SchedulerConfig {
            states: 1,
            max_interactive_waiting: 8,
        },
    );
    let opts = DecodeOptions {
        corrections: vec![("OKPI".into(), "OKAPI".into())],
        ..DecodeOptions::default()
    };
    let audio = vec![0.0; 32_000];
    let out = e.transcribe(&model("base"), &audio, &opts).unwrap();
    // The json and text formats are both this string.
    assert_eq!(out.text(), "Open OKAPI now");
    let both = ["word".to_string(), "segment".to_string()];
    let v = crate::format::verbose_json(&out, 2.0, 0.0, &both);
    assert_eq!(v["text"], "Open OKAPI now");
    assert_eq!(v["segments"][0]["text"], " Open OKAPI now");
    assert_eq!(
        v["words"],
        serde_json::json!([
            {"word": "Open", "start": 0.0, "end": 0.5},
            {"word": "OKAPI", "start": 0.5, "end": 1.0},
            {"word": "now", "start": 1.0, "end": 1.5},
        ])
    );
    assert_eq!(
        crate::format::render_srt(&out.segments),
        "1\n00:00:00,000 --> 00:00:01,500\nOpen OKAPI now\n\n"
    );
    assert_eq!(
        crate::format::render_vtt(&out.segments),
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nOpen OKAPI now\n\n"
    );

    let plain = e
        .transcribe(&model("base"), &audio, &DecodeOptions::default())
        .unwrap();
    assert_eq!(plain.text(), "Open okpi now");
    assert_eq!(plain.segments[0].words[1].word, "okpi");

    // A job chunk stays as decoded; the job corrects once, when it is assembled.
    let chunk = JobChunk {
        job_id: "job".into(),
        index: 0,
        last: true,
        model: model("base"),
        audio: Arc::new(audio),
        span: Span {
            start: 0,
            end: 32_000,
        },
        opts: Arc::new(opts),
        language: None,
        cancel: Arc::new(AtomicBool::new(false)),
    };
    let done = e.run_job_chunk(&chunk).unwrap();
    assert_eq!(done.segments[0].text, " Open okpi now");
}

#[test]
fn a_guest_runs_beside_the_busy_default_which_stays_active() {
    let (run_gate, running, finish) = Gate::new();
    let (load_gate, loading, loaded) = Gate::new();
    let e = pinned(
        Fake {
            run_gate: Mutex::new(Some(run_gate)),
            ..Fake::default()
        },
        Fake {
            load_gate: Mutex::new(Some(load_gate)),
            ..Fake::default()
        },
    );
    e.preload(&model("base")).unwrap();
    std::thread::scope(|s| {
        let default = s.spawn(|| say(&e, "base"));
        running.recv_timeout(WAIT).unwrap();
        assert_eq!(resident(&e), [entry("base")]);
        let guest = s.spawn(|| say(&e, "small"));
        loading.recv_timeout(WAIT).unwrap();
        assert_eq!(resident(&e), [entry("base")]);
        loaded.send(()).unwrap();
        guest.join().unwrap().unwrap();
        assert!(!default.is_finished(), "the default is still decoding");
        let status = e.status();
        assert_eq!(resident(&e), [entry("base"), entry("small")]);
        assert_eq!(status.models[0].chunks_since_recycle, Some(0));
        assert_eq!(status.models[1].chunks_since_recycle, None);
        assert_eq!(status.models[1].recycles, None);
        let running: Vec<_> = status
            .running
            .iter()
            .map(|r| (r.state, r.status, r.model.clone()))
            .collect();
        assert_eq!(
            running,
            [(0, "running", Some("base".to_string())), (1, "idle", None)]
        );
        finish.send(()).unwrap();
        default.join().unwrap().unwrap();
    });
    assert_eq!(resident(&e), [entry("base"), entry("small")]);
    // The order matters here: each side releases the device before its first load.
    assert_eq!(e.sched.backend().events(), ["unload", "load base"]);
    assert_eq!(guest_backend(&e).events(), ["unload", "load small"]);
}

#[test]
fn an_idle_guest_leaves_and_the_pinned_default_stays() {
    let e = pinned(Fake::default(), Fake::default());
    e.configure_residency(1, Some(Duration::from_millis(40)));
    e.preload(&model("base")).unwrap();
    say(&e, "small").unwrap();
    // The default was last used before the guest, so its limit would have passed first.
    until_event(guest_backend(&e), "drop_active");
    assert_eq!(resident(&e), [entry("base")]);
}

#[test]
fn max_loaded_models_counts_the_default_and_always_leaves_room_for_one_other() {
    for (max_loaded, want) in [(1, 1), (2, 1), (3, 2)] {
        let e = pinned(Fake::default(), Fake::default());
        e.configure_residency(max_loaded, None);
        e.preload(&model("base")).unwrap();
        for id in ["small", "medium", "large-v3"] {
            say(&e, id).unwrap();
        }
        let ids: Vec<_> = resident(&e).into_iter().map(|m| m.0).collect();
        assert_eq!(ids[0], "base", "{ids:?}");
        assert_eq!(ids[1], "large-v3", "{ids:?}");
        assert_eq!(ids.len(), 1 + want, "{max_loaded}: {ids:?}");
        let before = resident(&e);
        say(&e, "base").unwrap();
        assert_eq!(resident(&e), before);
    }
}

#[test]
fn a_guest_refused_for_gpu_memory_leaves_the_default_alone() {
    let e = pinned(
        Fake::default(),
        Fake {
            no_room: AtomicBool::new(true),
            ..Fake::default()
        },
    );
    e.preload(&model("base")).unwrap();
    let want = "not enough free GPU memory to load small beside the default model: needs about 4063 MiB, 900 MiB free; try again later or use the default model";
    for err in [
        say(&e, "small").unwrap_err(),
        e.load_model(&model("small")).unwrap_err(),
    ] {
        assert!(matches!(err, EngineError::NoGpuMemory { .. }), "{err:?}");
        assert_eq!(err.to_string(), want);
    }
    let status = e.status();
    assert!(!status.degraded);
    assert_eq!(status.last_error.unwrap().message, want);
    assert_eq!(resident(&e), [entry("base")]);
    say(&e, "base").unwrap();
    assert_eq!(resident(&e), [entry("base")]);
}

#[test]
fn a_guest_losing_its_states_never_changes_the_default() {
    let e = pinned(
        Fake::default(),
        Fake {
            lose_states: AtomicBool::new(true),
            ..Fake::default()
        },
    );
    e.preload(&model("base")).unwrap();
    let before = e.status().models.remove(0);
    match say(&e, "small") {
        Err(EngineError::Run(m)) => {
            assert_eq!(m, "not enough memory for this model, try a smaller one")
        }
        other => panic!("{other:?}"),
    }
    until_resident(&e, &[entry("base")]);
    let status = e.status();
    assert_eq!(status.models[0].states, before.states);
    assert_eq!(status.models[0].load_ms, before.load_ms);
    assert!(!status.degraded);
    say(&e, "base").unwrap();
    assert_eq!(resident(&e), [entry("base")]);
}

#[test]
fn unload_and_delete_reach_the_scheduler_that_holds_the_model() {
    let e = pinned(Fake::default(), Fake::default());
    e.preload(&model("base")).unwrap();
    say(&e, "small").unwrap();
    e.set_deleting("small", true);
    assert!(matches!(
        say(&e, "small"),
        Err(EngineError::ModelBusy(id)) if id == "small"
    ));
    say(&e, "base").unwrap();
    e.set_deleting("small", false);
    assert!(e.unload_model("small").unwrap());
    assert_eq!(resident(&e), [entry("base")]);
    say(&e, "small").unwrap();
    assert!(e.unload_model("base").unwrap(), "an admin may unload it");
    assert_eq!(resident(&e), [entry("small")]);
    assert!(!e.unload_model("medium").unwrap());
    e.set_deleting("base", true);
    assert!(matches!(say(&e, "base"), Err(EngineError::ModelBusy(_))));
}

#[test]
fn a_gone_guest_dispatcher_makes_status_degraded() {
    let e = pinned(Fake::default(), Fake::default());
    e.preload(&model("base")).unwrap();
    assert!(!e.status().degraded);
    e.guests.as_ref().unwrap().stop_dispatcher();
    assert!(e.status().degraded);
    say(&e, "base").unwrap();
}

#[test]
fn without_pinning_one_scheduler_takes_every_model() {
    let e = WhisperEngine::with_backend(
        Fake::default(),
        SchedulerConfig {
            states: 1,
            max_interactive_waiting: 8,
        },
    );
    say(&e, "base").unwrap();
    say(&e, "small").unwrap();
    assert_eq!(resident(&e), [entry("small")]);
}

#[test]
fn merged_status_renumbers_states_sums_counts_and_keeps_the_newer_error() {
    let row = |state| crate::scheduler::RunningStatus {
        state,
        status: "idle",
        lane: None,
        request_id: None,
        model: None,
        chunk: None,
    };
    let error = |message: &str, time: &str| {
        Some(LastError {
            message: message.into(),
            time: time.into(),
        })
    };
    let side = |running: Vec<usize>, n: usize, last_error| StatusReport {
        running: running.into_iter().map(row).collect(),
        queues: crate::scheduler::QueueDepths {
            interactive: n,
            batch: n + 1,
            live: n + 2,
        },
        aborted_chunks: n as u64,
        recycle_failures: n as u64,
        last_error,
        ..StatusReport::default()
    };
    // The primary's state 0 was retired, so only state 1 is listed.
    let mut merged = side(vec![1], 1, error("old", "2026-01-01T00:00:00Z"));
    merge_guests(
        &mut merged,
        side(vec![0, 1], 2, error("new", "2026-01-01T00:00:01Z")),
    );
    let states: Vec<_> = merged.running.iter().map(|r| r.state).collect();
    assert_eq!(states, [1, 2, 3]);
    let q = &merged.queues;
    assert_eq!((q.interactive, q.batch, q.live), (3, 5, 7));
    assert_eq!(merged.aborted_chunks, 3);
    assert_eq!(merged.recycle_failures, 1);
    assert_eq!(merged.last_error.as_ref().unwrap().message, "new");
    merge_guests(
        &mut merged,
        side(vec![], 0, error("older", "2025-01-01T00:00:00Z")),
    );
    assert_eq!(merged.last_error.unwrap().message, "new");
}

/// A pinned Cohere default over the fake helper, with the self-load running and a memory gate
/// the test can hold.
#[cfg(target_os = "linux")]
fn held_cohere(tag: &str) -> (WhisperEngine<Fake>, ModelRef, PathBuf, HeldGate) {
    crate::require::python3();
    let dir = std::env::temp_dir().join(format!("hark-engine-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cohere.gguf");
    std::fs::write(&path, b"x").unwrap();
    let gate = HeldGate::new(1 << 20);
    let helper = HelperBackend::new(HelperConfig {
        helper: concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/fake-asr-helper.py"
        )
        .into(),
        device: Some("cpu".into()),
        device_ordinal: 0,
        timing: Timing::default(),
        free_mib: gate.free_mib(),
        reserve_mib: Box::new(|| 0),
        default_model: None,
        env: vec![("FAKE_ASR_DIR".to_string(), dir.display().to_string())],
    });
    let cfg = SchedulerConfig {
        states: 1,
        max_interactive_waiting: 8,
    };
    let engine = WhisperEngine::with_backends(Fake::default(), Fake::default(), COHERE, cfg)
        .with_helper(helper, cfg)
        .with_self_load(Duration::from_millis(20));
    let model = ModelRef { id: COHERE, path };
    (engine, model, dir, gate)
}

#[cfg(target_os = "linux")]
fn helper_of(e: &WhisperEngine<Fake>) -> &HelperBackend {
    e.helper.as_ref().expect("a helper").sched.backend()
}

#[cfg(target_os = "linux")]
fn say_cohere(e: &WhisperEngine<Fake>, m: &ModelRef) -> Result<Transcription, EngineError> {
    e.transcribe(m, &vec![0.0; 32_000], &DecodeOptions::default())
}

/// Resident, its child lost and the restart refused: `act` arrives while the self-load's
/// restart is in the memory gate, which then refuses it.
#[cfg(target_os = "linux")]
fn during_a_self_revive(
    tag: &str,
    act: impl FnOnce(&WhisperEngine<Fake>) + Send,
) -> (WhisperEngine<Fake>, PathBuf, HeldGate) {
    let (e, cohere, dir, gate) = held_cohere(tag);
    e.load_model(&cohere).unwrap();
    lose_child(helper_of(&e), &dir);
    gate.free.store(100, Ordering::SeqCst);
    say_cohere(&e, &cohere).unwrap_err();
    assert!(helper_of(&e).waiting_for_memory());
    let (entered, answer) = gate.hold();
    gate.free.store(4000, Ordering::SeqCst);
    entered
        .recv_timeout(HELPER_WAIT)
        .expect("the self-load's restart is in the gate");
    gate.free.store(100, Ordering::SeqCst);
    std::thread::scope(|s| {
        let acting = s.spawn(|| act(&e));
        until("the close is asked for", || {
            helper_of(&e).closing() || acting.is_finished()
        });
        answer.send(100).unwrap();
        acting.join().unwrap();
    });
    (e, dir, gate)
}

/// Memory frees: the self-load has nothing to load and no child was started after `starts`.
#[cfg(target_os = "linux")]
fn nothing_loads(e: &WhisperEngine<Fake>, dir: &std::path::Path, gate: &HeldGate, starts: usize) {
    assert!(!helper_of(e).waiting_for_memory());
    gate.free.store(4000, Ordering::SeqCst);
    assert!(helper_of(e).refused_model_with_room().is_none());
    assert_eq!(pids(dir).len(), starts);
}

#[cfg(target_os = "linux")]
#[test]
fn a_cohere_default_reports_loading_until_refused_then_keeps_waiting() {
    let (e, cohere, dir, gate) = held_cohere("stload");
    let (entered, answer) = gate.hold();
    std::thread::scope(|s| {
        // Holds the load back before it reaches the helper.
        let turn = e.cohere_turn();
        let loading = s.spawn(|| e.load_model(&cohere));
        until("the load is asked for", || {
            e.default_load.pending.load(Ordering::SeqCst) > 0
        });
        assert_eq!(e.default_model_state().state, "loading");
        drop(turn);
        entered
            .recv_timeout(HELPER_WAIT)
            .expect("the load's start is in the gate");
        assert_eq!(e.default_model_state().state, "loading");
        // The self-load looks at the same gate; it finds no room either.
        gate.free.store(100, Ordering::SeqCst);
        answer.send(100).unwrap();
        assert!(loading.join().unwrap().is_err());
    });
    assert_eq!(e.default_model_state().state, "waiting_for_gpu_memory");
    // The periodic retry finds room; the look of its own start is held, then refuses.
    let (entered, answer) = gate.hold();
    gate.free.store(4000, Ordering::SeqCst);
    entered
        .recv_timeout(HELPER_WAIT)
        .expect("the retry's start is in the gate");
    assert_eq!(e.default_model_state().state, "waiting_for_gpu_memory");
    gate.free.store(100, Ordering::SeqCst);
    answer.send(100).unwrap();
    assert_eq!(pids(&dir), Vec::<u64>::new());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn an_unload_during_a_self_revive_ends_the_wait_for_memory() {
    let (e, dir, gate) = during_a_self_revive("unrevive", |e| {
        assert!(e.unload_model(COHERE).unwrap(), "it was resident");
    });
    nothing_loads(&e, &dir, &gate, 1);
    assert_eq!(e.default_model_state().state, "not_loaded");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn a_delete_during_a_self_revive_ends_the_wait_for_memory() {
    let (e, dir, gate) = during_a_self_revive("delrevive", |e| e.set_deleting(COHERE, true));
    // Returns once the supervisor is past the refused restart.
    helper_of(&e).revive();
    nothing_loads(&e, &dir, &gate, 1);
    e.set_deleting(COHERE, false);
    nothing_loads(&e, &dir, &gate, 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn an_unload_during_a_refused_request_load_ends_the_wait_for_memory() {
    let (e, cohere, dir, gate) = held_cohere("unrequest");
    gate.free.store(100, Ordering::SeqCst);
    e.preload(&cohere).unwrap_err();
    assert!(helper_of(&e).waiting_for_memory());
    let (entered, answer) = gate.hold();
    std::thread::scope(|s| {
        let request = s.spawn(|| say_cohere(&e, &cohere));
        entered
            .recv_timeout(HELPER_WAIT)
            .expect("the request's load is in the gate");
        let unload = s.spawn(|| e.unload_model(COHERE));
        until("the unload forgets the wait", || {
            !helper_of(&e).waiting_for_memory()
        });
        answer.send(100).unwrap();
        assert!(matches!(
            request.join().unwrap(),
            Err(EngineError::NoGpuMemory { .. })
        ));
        assert!(!unload.join().unwrap().unwrap(), "it was never resident");
    });
    nothing_loads(&e, &dir, &gate, 0);
    std::fs::remove_dir_all(&dir).unwrap();
}
