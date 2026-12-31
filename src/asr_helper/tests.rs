use std::io::Write;
use std::process::Command;
use std::sync::atomic::AtomicU64;

use super::*;

const FAKE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fake-asr-helper.py"
);

const PATIENT: Duration = Duration::from_secs(60);

fn scratch(tag: &str) -> (PathBuf, ModelRef) {
    let dir = std::env::temp_dir().join(format!("hark-helper-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cohere.gguf");
    std::fs::write(&path, b"x").unwrap();
    let model = ModelRef {
        id: "cohere-transcribe-2",
        path,
    };
    (dir, model)
}

fn config(helper: &str, env: Vec<(String, String)>) -> HelperConfig {
    if helper == FAKE {
        crate::require::python3();
    }
    HelperConfig {
        helper: helper.into(),
        device: Some("cpu".into()),
        device_ordinal: 0,
        // No healthy child reaches these, however loaded the machine.
        timing: Timing {
            hello: PATIENT,
            warmup: PATIENT,
            run_base: PATIENT,
            ..Timing::default()
        },
        free_mib: Box::new(|| None),
        reserve_mib: Box::new(|| 0),
        default_model: None,
        env,
    }
}

#[test]
fn dropping_the_backend_stops_a_load() {
    let (dir, model) = scratch("drop");
    let env = vec![
        ("FAKE_ASR_DIR".to_string(), dir.display().to_string()),
        ("FAKE_ASR_HELLO".to_string(), "silent".to_string()),
    ];
    let backend = HelperBackend::new(config(FAKE, env));
    // Sent without waiting: `load` would borrow the backend until it is done.
    let (reply, loaded) = mpsc::channel();
    assert!(backend.send(Request::Load { model, reply }));
    let starts = dir.join("starts.jsonl");
    until("the child starts", || {
        std::fs::read_to_string(&starts).is_ok_and(|s| s.ends_with('\n'))
    });
    let start: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&starts).unwrap()).unwrap();
    let started = Instant::now();
    drop(backend);
    // Far below the hello limit, which is what a drop that did not stop the load would take.
    assert!(started.elapsed() < WAIT);
    assert!(!std::path::Path::new(&format!("/proc/{}", start["pid"])).exists());
    assert!(matches!(loaded.try_recv(), Ok(Err(EngineError::Load(_)))));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_start_error_is_kept_for_its_run_until_a_start_succeeds() {
    let (dir, model) = scratch("starterror");
    let env = vec![
        ("FAKE_ASR_DIR".to_string(), dir.display().to_string()),
        ("FAKE_ASR_PLAN".to_string(), "crash,ok".to_string()),
    ];
    let free = Arc::new(AtomicU64::new(1 << 20));
    let mut helper = config(FAKE, env);
    let asked = free.clone();
    helper.free_mib = Box::new(move || Some(asked.load(Ordering::SeqCst)));
    let backend = HelperBackend::new(helper);
    backend.load(&model, 1).unwrap();
    let task = |span: Span| ChunkTask {
        audio: Arc::new(vec![0.0; 32_000]),
        span,
        pieces: Arc::default(),
        opts: Arc::default(),
        language: None,
    };
    let span = Span {
        start: 0,
        end: 32_000,
    };
    let other = Span {
        start: 16_000,
        end: 32_000,
    };
    let run = |task: &ChunkTask| backend.run(0, task, &AtomicBool::new(false));
    let first = task(span);
    assert!(matches!(run(&first), Err(ChunkFailure::Transient(_))));
    free.store(100, Ordering::SeqCst);
    assert!(matches!(run(&first), Err(ChunkFailure::Transient(_))));
    let another = task(span);
    assert!(
        backend
            .take_run_error(&another.audio, span, model.id)
            .is_none()
    );
    assert!(
        backend
            .take_run_error(&first.audio, other, model.id)
            .is_none()
    );
    assert!(matches!(
        backend.take_run_error(&first.audio, span, model.id),
        Some(EngineError::NoGpuMemory { free_mib: 100, .. })
    ));
    assert!(
        backend
            .take_run_error(&first.audio, span, model.id)
            .is_none()
    );
    assert!(matches!(run(&first), Err(ChunkFailure::Transient(_))));
    free.store(1 << 20, Ordering::SeqCst);
    assert!(run(&another).is_ok());
    assert!(
        backend
            .take_run_error(&first.audio, span, model.id)
            .is_none()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What a held look at the gate waits for: the free memory to answer with.
type Held = (Sender<()>, Receiver<u64>);

/// A memory gate on which a test can hold the supervisor's next look.
#[derive(Clone)]
pub(crate) struct HeldGate {
    pub free: Arc<AtomicU64>,
    next: Arc<Mutex<Option<Held>>>,
}

impl HeldGate {
    pub(crate) fn new(free: u64) -> HeldGate {
        HeldGate {
            free: Arc::new(AtomicU64::new(free)),
            next: Arc::default(),
        }
    }

    /// The signal that the look was reached, and the sender of its answer.
    pub(crate) fn hold(&self) -> (Receiver<()>, Sender<u64>) {
        let (entered, seen) = mpsc::channel();
        let (answer, held) = mpsc::channel();
        *lock(&self.next) = Some((entered, held));
        (seen, answer)
    }

    pub(crate) fn free_mib(&self) -> Box<dyn Fn() -> Option<u64> + Send> {
        let gate = self.clone();
        Box::new(move || {
            let supervisor = std::thread::current().name() == Some("hark-asr");
            let held = supervisor.then(|| lock(&gate.next).take()).flatten();
            Some(match held {
                Some((entered, answer)) => {
                    entered.send(()).unwrap();
                    answer.recv_timeout(WAIT).expect("the gate opens")
                }
                None => gate.free.load(Ordering::SeqCst),
            })
        })
    }
}

pub(crate) const WAIT: Duration = Duration::from_secs(30);

pub(crate) fn until(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + WAIT;
    while !done() {
        assert!(Instant::now() < end, "timed out waiting until {what}");
        std::thread::sleep(POLL);
    }
}

/// The pids of the fake's starts under `dir`.
pub(crate) fn pids(dir: &std::path::Path) -> Vec<u64> {
    std::fs::read_to_string(dir.join("starts.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|s| s["pid"].as_u64())
        .collect()
}

/// Kills the newest child and waits until the supervisor saw it go.
pub(crate) fn lose_child(backend: &HelperBackend, dir: &std::path::Path) {
    let pid = *pids(dir).last().expect("a child");
    let killed = Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .status()
        .unwrap();
    assert!(killed.success());
    until("the loss is seen", || {
        matches!(backend.health(), Health::Down(Down::Crashed(_)))
    });
}

fn held_backend(tag: &str) -> (HelperBackend, PathBuf, ModelRef, HeldGate) {
    let (dir, model) = scratch(tag);
    let gate = HeldGate::new(1 << 20);
    let env = vec![("FAKE_ASR_DIR".to_string(), dir.display().to_string())];
    let mut helper = config(FAKE, env);
    helper.free_mib = gate.free_mib();
    let backend = HelperBackend::new(helper);
    backend.load(&model, 1).unwrap();
    (backend, dir, model, gate)
}

#[test]
fn a_drop_active_ends_a_wait_that_a_start_in_flight_records_again() {
    let (backend, dir, _, gate) = held_backend("dropwait");
    lose_child(&backend, &dir);
    gate.free.store(100, Ordering::SeqCst);
    let task = ChunkTask {
        audio: Arc::new(vec![0.0; 32_000]),
        span: Span {
            start: 0,
            end: 32_000,
        },
        pieces: Arc::default(),
        opts: Arc::default(),
        language: None,
    };
    backend.run(0, &task, &AtomicBool::new(false)).unwrap_err();
    assert!(backend.waiting_for_memory());
    let (entered, answer) = gate.hold();
    std::thread::scope(|s| {
        s.spawn(|| backend.revive());
        entered
            .recv_timeout(WAIT)
            .expect("the start is in the gate");
        let dropped = s.spawn(|| backend.drop_active());
        until("the close is asked for", || backend.closing());
        answer.send(100).unwrap();
        dropped.join().unwrap();
    });
    assert!(!backend.waiting_for_memory());
    assert!(matches!(backend.health(), Health::NotLoaded));
    assert_eq!(pids(&dir).len(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn no_start_gets_between_the_close_and_the_forget_of_a_drop_active() {
    let (backend, dir, model, _) = held_backend("dropgap");
    let pid = pids(&dir)[0];
    std::thread::scope(|s| {
        // Holds `forget` back once the close is done.
        let down = lock(&backend.shared.down);
        s.spawn(|| backend.drop_active());
        until("the child is closed", || {
            !std::path::Path::new(&format!("/proc/{pid}")).exists()
        });
        let (reply, loaded) = mpsc::channel();
        assert!(backend.send(Request::Load { model, reply }));
        let mut answer = None;
        until("the start is answered or spawns", || {
            answer = answer.take().or_else(|| loaded.try_recv().ok());
            answer.is_some() || pids(&dir).len() > 1
        });
        assert_eq!(pids(&dir).len(), 1, "a child started");
        assert!(matches!(answer, Some(Err(EngineError::Load(_)))));
        drop(down);
    });
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_held_start_reports_loading_until_a_refusal_stands() {
    let (dir, model) = scratch("starting");
    let gate = HeldGate::new(1 << 20);
    let env = vec![("FAKE_ASR_DIR".to_string(), dir.display().to_string())];
    let mut helper = config(FAKE, env);
    helper.free_mib = gate.free_mib();
    let backend = HelperBackend::new(helper);
    let refused = || {
        matches!(
            backend.health(),
            Health::Down(Down::NoMemory { free_mib: 100, .. })
        )
    };
    assert!(matches!(backend.health(), Health::NotLoaded));
    let (entered, answer) = gate.hold();
    std::thread::scope(|s| {
        let load = s.spawn(|| backend.load(&model, 1));
        entered
            .recv_timeout(WAIT)
            .expect("the start is in the gate");
        assert!(matches!(backend.health(), Health::Loading));
        answer.send(100).unwrap();
        assert!(load.join().unwrap().is_err());
    });
    assert!(refused());
    // A retry looks at the gate again; the refusal stays on show.
    let (entered, answer) = gate.hold();
    std::thread::scope(|s| {
        let retry = s.spawn(|| backend.ensure_child());
        entered
            .recv_timeout(WAIT)
            .expect("the retry is in the gate");
        assert!(refused());
        answer.send(100).unwrap();
        assert!(retry.join().unwrap().is_err());
    });
    assert!(refused());
    assert_eq!(pids(&dir), Vec::<u64>::new());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn revive_waits_for_a_refusal_for_memory_and_ensure_child_does_not() {
    let (backend, dir, _, gate) = held_backend("revivekinds");
    lose_child(&backend, &dir);
    backend.revive();
    assert_eq!(pids(&dir).len(), 1);
    gate.free.store(100, Ordering::SeqCst);
    assert!(matches!(
        backend.ensure_child(),
        Err(EngineError::NoGpuMemory { free_mib: 100, .. })
    ));
    assert!(backend.waiting_for_memory());
    gate.free.store(1 << 20, Ordering::SeqCst);
    backend.ensure_child().unwrap();
    backend.ensure_child().unwrap();
    assert_eq!(pids(&dir).len(), 2);
    assert!(matches!(backend.health(), Health::Ready));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        lock(&self.0).extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_wait_for_memory_logs_one_line_at_its_start_and_one_at_its_end() {
    let backend = HelperBackend::new(config(FAKE, Vec::new()));
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let short = |free_mib| {
        Some(Down::NoMemory {
            model: "cohere-transcribe-2".into(),
            need_mib: 3112,
            free_mib,
        })
    };
    let count = |what: &str| {
        let text = String::from_utf8_lossy(&log.0.lock().unwrap()).into_owned();
        text.lines().filter(|l| l.contains(what)).count()
    };
    tracing::subscriber::with_default(subscriber, || {
        // Without the self-load nobody waits.
        backend.shared.set_down(short(1), "refused");
        backend.forget();
        assert_eq!(count("waiting for GPU memory"), 0);
        backend.enable_self_loading();
        for free in [1, 2, 3] {
            backend.shared.set_down(short(free), "refused");
        }
        assert_eq!(count("waiting for GPU memory"), 1);
        assert_eq!(count("stopped waiting"), 0);
        backend.shared.set_down(None, "the model is loaded");
        backend.shared.set_down(None, "the model is loaded");
    });
    assert_eq!(count("stopped waiting for GPU memory"), 1);
    assert_eq!(count("the model is loaded"), 1);
    assert_eq!(count("waiting for GPU memory"), 2, "the start and the end");
}

#[test]
fn a_missing_helper_is_logged_with_its_path() {
    let (dir, model) = scratch("path");
    let backend = HelperBackend::new(config("/nonexistent/asr-helper", Vec::new()));
    let mut supervisor = Supervisor {
        config: ChildConfig {
            helper: "/nonexistent/asr-helper".into(),
            device: Some("cpu".into()),
            device_ordinal: 0,
            timing: Timing::default(),
            env: Vec::new(),
        },
        shared: backend.shared.clone(),
        session: None,
        model: None,
        next_id: 1,
    };
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let started = tracing::subscriber::with_default(subscriber, || {
        supervisor.start(&model, &AtomicBool::new(false))
    });
    let error = started.unwrap_err().expect("a failure").to_string();
    assert!(!error.contains('/'), "{error}");
    let log = String::from_utf8(lock(&log.0).clone()).unwrap();
    assert!(
        log.lines()
            .any(|l| l.contains(" WARN ") && l.contains("path=/nonexistent/asr-helper")),
        "{log}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
