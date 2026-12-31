//! Tests of `Scheduler` and its threads over fake backends.

use super::*;
use crate::pipeline::Span;
use crate::scheduler::tests::{model, report, req};
use crate::scheduler::{ChunkTask, Lane};

/// The first run ends only when it is aborted; later ones return at once.
#[derive(Default)]
struct Preemptible {
    runs: std::sync::atomic::AtomicUsize,
    aborts_seen: std::sync::atomic::AtomicUsize,
}

impl Backend for Preemptible {
    fn load(&self, _m: &ModelRef, states: usize) -> Result<LoadReport, EngineError> {
        Ok(report(states))
    }
    fn unload(&self) {}
    fn run(
        &self,
        _state: usize,
        _task: &ChunkTask,
        abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure> {
        if self.runs.fetch_add(1, Ordering::SeqCst) == 0 {
            // Longer than any wait of the test, so that only an abort ends it in time.
            let end = Instant::now() + 2 * WAIT;
            while Instant::now() < end {
                if abort.load(Ordering::SeqCst) {
                    self.aborts_seen.fetch_add(1, Ordering::SeqCst);
                    return Err(ChunkFailure::Aborted);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        Ok(ChunkOut::default())
    }
}

#[test]
fn threaded_scheduler_preempts_batch_and_finishes_everything() {
    let sched = Scheduler::new(
        Preemptible::default(),
        SchedulerConfig {
            states: 1,
            max_interactive_waiting: 4,
        },
    );
    sched.preload(model("m")).unwrap();
    let batch = sched.submit(chunk_ms("b", Lane::Batch, 1)).unwrap();
    until(|| sched.backend().runs.load(Ordering::SeqCst) == 1, WAIT);
    let inter = sched.submit(chunk_ms("i", Lane::Interactive, 1)).unwrap();
    assert!(inter.recv_timeout(WAIT).unwrap().is_ok());
    assert!(batch.recv_timeout(WAIT).unwrap().is_ok());
    assert_eq!(sched.backend().aborts_seen.load(Ordering::SeqCst), 1);
    assert_eq!(sched.backend().runs.load(Ordering::SeqCst), 3);
    let s = sched.status(DeviceStatus::default());
    assert_eq!(s.aborted_chunks, 1);
    assert_eq!(s.models[0].id, "m");
}

struct Fake {
    loads: std::sync::atomic::AtomicUsize,
    unloads: std::sync::atomic::AtomicUsize,
    runs: std::sync::atomic::AtomicUsize,
    panic_unload_once: AtomicBool,
    /// Runs wait while this is set.
    hold: AtomicBool,
    lose_first_runs: std::sync::atomic::AtomicUsize,
    in_run: std::sync::atomic::AtomicUsize,
    unload_during_run: std::sync::atomic::AtomicUsize,
}

struct InRun<'a>(&'a std::sync::atomic::AtomicUsize);

impl Drop for InRun<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Fake {
    fn new() -> Fake {
        Fake {
            loads: Default::default(),
            unloads: Default::default(),
            runs: Default::default(),
            panic_unload_once: AtomicBool::new(false),
            hold: AtomicBool::new(false),
            lose_first_runs: Default::default(),
            in_run: Default::default(),
            unload_during_run: Default::default(),
        }
    }
}

impl Backend for Fake {
    fn load(&self, _m: &ModelRef, states: usize) -> Result<LoadReport, EngineError> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        Ok(LoadReport {
            load_ms: 1,
            states,
            vram_per_state_mib: None,
            fell_back: None,
        })
    }
    fn unload(&self) {
        self.unloads.fetch_add(1, Ordering::SeqCst);
        if self.in_run.load(Ordering::SeqCst) > 0 {
            self.unload_during_run.fetch_add(1, Ordering::SeqCst);
        }
        if self.panic_unload_once.swap(false, Ordering::SeqCst) {
            panic!("unload exploded");
        }
    }
    fn run(
        &self,
        _state: usize,
        task: &ChunkTask,
        abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        self.in_run.fetch_add(1, Ordering::SeqCst);
        let _in_run = InRun(&self.in_run);
        let lost = self.lose_first_runs.load(Ordering::SeqCst);
        if lost > 0 {
            self.lose_first_runs.store(lost - 1, Ordering::SeqCst);
            return Err(ChunkFailure::StateLost("-7".into()));
        }
        while self.hold.load(Ordering::SeqCst) {
            if abort.load(Ordering::SeqCst) {
                return Err(ChunkFailure::Aborted);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let end = Instant::now() + Duration::from_millis(task.span.end as u64 / 16);
        while Instant::now() < end {
            if abort.load(Ordering::SeqCst) {
                return Err(ChunkFailure::Aborted);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(ChunkOut::default())
    }
}

fn fake_sched(states: usize) -> Scheduler<Fake> {
    Scheduler::new(
        Fake::new(),
        SchedulerConfig {
            states,
            max_interactive_waiting: 8,
        },
    )
}

fn chunk_ms(id: &str, lane: Lane, ms: usize) -> ChunkRequest {
    let mut r = req(id, lane, "m", 0, true);
    r.task.span = Span {
        start: 0,
        end: ms * 16,
    };
    r
}

/// The bound of a wait for an event; generous, for a loaded machine.
const WAIT: Duration = Duration::from_secs(30);

struct IdBackend {
    seen: Mutex<Vec<(usize, std::thread::ThreadId, String)>>,
    panic_next: AtomicBool,
}

impl Backend for IdBackend {
    fn load(&self, _m: &ModelRef, states: usize) -> Result<LoadReport, EngineError> {
        Ok(LoadReport {
            load_ms: 1,
            states,
            vram_per_state_mib: None,
            fell_back: None,
        })
    }
    fn unload(&self) {}
    fn run(
        &self,
        state: usize,
        _task: &ChunkTask,
        _abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure> {
        let t = std::thread::current();
        self.seen
            .lock()
            .unwrap()
            .push((state, t.id(), t.name().unwrap_or("").to_string()));
        if self.panic_next.swap(false, Ordering::SeqCst) {
            panic!("run exploded");
        }
        std::thread::sleep(Duration::from_millis(10));
        Ok(ChunkOut::default())
    }
}

fn id_sched(states: usize) -> Scheduler<IdBackend> {
    Scheduler::new(
        IdBackend {
            seen: Mutex::new(Vec::new()),
            panic_next: AtomicBool::new(false),
        },
        SchedulerConfig {
            states,
            max_interactive_waiting: 8,
        },
    )
}

#[test]
fn inference_threads_are_reused_across_chunks() {
    let sched = id_sched(2);
    sched.preload(model("m")).unwrap();
    for batch in 0..5 {
        let rxs: Vec<_> = (0..4)
            .map(|i| {
                sched
                    .submit(chunk_ms(&format!("c{batch}-{i}"), Lane::Batch, 10))
                    .unwrap()
            })
            .collect();
        for rx in rxs {
            assert!(rx.recv_timeout(WAIT).unwrap().is_ok());
        }
    }
    let seen = sched.backend().seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 20);
    let ids: std::collections::HashSet<_> = seen.iter().map(|(_, id, _)| *id).collect();
    assert!(ids.len() <= 2, "saw {} distinct threads", ids.len());
    for (state, _, name) in &seen {
        assert_eq!(name, &format!("hark-state-{state}"));
    }
}

#[test]
fn a_panicking_run_does_not_kill_its_state_thread() {
    let sched = id_sched(1);
    sched.preload(model("m")).unwrap();
    let first = sched.run_chunk(chunk_ms("ok", Lane::Batch, 10));
    assert!(first.is_ok());
    sched.backend().panic_next.store(true, Ordering::SeqCst);
    let bad = sched.run_chunk(chunk_ms("boom", Lane::Batch, 10));
    assert!(bad.is_err(), "the panicking chunk fails");
    let after = sched.run_chunk(chunk_ms("after", Lane::Batch, 10));
    assert!(after.is_ok(), "{after:?}");
    let seen = sched.backend().seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0].1, seen[1].1);
    assert_eq!(seen[1].1, seen[2].1);
}

#[test]
fn recycles_when_idle_after_threshold() {
    let sched = fake_sched(2);
    sched.configure_recycle(5);
    sched.preload(model("m")).unwrap();
    for i in 0..6 {
        let done = sched.run_chunk(chunk_ms(&format!("c{i}"), Lane::Batch, 5));
        assert!(done.is_ok(), "chunk {i}: {done:?}");
    }
    let s = sched.status(DeviceStatus::default());
    let m = &s.models[0];
    assert_eq!(m.recycles, Some(1));
    assert_eq!(m.chunks_since_recycle, Some(1));
    assert_eq!(m.last_load_reason, "recycle");
    assert_eq!(s.recycle_failures, 0);
    assert_eq!(sched.backend().loads.load(Ordering::SeqCst), 2);
    assert_eq!(
        sched.backend().unloads.load(Ordering::SeqCst),
        2,
        "preload purge plus one recycle purge"
    );
}

#[test]
fn recycle_drains_under_continuous_load_without_failing_requests() {
    let sched = fake_sched(2);
    sched.configure_recycle(5);
    sched.preload(model("m")).unwrap();
    let rxs: Vec<_> = (0..36)
        .map(|i| {
            let lane = if i % 4 == 0 {
                Lane::Interactive
            } else {
                Lane::Batch
            };
            sched
                .submit(chunk_ms(&format!("c{i}"), lane, 15))
                .expect("admitted")
        })
        .collect();
    for (i, rx) in rxs.iter().enumerate() {
        let r = rx.recv_timeout(Duration::from_secs(20)).expect("reply");
        assert!(r.is_ok(), "chunk {i}: {:?}", r.err());
    }
    let s = sched.status(DeviceStatus::default());
    assert!(s.models[0].recycles.unwrap() >= 1, "{:?}", s.models[0]);
    assert_eq!(s.recycle_failures, 0);
    assert_eq!(
        sched.backend().unload_during_run.load(Ordering::SeqCst),
        0,
        "a recycle never unloads under a running chunk"
    );
}

#[test]
fn no_recycle_when_disabled() {
    let sched = fake_sched(2);
    sched.configure_recycle(0);
    sched.preload(model("m")).unwrap();
    for i in 0..12 {
        assert!(
            sched
                .run_chunk(chunk_ms(&format!("c{i}"), Lane::Batch, 2))
                .is_ok()
        );
    }
    let s = sched.status(DeviceStatus::default());
    assert_eq!(s.models[0].recycles, Some(0));
    assert_eq!(sched.backend().loads.load(Ordering::SeqCst), 1);
    assert_eq!(sched.backend().unloads.load(Ordering::SeqCst), 1);
}

#[test]
fn a_panic_in_unload_fails_the_load_instead_of_hanging_every_caller() {
    let sched = fake_sched(1);
    sched
        .backend()
        .panic_unload_once
        .store(true, Ordering::SeqCst);
    let rx = sched.submit(chunk_ms("a", Lane::Interactive, 5)).unwrap();
    match rx.recv_timeout(WAIT) {
        Ok(Err(EngineError::Load(_))) => {}
        other => panic!("expected a failed load, got {other:?}"),
    }
    let s = sched.status(DeviceStatus::default());
    assert!(s.models.is_empty());
    assert!(s.last_error.is_some());
    let rx = sched.submit(chunk_ms("b", Lane::Interactive, 5)).unwrap();
    assert!(
        rx.recv_timeout(WAIT).unwrap().is_ok(),
        "the next load works"
    );
}

#[test]
fn a_dispatcher_panic_fails_every_waiter_and_the_loop_keeps_running() {
    let sched = fake_sched(1);
    sched.preload(model("m")).unwrap();
    sched.backend().hold.store(true, Ordering::SeqCst);
    let running = sched.submit(chunk_ms("run", Lane::Batch, 10)).unwrap();
    until(|| sched.backend().runs.load(Ordering::SeqCst) == 1, WAIT);
    let queued = sched.submit(chunk_ms("queued", Lane::Batch, 10)).unwrap();
    sched.inject_dispatch_panic();
    let _trigger = sched.submit(chunk_ms("trigger", Lane::Batch, 10)).unwrap();
    for (name, rx) in [("running", running), ("queued", queued)] {
        match rx.recv_timeout(WAIT) {
            Ok(Err(EngineError::Run(_))) => {}
            other => panic!("{name}: expected an internal error, got {other:?}"),
        }
    }
    let s = sched.status(DeviceStatus::default());
    assert!(s.last_error.unwrap().message.contains("panic"));
    assert!(!s.degraded, "the dispatcher recovered");
    sched.backend().hold.store(false, Ordering::SeqCst);
    let rx = sched
        .submit(chunk_ms("after", Lane::Interactive, 5))
        .unwrap();
    assert!(rx.recv_timeout(WAIT).unwrap().is_ok());
}

#[test]
fn a_model_being_deleted_refuses_new_and_queued_requests_with_model_busy() {
    let sched = fake_sched(1);
    sched.preload(model("m")).unwrap();
    sched.backend().hold.store(true, Ordering::SeqCst);
    let running = sched.submit(chunk_ms("run", Lane::Batch, 10)).unwrap();
    until(|| sched.backend().runs.load(Ordering::SeqCst) == 1, WAIT);
    let queued = sched.submit(chunk_ms("queued", Lane::Batch, 10)).unwrap();
    sched.set_deleting("m", true);
    assert!(matches!(
        sched.submit(chunk_ms("new", Lane::Interactive, 5)),
        Err(EngineError::ModelBusy(id)) if id == "m"
    ));
    assert!(matches!(
        queued.recv_timeout(WAIT).unwrap(),
        Err(EngineError::ModelBusy(_))
    ));
    sched.backend().hold.store(false, Ordering::SeqCst);
    assert!(
        running.recv_timeout(WAIT).unwrap().is_ok(),
        "running work finishes"
    );
    assert!(matches!(
        sched.load_model(model("m")),
        Err(EngineError::ModelBusy(_))
    ));
    sched.set_deleting("m", false);
    let rx = sched
        .submit(chunk_ms("after", Lane::Interactive, 5))
        .unwrap();
    assert!(rx.recv_timeout(WAIT).unwrap().is_ok());
}

/// Waits until the thread at `/proc/<task>` sleeps.
#[cfg(target_os = "linux")]
fn until_asleep(task: &std::path::Path) {
    let stat = std::path::Path::new("/proc").join(task).join("stat");
    let end = Instant::now() + WAIT;
    while !std::fs::read_to_string(&stat)
        .unwrap()
        .rsplit(')')
        .next()
        .unwrap()
        .trim_start()
        .starts_with('S')
    {
        assert!(Instant::now() < end, "the thread never slept");
        std::thread::yield_now();
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_delete_that_begins_while_a_request_waits_for_the_core_refuses_it() {
    type Call = fn(&Scheduler<Fake>) -> Result<(), EngineError>;
    let calls: [Call; 2] = [
        |s| s.submit(chunk_ms("new", Lane::Interactive, 5)).map(|_| ()),
        |s| s.load_model(model("m")),
    ];
    for call in calls {
        let sched = fake_sched(1);
        let sched = &sched;
        std::thread::scope(|s| {
            // The request's thread can only sleep on the core lock.
            let mut core = sched.shared.core();
            let (task, waiting) = mpsc::channel();
            let request = s.spawn(move || {
                let me = std::fs::read_link("/proc/thread-self").unwrap();
                task.send(me).unwrap();
                call(sched)
            });
            until_asleep(&waiting.recv_timeout(WAIT).unwrap());
            // What `set_deleting` does, in its order.
            sched.shared.deleting.lock().unwrap().push("m".into());
            core.fail_queued_for("m");
            drop(core);
            let got = request.join().unwrap();
            assert!(
                matches!(&got, Err(EngineError::ModelBusy(id)) if id == "m"),
                "{got:?}"
            );
        });
    }
}

#[test]
fn a_gone_dispatcher_is_an_error_not_a_hang_and_status_is_degraded() {
    let sched = fake_sched(1);
    sched.preload(model("m")).unwrap();
    sched.stop_dispatcher();
    match sched.submit(chunk_ms("a", Lane::Interactive, 5)) {
        Err(EngineError::Run(m)) => assert_eq!(m, "scheduler unavailable"),
        other => panic!("expected an immediate error, got {:?}", other.map(|_| ())),
    }
    assert!(sched.status(DeviceStatus::default()).degraded);
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::scope(|sc| {
        sc.spawn(|| {
            let _ = done_tx.send(sched.preload(model("m")));
        });
        match done_rx.recv_timeout(WAIT) {
            Ok(Err(EngineError::Run(m))) => assert_eq!(m, "scheduler unavailable"),
            other => panic!("preload: {other:?}"),
        }
    });
}

#[test]
fn losing_the_last_state_unloads_the_model_so_the_next_request_reloads_it() {
    let sched = fake_sched(1);
    sched.backend().lose_first_runs.store(1, Ordering::SeqCst);
    let rx = sched.submit(chunk_ms("a", Lane::Interactive, 5)).unwrap();
    assert!(rx.recv_timeout(WAIT).unwrap().is_err());
    let deadline = Instant::now() + WAIT;
    while sched.backend().unloads.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        sched.backend().unloads.load(Ordering::SeqCst),
        2,
        "unloaded after the loss"
    );
    let rx = sched.submit(chunk_ms("b", Lane::Interactive, 5)).unwrap();
    assert!(rx.recv_timeout(WAIT).unwrap().is_ok());
    assert_eq!(sched.backend().loads.load(Ordering::SeqCst), 2);
    assert_eq!(sched.status(DeviceStatus::default()).models[0].states, 1);
}

/// Records what the loader and the state threads ask for.
#[derive(Default)]
struct Warmable {
    events: Mutex<Vec<&'static str>>,
    /// `warm_up` waits for one message when set.
    gate: Mutex<Option<Receiver<()>>>,
    panics: AtomicBool,
    fault_next_run: AtomicBool,
    held: AtomicBool,
    foreign: AtomicU64,
}

impl Warmable {
    fn push(&self, e: &'static str) {
        self.events.lock().unwrap().push(e);
    }

    fn count(&self, e: &str) -> usize {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter(|x| **x == e)
            .count()
    }
}

impl Backend for Warmable {
    fn load(&self, _m: &ModelRef, states: usize) -> Result<LoadReport, EngineError> {
        self.push("load");
        Ok(report(states))
    }
    fn unload(&self) {}
    fn try_gpu_again(&self) {
        self.push("gpu again");
    }
    fn warm_up(&self, m: &ModelRef, states: usize) {
        assert_eq!((m.id, states), ("m", 2));
        let gate = self.gate.lock().unwrap().take();
        if let Some(g) = gate {
            g.recv_timeout(WAIT).unwrap();
        }
        self.push("warm");
        if self.panics.load(Ordering::SeqCst) {
            panic!("warm-up exploded");
        }
    }
    fn recycle_blocked(&self) -> bool {
        self.held.load(Ordering::SeqCst)
    }
    fn take_foreign_chunks(&self) -> u64 {
        self.foreign.swap(0, Ordering::SeqCst)
    }
    fn run(
        &self,
        _state: usize,
        _task: &ChunkTask,
        _abort: &AtomicBool,
    ) -> Result<ChunkOut, ChunkFailure> {
        self.push("run");
        if self.fault_next_run.swap(false, Ordering::SeqCst) {
            return Err(ChunkFailure::DeviceFault("-100".into()));
        }
        Ok(ChunkOut::default())
    }
}

fn warmable(backend: Warmable) -> Scheduler<Warmable> {
    Scheduler::new(
        backend,
        SchedulerConfig {
            states: 2,
            max_interactive_waiting: 8,
        },
    )
}

fn until(mut done: impl FnMut() -> bool, limit: Duration) {
    let end = Instant::now() + limit;
    while !done() {
        assert!(Instant::now() < end, "timed out");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_model_is_warmed_up_before_it_is_reported_ready() {
    let (release, gate) = mpsc::channel();
    let sched = warmable(Warmable {
        gate: Mutex::new(Some(gate)),
        ..Warmable::default()
    });
    std::thread::scope(|s| {
        let preload = s.spawn(|| sched.preload(model("m")));
        until(|| sched.backend().count("load") == 1, WAIT);
        std::thread::sleep(Duration::from_millis(50));
        assert!(!preload.is_finished());
        assert!(sched.status(DeviceStatus::default()).models.is_empty());
        release.send(()).unwrap();
        preload.join().unwrap().unwrap();
    });
    assert_eq!(*sched.backend().events.lock().unwrap(), ["load", "warm"]);
}

#[test]
fn warm_up_follows_a_recycle_and_a_gpu_retry() {
    let sched = warmable(Warmable::default());
    sched.preload(model("m")).unwrap();
    sched.configure_recycle(1);
    sched.run_chunk(chunk_ms("a", Lane::Batch, 1)).unwrap();
    until(|| sched.backend().count("warm") == 2, WAIT);
    sched.configure_recycle(0);
    sched.configure_gpu_retry(Some(Duration::from_millis(100)));
    sched.backend().fault_next_run.store(true, Ordering::SeqCst);
    sched.run_chunk(chunk_ms("b", Lane::Batch, 1)).unwrap();
    until(|| sched.backend().count("warm") == 4, WAIT);
    let events = sched.backend().events.lock().unwrap().clone();
    assert_eq!(
        events,
        [
            "load",
            "warm",
            "run",
            "load",
            "warm",
            "run",
            "load",
            "warm",
            "run",
            "gpu again",
            "load",
            "warm"
        ]
    );
}

#[test]
fn a_panic_in_warm_up_does_not_fail_the_load() {
    let sched = warmable(Warmable {
        panics: AtomicBool::new(true),
        ..Warmable::default()
    });
    sched.preload(model("m")).unwrap();
    sched
        .run_chunk(chunk_ms("a", Lane::Interactive, 1))
        .unwrap();
    let s = sched.status(DeviceStatus::default());
    assert_eq!(s.models[0].id, "m");
    assert!(s.last_error.is_none() && !s.degraded);
}

#[test]
fn a_freed_device_is_recycled_without_another_request() {
    let sched = warmable(Warmable::default());
    sched.preload(model("m")).unwrap();
    // Held before anything can make a recycle due.
    sched.backend().held.store(true, Ordering::SeqCst);
    sched.configure_recycle(5);
    sched.backend().foreign.store(10, Ordering::SeqCst);
    sched.nudge();
    let active = || sched.status(DeviceStatus::default()).models.pop();
    until(
        || active().is_some_and(|m| m.chunks_since_recycle == Some(10)),
        WAIT,
    );
    assert_eq!(sched.backend().count("load"), 1, "held");
    sched.backend().held.store(false, Ordering::SeqCst);
    until(|| active().is_some_and(|m| m.recycles == Some(1)), WAIT);
    assert_eq!(sched.backend().count("warm"), 2);
}
