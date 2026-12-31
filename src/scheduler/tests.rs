use super::*;
use std::time::Duration;

fn model(id: &'static str) -> ModelRef {
    ModelRef {
        id,
        path: format!("/models/{id}.bin").into(),
    }
}

fn task() -> ChunkTask {
    ChunkTask {
        audio: Arc::new(vec![0.0; 16_000]),
        span: Span {
            start: 0,
            end: 16_000,
        },
        pieces: Arc::new(Vec::new()),
        opts: Arc::new(DecodeOptions::default()),
        language: None,
    }
}

fn req(id: &str, lane: Lane, m: &'static str, chunk: usize, admit: bool) -> ChunkRequest {
    ChunkRequest {
        request_id: id.into(),
        lane,
        model: model(m),
        chunk,
        task: task(),
        admit,
        last: true,
        cancel: Arc::new(AtomicBool::new(false)),
    }
}

fn ready_core(states: usize, max_waiting: usize) -> Core {
    let mut core = Core::new(SchedulerConfig {
        states,
        max_interactive_waiting: max_waiting,
    });
    core.on_loaded(
        model("m"),
        Ok(LoadReport {
            load_ms: 1,
            states,
            vram_per_state_mib: Some(100),
            fell_back: None,
        }),
    );
    core
}

fn put(core: &mut Core, id: &str, lane: Lane, chunk: usize) -> Receiver<Reply> {
    let (tx, rx) = mpsc::channel();
    core.submit(req(id, lane, "m", chunk, chunk == 0), tx)
        .expect("admitted");
    rx
}

fn started(actions: &[Action]) -> Vec<usize> {
    actions
        .iter()
        .filter_map(|a| match a {
            Action::Start { state, .. } => Some(*state),
            _ => None,
        })
        .collect()
}

fn running_ids(core: &Core) -> Vec<Option<(String, bool)>> {
    core.slots
        .iter()
        .map(|s| match s {
            Slot::Running(r) => Some((r.item.request_id.clone(), r.aborting)),
            _ => None,
        })
        .collect()
}

#[test]
fn interactive_is_always_next_and_live_never_runs() {
    let mut core = ready_core(1, 16);
    put(&mut core, "live", Lane::Live, 0);
    put(&mut core, "b1", Lane::Batch, 0);
    put(&mut core, "i1", Lane::Interactive, 0);
    let a = core.dispatch();
    assert_eq!(started(&a), vec![0]);
    assert_eq!(running_ids(&core)[0].as_ref().unwrap().0, "i1");
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    put(&mut core, "i2", Lane::Interactive, 0);
    core.dispatch();
    assert_eq!(running_ids(&core)[0].as_ref().unwrap().0, "i2");
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    core.dispatch();
    assert_eq!(running_ids(&core)[0].as_ref().unwrap().0, "b1");
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(core.dispatch().is_empty());
    let s = core.status(DeviceStatus::default());
    assert_eq!(
        (s.queues.live, s.queues.interactive, s.queues.batch),
        (1, 0, 0)
    );
    assert!(running_ids(&core)[0].is_none());
}

#[test]
fn preempts_only_when_every_state_runs_batch() {
    let mut core = ready_core(2, 16);
    put(&mut core, "b1", Lane::Batch, 0);
    put(&mut core, "b2", Lane::Batch, 0);
    core.dispatch();
    assert!(
        running_ids(&core)
            .iter()
            .all(|r| r.as_ref().is_some_and(|r| !r.1))
    );
    // An idle state exists for the interactive chunk: no abort.
    let mut core2 = ready_core(2, 16);
    put(&mut core2, "b1", Lane::Batch, 0);
    core2.dispatch();
    put(&mut core2, "i1", Lane::Interactive, 0);
    core2.dispatch();
    assert!(
        running_ids(&core2)
            .iter()
            .all(|r| r.as_ref().is_none_or(|r| !r.1))
    );
    // Every state busy with batch and an interactive waits: exactly one abort.
    put(&mut core, "i1", Lane::Interactive, 0);
    core.dispatch();
    let aborting: Vec<_> = running_ids(&core)
        .into_iter()
        .flatten()
        .filter(|r| r.1)
        .collect();
    assert_eq!(aborting.len(), 1);
    // A state running interactive work blocks preemption.
    let mut core3 = ready_core(2, 16);
    put(&mut core3, "i0", Lane::Interactive, 0);
    put(&mut core3, "b1", Lane::Batch, 0);
    core3.dispatch();
    put(&mut core3, "i1", Lane::Interactive, 0);
    core3.dispatch();
    assert!(
        running_ids(&core3)
            .iter()
            .all(|r| r.as_ref().is_none_or(|r| !r.1))
    );
}

#[test]
fn at_most_one_abort_per_waiting_interactive_item() {
    let mut core = ready_core(2, 16);
    put(&mut core, "b1", Lane::Batch, 0);
    put(&mut core, "b2", Lane::Batch, 0);
    core.dispatch();
    put(&mut core, "i1", Lane::Interactive, 0);
    core.dispatch();
    core.dispatch();
    let n = |c: &Core| running_ids(c).into_iter().flatten().filter(|r| r.1).count();
    assert_eq!(n(&core), 1, "repeated dispatch must not abort again");
    put(&mut core, "i2", Lane::Interactive, 0);
    core.dispatch();
    assert_eq!(n(&core), 2);
    put(&mut core, "i3", Lane::Interactive, 0);
    core.dispatch();
    assert_eq!(n(&core), 2, "no batch state left to abort");
}

#[test]
fn most_recently_started_batch_chunk_is_the_victim() {
    let mut core = ready_core(2, 16);
    put(&mut core, "old", Lane::Batch, 0);
    core.dispatch();
    put(&mut core, "new", Lane::Batch, 0);
    core.dispatch();
    put(&mut core, "i1", Lane::Interactive, 0);
    core.dispatch();
    let ids = running_ids(&core);
    assert_eq!(ids[0], Some(("old".into(), false)));
    assert_eq!(ids[1], Some(("new".into(), true)));
}

#[test]
fn aborted_chunk_returns_to_the_front_of_the_batch_lane() {
    let mut core = ready_core(1, 16);
    put(&mut core, "b1", Lane::Batch, 3);
    core.dispatch();
    put(&mut core, "b2", Lane::Batch, 0);
    put(&mut core, "i1", Lane::Interactive, 0);
    let a = core.dispatch();
    assert!(a.is_empty());
    let flag = match &core.slots[0] {
        Slot::Running(r) => r.abort.load(Ordering::SeqCst),
        _ => unreachable!(),
    };
    assert!(flag);
    core.on_finished(0, Err(ChunkFailure::Aborted), 0.0);
    let a = core.dispatch();
    assert_eq!(started(&a), vec![0]);
    assert_eq!(running_ids(&core)[0].as_ref().unwrap().0, "i1");
    let front = core.queues[Lane::Batch.index()].front().unwrap();
    assert_eq!((front.request_id.as_str(), front.chunk), ("b1", 3));
    match &front.work {
        Work::Chunk(t) => assert_eq!(t.span.start, 0),
        _ => unreachable!(),
    }
    assert_eq!(core.status(DeviceStatus::default()).aborted_chunks, 1);
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    core.dispatch();
    assert_eq!(running_ids(&core)[0].as_ref().unwrap().0, "b1");
}

#[test]
fn full_interactive_queue_is_refused_with_retry_after() {
    let mut core = ready_core(1, 2);
    put(&mut core, "run", Lane::Batch, 0);
    core.dispatch();
    put(&mut core, "i1", Lane::Interactive, 0);
    put(&mut core, "i2", Lane::Interactive, 0);
    let (tx, _rx) = mpsc::channel();
    let err = core
        .submit(req("i3", Lane::Interactive, "m", 0, true), tx)
        .unwrap_err();
    assert!(err.retry_after_secs >= 1);
    let (tx, _rx) = mpsc::channel();
    core.submit(req("i2", Lane::Interactive, "m", 1, false), tx)
        .expect("later chunks of an admitted request are never refused");
    let (tx, _rx) = mpsc::channel();
    core.submit(req("b2", Lane::Batch, "m", 0, true), tx)
        .expect("batch is not capped");
    assert_eq!(core.queues[Lane::Interactive.index()].len(), 3);
}

#[test]
fn model_switch_waits_for_running_chunks_then_loads_once() {
    let mut core = ready_core(2, 16);
    put(&mut core, "a", Lane::Batch, 0);
    core.dispatch();
    let (tx, _rx) = mpsc::channel();
    core.submit(req("other", Lane::Interactive, "n", 0, true), tx)
        .unwrap();
    assert!(core.dispatch().is_empty(), "must drain first");
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    let a = core.dispatch();
    assert!(matches!(a.as_slice(), [Action::Load { model, states: 2, .. }] if model.id == "n"));
    assert!(core.dispatch().is_empty(), "loading blocks dispatch");
    assert!(core.status(DeviceStatus::default()).models.is_empty());
    core.on_loaded(
        model("n"),
        Ok(LoadReport {
            load_ms: 5,
            states: 2,
            vram_per_state_mib: None,
            fell_back: None,
        }),
    );
    assert_eq!(started(&core.dispatch()), vec![0]);
}

#[test]
fn failed_load_errors_every_queued_request_for_that_model() {
    let mut core = Core::new(SchedulerConfig {
        states: 1,
        max_interactive_waiting: 4,
    });
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    assert!(matches!(core.dispatch().as_slice(), [Action::Load { .. }]));
    core.on_loaded(model("m"), Err(EngineError::Load("boom".into())));
    assert!(matches!(rx.recv().unwrap(), Err(EngineError::Load(_))));
    assert!(core.status(DeviceStatus::default()).last_error.is_some());
}

#[test]
fn rtf_is_a_rolling_mean_of_the_last_50() {
    let mut core = ready_core(1, 4);
    for _ in 0..50 {
        core.record_request("m", 1.0, 10.0);
    }
    for _ in 0..50 {
        core.record_request("m", 2.0, 10.0);
    }
    let s = core.status(DeviceStatus::default());
    assert!((s.models[0].realtime_factor.unwrap() - 0.2).abs() < 1e-9);
}

#[test]
fn rfc3339_formats_known_instants() {
    assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
    assert_eq!(rfc3339_utc(1_792_000_000), "2026-10-14T17:46:40Z");
}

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

fn put_full(core: &mut Core, id: &str, lane: Lane, chunk: usize, last: bool) -> Receiver<Reply> {
    let (tx, rx) = mpsc::channel();
    let mut r = req(id, lane, "m", chunk, chunk == 0);
    r.last = last;
    core.submit(r, tx).expect("admitted");
    rx
}

fn put_model(
    core: &mut Core,
    id: &str,
    lane: Lane,
    m: &'static str,
    last: bool,
) -> Receiver<Reply> {
    let (tx, rx) = mpsc::channel();
    let mut r = req(id, lane, m, 0, true);
    r.last = last;
    core.submit(r, tx).expect("admitted");
    rx
}

fn aborting(core: &Core) -> usize {
    running_ids(core)
        .into_iter()
        .flatten()
        .filter(|r| r.1)
        .count()
}

#[test]
fn interactive_for_another_model_aborts_every_running_batch_chunk() {
    let mut core = ready_core(2, 16);
    put(&mut core, "b1", Lane::Batch, 0);
    put(&mut core, "b2", Lane::Batch, 0);
    core.dispatch();
    put_model(&mut core, "i", Lane::Interactive, "n", true);
    assert!(core.dispatch().is_empty());
    assert_eq!(aborting(&core), 2, "both batch chunks abort at once");
    core.on_finished(0, Err(ChunkFailure::Aborted), 0.0);
    assert!(core.dispatch().is_empty(), "one chunk still draining");
    core.on_finished(1, Err(ChunkFailure::Aborted), 0.0);
    let a = core.dispatch();
    assert!(matches!(a.as_slice(), [Action::Load { model, .. }] if model.id == "n"));
    assert_eq!(core.queues[Lane::Batch.index()].len(), 2);
}

#[test]
fn batch_for_the_old_model_does_not_switch_back_while_interactive_is_between_chunks() {
    let mut core = ready_core(1, 16);
    core.reserve_for = Duration::from_secs(3600);
    put(&mut core, "b1", Lane::Batch, 0);
    core.dispatch();
    put_model(&mut core, "i", Lane::Interactive, "n", false);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::Aborted), 0.0);
    assert!(matches!(core.dispatch().as_slice(), [Action::Load { .. }]));
    core.on_loaded(
        model("n"),
        Ok(LoadReport {
            load_ms: 1,
            states: 1,
            vram_per_state_mib: None,
            fell_back: None,
        }),
    );
    assert_eq!(started(&core.dispatch()), vec![0]);
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(
        core.dispatch().is_empty(),
        "no switch back to the batch model between interactive chunks"
    );
    let (tx, _rx) = mpsc::channel();
    let mut r = req("i", Lane::Interactive, "n", 1, false);
    r.last = true;
    core.submit(r, tx).unwrap();
    assert_eq!(started(&core.dispatch()), vec![0]);
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    let a = core.dispatch();
    assert!(matches!(a.as_slice(), [Action::Load { model, .. }] if model.id == "m"));
}

#[test]
fn aborts_count_only_interactive_chunks_runnable_on_the_loaded_model() {
    let mut core = ready_core(2, 16);
    put(&mut core, "b1", Lane::Batch, 0);
    put(&mut core, "b2", Lane::Batch, 0);
    core.dispatch();
    put(&mut core, "i1", Lane::Interactive, 0);
    put_model(&mut core, "other", Lane::Interactive, "n", true);
    core.dispatch();
    assert_eq!(aborting(&core), 1, "the other model's chunk needs no abort");
}

#[test]
fn a_three_chunk_interactive_request_keeps_its_state_and_aborts_batch_once() {
    let mut core = ready_core(1, 16);
    core.reserve_for = Duration::from_secs(3600);
    put(&mut core, "b1", Lane::Batch, 0);
    put(&mut core, "b2", Lane::Batch, 0);
    core.dispatch();
    put_full(&mut core, "i", Lane::Interactive, 0, false);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::Aborted), 0.0);
    assert_eq!(started(&core.dispatch()), vec![0]);
    for chunk in 1..3 {
        core.on_finished(0, Ok(ChunkOut::default()), 0.0);
        assert!(
            core.dispatch().is_empty(),
            "the freed state must not go to batch before chunk {chunk}"
        );
        put_full(&mut core, "i", Lane::Interactive, chunk, chunk == 2);
        assert_eq!(started(&core.dispatch()), vec![0]);
        assert_eq!(running_ids(&core)[0].as_ref().unwrap().0, "i");
    }
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert_eq!(started(&core.dispatch()), vec![0]);
    assert_eq!(running_ids(&core)[0].as_ref().unwrap().0, "b1");
    assert_eq!(core.status(DeviceStatus::default()).aborted_chunks, 1);
}

#[test]
fn a_reserved_state_is_released_on_timeout_and_on_cancel() {
    let mut core = ready_core(1, 16);
    put(&mut core, "b1", Lane::Batch, 0);
    put_full(&mut core, "i", Lane::Interactive, 0, false);
    core.dispatch();
    let done = Instant::now();
    core.on_finished_at(0, Ok(ChunkOut::default()), 0.0, done);
    let expiry = done + core.reserve_for;
    assert!(core.dispatch_at(done).is_empty());
    assert!(
        core.dispatch_at(expiry - Duration::from_millis(1))
            .is_empty()
    );
    assert_eq!(
        started(&core.dispatch_at(expiry)),
        vec![0],
        "timeout frees the state"
    );

    let mut core = ready_core(1, 16);
    put(&mut core, "b1", Lane::Batch, 0);
    let (tx, _rx) = mpsc::channel();
    let mut r = req("i", Lane::Interactive, "m", 0, true);
    r.last = false;
    let cancel = r.cancel.clone();
    core.submit(r, tx).unwrap();
    core.dispatch();
    let done = Instant::now();
    core.on_finished_at(0, Ok(ChunkOut::default()), 0.0, done);
    assert!(core.dispatch_at(done).is_empty());
    cancel.store(true, Ordering::SeqCst);
    assert_eq!(
        started(&core.dispatch_at(done)),
        vec![0],
        "cancel frees the state"
    );
}

#[test]
fn a_burst_of_first_chunks_with_idle_states_is_admitted() {
    let mut core = ready_core(3, 2);
    for i in 0..3 {
        put(&mut core, &format!("i{i}"), Lane::Interactive, 0);
    }
    // Preload entries and later chunks never count against the cap.
    let mut core = ready_core(1, 1);
    put(&mut core, "run", Lane::Batch, 0);
    core.dispatch();
    for _ in 0..3 {
        core.submit_load(model("m"), LoadReason::Preload, mpsc::channel().0);
    }
    let (tx, _rx) = mpsc::channel();
    core.submit(req("later", Lane::Interactive, "m", 2, false), tx)
        .unwrap();
    put(&mut core, "first", Lane::Interactive, 0);
    let (tx, _rx) = mpsc::channel();
    assert!(
        core.submit(req("second", Lane::Interactive, "m", 0, true), tx)
            .is_err()
    );
}

#[test]
fn cancelled_work_is_dropped_and_a_running_chunk_is_aborted() {
    let mut core = ready_core(1, 16);
    let rx1 = put(&mut core, "b1", Lane::Batch, 0);
    core.dispatch();
    let (tx, rx2) = mpsc::channel();
    let r = req("b2", Lane::Batch, "m", 0, true);
    let c2 = r.cancel.clone();
    core.submit(r, tx).unwrap();
    c2.store(true, Ordering::SeqCst);
    core.dispatch();
    assert_eq!(core.queues[Lane::Batch.index()].len(), 0);
    assert!(matches!(rx2.try_recv(), Ok(Err(EngineError::Cancelled))));
    let flag = match &core.slots[0] {
        Slot::Running(r) => r.item.cancel.clone(),
        _ => unreachable!(),
    };
    flag.store(true, Ordering::SeqCst);
    core.dispatch();
    assert_eq!(aborting(&core), 1);
    core.on_finished(0, Err(ChunkFailure::Aborted), 0.0);
    assert!(matches!(rx1.try_recv(), Ok(Err(EngineError::Cancelled))));
    assert_eq!(core.status(DeviceStatus::default()).aborted_chunks, 0);
    assert!(core.dispatch().is_empty());
}

#[test]
fn a_lost_state_retries_the_chunk_once_on_another_state() {
    let mut core = ready_core(2, 16);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::StateLost("-7".into())), 0.0);
    assert!(
        rx.try_recv().is_err(),
        "no reply yet: the chunk was retried"
    );
    assert_eq!(started(&core.dispatch()), vec![1]);
    core.on_finished(1, Ok(ChunkOut::default()), 0.0);
    assert!(rx.try_recv().unwrap().is_ok());
    let s = core.status(DeviceStatus::default());
    assert_eq!(s.models[0].states, 1);
    assert!(s.last_error.unwrap().message.contains("retired"));

    let mut core = ready_core(2, 16);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::StateLost("-7".into())), 0.0);
    core.dispatch();
    core.on_finished(1, Err(ChunkFailure::StateLost("-7".into())), 0.0);
    assert!(
        rx.try_recv().unwrap().is_err(),
        "second loss fails the chunk"
    );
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
fn a_hard_drain_stops_new_chunks_without_aborting_running_ones() {
    let mut core = ready_core(2, 16);
    core.set_recycle(1);
    for i in 0..4 {
        put(&mut core, &format!("b{i}"), Lane::Batch, 0);
    }
    assert_eq!(started(&core.dispatch()), vec![0, 1]);
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert_eq!(
        started(&core.dispatch()),
        vec![0],
        "below 2N it keeps going"
    );
    core.on_finished(1, Ok(ChunkOut::default()), 0.0);
    put(&mut core, "i", Lane::Interactive, 0);
    let a = core.dispatch();
    assert!(a.is_empty(), "draining starts nothing: {a:?}");
    assert_eq!(aborting(&core), 0, "a drain never aborts");
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    let a = core.dispatch();
    assert!(matches!(
        a.as_slice(),
        [Action::Load {
            prep: LoadPrep::PurgeAll,
            recycle: true,
            ..
        }]
    ));
    assert_eq!(core.queues[Lane::Batch.index()].len(), 1);
    assert_eq!(core.queues[Lane::Interactive.index()].len(), 1);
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
fn a_degraded_core_never_recycles() {
    let mut core = ready_core(1, 16);
    core.set_recycle(1);
    core.degraded = true;
    for i in 0..3 {
        put(&mut core, &format!("b{i}"), Lane::Batch, 0);
        assert_eq!(started(&core.dispatch()), vec![0]);
        core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    }
    assert!(core.dispatch().is_empty());
    assert_eq!(core.chunks_since_recycle, 0);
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

fn put_for(core: &mut Core, id: &str, m: &'static str) -> Receiver<Reply> {
    let (tx, rx) = mpsc::channel();
    core.submit(req(id, Lane::Interactive, m, 0, true), tx)
        .expect("admitted");
    rx
}

fn report(states: usize) -> LoadReport {
    LoadReport {
        load_ms: 7,
        states,
        vram_per_state_mib: None,
        fell_back: None,
    }
}

fn load_action(actions: &[Action]) -> Option<(&'static str, LoadPrep, Vec<&'static str>)> {
    actions.iter().find_map(|a| match a {
        Action::Load {
            model, prep, evict, ..
        } => Some((model.id, *prep, evict.clone())),
        _ => None,
    })
}

/// Serves one request for `m` on a core: load if needed, run, finish.
fn serve_one(
    core: &mut Core,
    m: &'static str,
) -> Option<(&'static str, LoadPrep, Vec<&'static str>)> {
    std::thread::sleep(Duration::from_millis(3));
    let rx = put_for(core, &format!("r-{m}"), m);
    let mut load = None;
    let mut actions = core.dispatch();
    if let Some(l) = load_action(&actions) {
        load = Some(l);
        core.on_loaded(model(m), Ok(report(1)));
        actions = core.dispatch();
    }
    assert_eq!(started(&actions), vec![0], "chunk for {m} starts");
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(rx.try_recv().unwrap().is_ok());
    load
}

fn last_used(core: &Core) -> Instant {
    match &core.model {
        ModelState::Ready(r) => r.last_used,
        _ => panic!("no model is ready"),
    }
}

fn unloads(actions: &[Action]) -> bool {
    actions.iter().any(|a| matches!(a, Action::Unload { .. }))
}

fn resident(core: &Core) -> Vec<(String, bool)> {
    core.status(DeviceStatus::default())
        .models
        .into_iter()
        .map(|m| (m.id, m.active))
        .collect()
}

#[test]
fn one_resident_model_by_default_evicts_the_previous_one() {
    let mut core = Core::new(SchedulerConfig {
        states: 1,
        max_interactive_waiting: 16,
    });
    assert_eq!(serve_one(&mut core, "a").unwrap().1, LoadPrep::PurgeAll);
    let (id, prep, evict) = serve_one(&mut core, "b").unwrap();
    assert_eq!((id, prep, evict), ("b", LoadPrep::Park, vec!["a"]));
    assert_eq!(resident(&core), vec![("b".to_string(), true)]);
}

#[test]
fn least_recently_used_model_is_evicted_beyond_max_loaded_models() {
    let mut core = Core::new(SchedulerConfig {
        states: 1,
        max_interactive_waiting: 16,
    });
    core.set_residency(2, None);
    assert_eq!(serve_one(&mut core, "a").unwrap().1, LoadPrep::Keep);
    assert_eq!(
        serve_one(&mut core, "b").unwrap(),
        ("b", LoadPrep::Park, vec![])
    );
    assert_eq!(
        resident(&core),
        vec![("b".to_string(), true), ("a".to_string(), false)]
    );
    let (id, _, evict) = serve_one(&mut core, "c").unwrap();
    assert_eq!(
        (id, evict),
        ("c", vec!["a"]),
        "a is the least recently used"
    );
    assert_eq!(
        resident(&core),
        vec![("c".to_string(), true), ("b".to_string(), false)]
    );
    let (id, _, evict) = serve_one(&mut core, "b").unwrap();
    assert_eq!((id, evict), ("b", vec![]), "reactivating b evicts nothing");
    assert_eq!(
        resident(&core),
        vec![("b".to_string(), true), ("c".to_string(), false)]
    );
}

#[test]
fn a_switch_waits_for_running_states_before_evicting() {
    let mut core = ready_core(1, 16);
    core.set_residency(1, None);
    let _a = put(&mut core, "a", Lane::Interactive, 0);
    assert_eq!(started(&core.dispatch()), vec![0]);
    let _b = put_for(&mut core, "b", "other");
    let actions = core.dispatch();
    assert!(
        load_action(&actions).is_none(),
        "the running chunk finishes first"
    );
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    let actions = core.dispatch();
    assert_eq!(
        load_action(&actions),
        Some(("other", LoadPrep::Park, vec!["m"]))
    );
}

#[test]
fn idle_model_is_unloaded_and_the_next_request_reports_reload_after_idle() {
    let mut core = ready_core(1, 16);
    let limit = Duration::from_millis(40);
    core.set_residency(1, Some(limit));
    let used = last_used(&core);
    assert!(core.dispatch_at(used).is_empty(), "fresh model stays");
    assert_eq!(core.next_deadline(used), Some(limit));
    let actions = core.dispatch_at(used + limit);
    assert!(unloads(&actions), "{actions:?}");
    core.on_unloaded();
    assert!(core.status(DeviceStatus::default()).models.is_empty());
    let rx = put(&mut core, "x", Lane::Interactive, 0);
    let actions = core.dispatch();
    assert!(load_action(&actions).is_some());
    core.on_loaded(model("m"), Ok(report(1)));
    core.dispatch();
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(rx.try_recv().unwrap().is_ok());
    let m = &core.status(DeviceStatus::default()).models[0];
    assert_eq!(m.last_load_reason, "reload_after_idle");
    assert_eq!(m.load_ms, 7);
}

#[test]
fn a_busy_model_is_never_idle_unloaded() {
    let mut core = ready_core(1, 16);
    let limit = Duration::from_millis(20);
    core.set_residency(1, Some(limit));
    let used = last_used(&core);
    let _rx = put(&mut core, "a", Lane::Interactive, 0);
    assert_eq!(started(&core.dispatch_at(used)), vec![0]);
    let done = used + 10 * limit;
    assert!(!unloads(&core.dispatch_at(done)), "a chunk runs");
    core.on_finished_at(0, Ok(ChunkOut::default()), 0.0, done);
    let just_before = done + limit - Duration::from_millis(1);
    assert!(
        !unloads(&core.dispatch_at(just_before)),
        "finishing a chunk restarts the idle clock"
    );
    assert!(unloads(&core.dispatch_at(done + limit)));
}

#[test]
fn zero_idle_limit_never_unloads() {
    let mut core = ready_core(1, 16);
    core.set_residency(1, None);
    std::thread::sleep(Duration::from_millis(30));
    assert!(core.dispatch().is_empty());
    assert!(core.next_deadline(Instant::now()).is_none());
}

#[test]
fn an_idle_limit_past_the_clock_is_never_reached() {
    let mut core = ready_core(1, 16);
    core.set_residency(2, Some(Duration::from_secs(u64::MAX)));
    // Two models, so that a parked one has an expiry too.
    serve_one(&mut core, "m");
    serve_one(&mut core, "other");
    assert_eq!(core.next_deadline(Instant::now()), None);
    assert!(core.dispatch().is_empty());
    assert_eq!(resident(&core).len(), 2);
}

#[test]
fn load_reasons_are_reported_per_model() {
    let mut core = Core::new(SchedulerConfig {
        states: 1,
        max_interactive_waiting: 16,
    });
    let (tx, _rx) = mpsc::channel();
    core.submit_load(model("a"), LoadReason::Preload, tx);
    assert!(load_action(&core.dispatch()).is_some());
    core.on_loaded(model("a"), Ok(report(1)));
    assert_eq!(
        core.status(DeviceStatus::default()).models[0].last_load_reason,
        "preload"
    );
    let (tx, _rx) = mpsc::channel();
    core.submit_load(model("b"), LoadReason::Admin, tx);
    assert!(load_action(&core.dispatch()).is_some());
    core.on_loaded(model("b"), Ok(report(1)));
    assert_eq!(
        core.status(DeviceStatus::default()).models[0].last_load_reason,
        "admin"
    );
    let (tx, _rx) = mpsc::channel();
    core.submit_load(model("a"), LoadReason::Request, tx);
    assert!(load_action(&core.dispatch()).is_some());
    core.on_loaded(model("a"), Ok(report(1)));
    assert_eq!(
        core.status(DeviceStatus::default()).models[0].last_load_reason,
        "request"
    );
}

#[test]
fn admin_unload_waits_for_idle_states_then_answers() {
    let mut core = ready_core(1, 16);
    let _rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    let (tx, answer) = mpsc::channel();
    core.submit_unload("m".into(), tx);
    let actions = core.dispatch();
    assert!(
        !actions.iter().any(|a| matches!(a, Action::Unload { .. })),
        "a running state blocks the unload"
    );
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    let actions = core.dispatch();
    let token = actions
        .iter()
        .find_map(|a| match a {
            Action::Unload { token, .. } => Some(*token),
            _ => None,
        })
        .expect("unload once idle");
    assert!(answer.try_recv().is_err(), "answered only when done");
    core.on_unloaded();
    core.flush_waiters(token);
    assert!(matches!(answer.try_recv(), Ok(Ok(true))));
    assert!(core.status(DeviceStatus::default()).models.is_empty());
}

#[test]
fn admin_unload_of_a_parked_model_evicts_it_and_of_an_unknown_one_says_no() {
    let mut core = Core::new(SchedulerConfig {
        states: 1,
        max_interactive_waiting: 16,
    });
    core.set_residency(2, None);
    serve_one(&mut core, "a");
    serve_one(&mut core, "b");
    let (tx, answer) = mpsc::channel();
    core.submit_unload("a".into(), tx);
    let (tx2, unknown) = mpsc::channel();
    core.submit_unload("zzz".into(), tx2);
    let actions = core.dispatch();
    let (ids, token) = actions
        .iter()
        .find_map(|a| match a {
            Action::Evict { ids, token, .. } => Some((ids.clone(), *token)),
            _ => None,
        })
        .expect("evict action");
    assert_eq!(ids, vec!["a"]);
    core.flush_waiters(token);
    assert!(matches!(answer.try_recv(), Ok(Ok(true))));
    assert!(matches!(unknown.try_recv(), Ok(Ok(false))));
    assert_eq!(resident(&core), vec![("b".to_string(), true)]);
}

#[test]
fn a_device_fault_reloads_on_the_cpu_retries_the_chunk_once_and_degrades() {
    let mut core = ready_core(2, 16);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    assert_eq!(started(&core.dispatch()), vec![0]);
    core.on_finished(0, Err(ChunkFailure::DeviceFault("-100".into())), 0.0);
    let actions = core.dispatch();
    let (id, prep, _) = load_action(&actions).expect("reload");
    assert_eq!((id, prep), ("m", LoadPrep::PurgeAll));
    assert!(
        started(&actions).is_empty(),
        "nothing starts during the reload"
    );
    let s = core.status(DeviceStatus::default());
    assert!(s.degraded);
    assert!(s.last_error.unwrap().message.contains("falling back"));
    assert!(rx.try_recv().is_err(), "the request is retried, not failed");
    core.on_loaded(model("m"), Ok(report(2)));
    assert_eq!(
        core.status(DeviceStatus::default()).models[0].last_load_reason,
        "device_fallback"
    );
    assert_eq!(
        started(&core.dispatch()),
        vec![0],
        "the failed chunk runs again"
    );
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(rx.try_recv().unwrap().is_ok());
}

#[test]
fn a_transient_failure_retries_once_on_the_same_device_and_never_falls_back() {
    let mut core = ready_core(1, 16);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    assert_eq!(started(&core.dispatch()), vec![0]);
    core.on_finished(0, Err(ChunkFailure::Transient("-8".into())), 0.0);
    let actions = core.dispatch();
    assert!(load_action(&actions).is_none(), "no reload on the CPU");
    assert_eq!(started(&actions), vec![0], "the chunk runs again");
    assert!(rx.try_recv().is_err());
    core.on_finished(0, Err(ChunkFailure::Transient("-8 again".into())), 0.0);
    let err = rx.try_recv().unwrap().unwrap_err();
    assert!(matches!(err, EngineError::Run(m) if m.contains("again")));
    let s = core.status(DeviceStatus::default());
    assert!(!s.degraded, "a transient failure never degrades");
    assert!(load_action(&core.dispatch()).is_none());
}

#[test]
fn keywords_too_long_is_replied_once_and_never_retried_or_recorded() {
    let mut core = ready_core(1, 16);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    assert_eq!(started(&core.dispatch()), vec![0]);
    core.on_finished(
        0,
        Err(ChunkFailure::KeywordsTooLong {
            needed: 300,
            limit: 223,
        }),
        0.0,
    );
    let err = rx.try_recv().unwrap().unwrap_err();
    assert!(matches!(
        err,
        EngineError::KeywordsTooLong {
            needed: 300,
            limit: 223
        }
    ));
    assert!(rx.try_recv().is_err(), "one reply only");
    let actions = core.dispatch();
    assert!(started(&actions).is_empty(), "the chunk is not retried");
    assert!(load_action(&actions).is_none(), "no device fallback");
    let s = core.status(DeviceStatus::default());
    assert!(s.last_error.is_none(), "not recorded as an error");
    assert!(!s.degraded);
    assert_eq!(s.models[0].states, 1, "the state stays usable");
}

#[test]
fn keywords_too_long_on_a_cancelled_chunk_replies_cancelled() {
    let mut core = ready_core(1, 16);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    let flag = match &core.slots[0] {
        Slot::Running(r) => r.item.cancel.clone(),
        _ => unreachable!(),
    };
    flag.store(true, Ordering::SeqCst);
    core.on_finished(
        0,
        Err(ChunkFailure::KeywordsTooLong {
            needed: 300,
            limit: 223,
        }),
        0.0,
    );
    assert!(matches!(rx.try_recv(), Ok(Err(EngineError::Cancelled))));
}

#[test]
fn an_idle_degraded_core_retries_the_gpu_and_clears_degraded_on_success() {
    let mut core = ready_core(1, 16);
    core.set_gpu_retry(Some(Duration::from_millis(20)));
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::DeviceFault("-100".into())), 0.0);
    core.dispatch();
    core.on_loaded(model("m"), Ok(report(1)));
    assert_eq!(started(&core.dispatch()), vec![0]);
    std::thread::sleep(Duration::from_millis(40));
    assert!(
        load_action_retry(&core.dispatch()).is_none(),
        "no retry while a chunk runs"
    );
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(rx.try_recv().unwrap().is_ok());
    let actions = core.dispatch();
    assert_eq!(load_action_retry(&actions), Some(true), "retry once idle");
    assert!(core.degraded, "still degraded until the load succeeds");
    core.on_loaded(model("m"), Ok(report(1)));
    let s = core.status(DeviceStatus::default());
    assert!(!s.degraded);
    assert_eq!(s.models[0].last_load_reason, "gpu_retry");
    std::thread::sleep(Duration::from_millis(40));
    assert!(
        load_action_retry(&core.dispatch()).is_none(),
        "no more retries"
    );
}

#[test]
fn a_failed_gpu_retry_stays_degraded_and_tries_again_later() {
    let mut core = ready_core(1, 16);
    core.set_gpu_retry(Some(Duration::from_millis(20)));
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::DeviceFault("-100".into())), 0.0);
    core.dispatch();
    core.on_loaded(model("m"), Ok(report(1)));
    core.dispatch();
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(rx.try_recv().unwrap().is_ok());
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(load_action_retry(&core.dispatch()), Some(true));
    let mut failed = report(1);
    failed.fell_back = Some("GPU load of m failed; fell back to the CPU".into());
    core.on_loaded(model("m"), Ok(failed));
    assert!(core.status(DeviceStatus::default()).degraded);
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(
        load_action_retry(&core.dispatch()),
        Some(true),
        "the next attempt comes later"
    );
}

#[test]
fn gpu_retry_zero_never_retries() {
    let mut core = ready_core(1, 16);
    core.set_gpu_retry(None);
    let _rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::DeviceFault("-100".into())), 0.0);
    core.dispatch();
    core.on_loaded(model("m"), Ok(report(1)));
    core.dispatch();
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    std::thread::sleep(Duration::from_millis(30));
    assert!(load_action_retry(&core.dispatch()).is_none());
    assert!(core.next_deadline(Instant::now()).is_none());
}

#[test]
fn a_gpu_retry_past_the_clock_never_comes() {
    let mut core = ready_core(1, 16);
    let never = Some(Duration::from_secs(u64::MAX));
    core.set_gpu_retry(never);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::DeviceFault("-100".into())), 0.0);
    core.dispatch();
    core.on_loaded(model("m"), Ok(report(1)));
    core.dispatch();
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(rx.try_recv().unwrap().is_ok());
    // Also when it is set on a core that is already degraded.
    core.set_gpu_retry(never);
    assert!(core.degraded);
    assert_eq!(core.next_deadline(Instant::now()), None);
    assert!(core.dispatch().is_empty());
}

fn load_action_retry(actions: &[Action]) -> Option<bool> {
    actions.iter().find_map(|a| match a {
        Action::Load { gpu_retry, .. } => Some(*gpu_retry),
        _ => None,
    })
}

#[test]
fn a_second_device_fault_on_the_retried_chunk_fails_the_request() {
    let mut core = ready_core(1, 16);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::DeviceFault("first".into())), 0.0);
    assert!(load_action(&core.dispatch()).is_some());
    core.on_loaded(model("m"), Ok(report(1)));
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::DeviceFault("again".into())), 0.0);
    match rx.try_recv() {
        Ok(Err(EngineError::Run(m))) => assert_eq!(m, "again"),
        other => panic!("{other:?}"),
    }
    assert!(core.status(DeviceStatus::default()).degraded);
}

#[test]
fn the_cpu_reload_waits_for_sibling_chunks_to_finish() {
    let mut core = ready_core(2, 16);
    let _a = put(&mut core, "a", Lane::Interactive, 0);
    let sibling = put(&mut core, "b", Lane::Interactive, 0);
    assert_eq!(started(&core.dispatch()), vec![0, 1]);
    core.on_finished(0, Err(ChunkFailure::DeviceFault("x".into())), 0.0);
    let actions = core.dispatch();
    assert!(load_action(&actions).is_none(), "state 1 still runs");
    core.on_finished(1, Ok(ChunkOut::default()), 0.0);
    assert!(sibling.try_recv().unwrap().is_ok());
    assert!(load_action(&core.dispatch()).is_some());
}

#[test]
fn a_load_that_fell_back_marks_the_scheduler_degraded() {
    let mut core = Core::new(SchedulerConfig {
        states: 1,
        max_interactive_waiting: 16,
    });
    let _rx = put_for(&mut core, "a", "m");
    assert!(load_action(&core.dispatch()).is_some());
    core.on_loaded(
        model("m"),
        Ok(LoadReport {
            fell_back: Some("GPU load of m failed; fell back to the CPU".into()),
            ..report(1)
        }),
    );
    let s = core.status(DeviceStatus::default());
    assert!(s.degraded);
    assert!(s.last_error.unwrap().message.contains("fell back"));
}

fn recycle_load(actions: &[Action]) -> bool {
    actions
        .iter()
        .any(|a| matches!(a, Action::Load { recycle: true, .. }))
}

#[test]
fn a_held_recycle_waits_for_both_limits_and_runs_once_free() {
    let mut core = ready_core(1, 16);
    core.set_recycle(3);
    core.note_shared_device(true, 4);
    assert!(core.dispatch().is_empty(), "soft limit: held");
    assert_eq!(core.next_deadline(Instant::now()), Some(RECYCLE_POLL));
    core.note_shared_device(true, 20);
    assert!(core.dispatch().is_empty(), "hard limit: held");
    assert!(!core.draining);
    let rx = put(&mut core, "a", Lane::Interactive, 0);
    assert_eq!(started(&core.dispatch()), vec![0], "no drain while held");
    core.on_finished(0, Ok(ChunkOut::default()), 0.0);
    assert!(rx.try_recv().unwrap().is_ok());
    let s = core.status(DeviceStatus::default());
    assert_eq!(s.models[0].chunks_since_recycle, Some(25));
    core.note_shared_device(false, 0);
    assert!(recycle_load(&core.dispatch()));
}

#[test]
fn the_idle_recycle_waits_for_the_quiet_time_and_wakes_for_it() {
    let mut core = ready_core(1, 16);
    core.set_recycle(2);
    core.set_recycle_quiet(Duration::from_millis(300));
    core.note_shared_device(false, 2);
    let used = last_used(&core);
    let at = |ms| used + Duration::from_millis(ms);
    assert!(core.dispatch_at(used).is_empty(), "used a moment ago");
    assert_eq!(
        core.next_deadline(at(100)),
        Some(Duration::from_millis(200))
    );
    assert!(core.dispatch_at(at(299)).is_empty());
    assert!(recycle_load(&core.dispatch_at(at(300))));
}

#[test]
fn a_long_quiet_time_polls_every_five_seconds_and_the_hard_limit_ignores_it() {
    let mut core = ready_core(1, 16);
    core.set_recycle(2);
    core.set_recycle_quiet(Duration::from_secs(60));
    core.note_shared_device(false, 3);
    assert!(core.dispatch().is_empty());
    assert_eq!(
        core.next_deadline(Instant::now()),
        Some(Duration::from_secs(5))
    );
    core.note_shared_device(false, 1);
    assert!(recycle_load(&core.dispatch()), "twice the count");
}

#[test]
fn a_degraded_core_takes_no_foreign_chunks() {
    let mut core = ready_core(1, 16);
    core.set_recycle(2);
    core.mark_degraded();
    core.note_shared_device(false, 50);
    assert!(core.dispatch().is_empty());
    let s = core.status(DeviceStatus::default());
    assert_eq!(s.models[0].chunks_since_recycle, Some(0));
}

#[test]
fn a_load_refused_for_gpu_memory_reaches_every_waiter_as_that_error() {
    let mut core = Core::new(SchedulerConfig {
        states: 1,
        max_interactive_waiting: 16,
    });
    let a = put_for(&mut core, "a", "m");
    let b = put_for(&mut core, "b", "m");
    assert!(load_action(&core.dispatch()).is_some());
    core.on_loaded(
        model("m"),
        Err(EngineError::NoGpuMemory {
            model: "m".into(),
            need_mib: 4000,
            free_mib: 100,
        }),
    );
    for rx in [a, b] {
        match rx.try_recv() {
            Ok(Err(EngineError::NoGpuMemory {
                model,
                need_mib: 4000,
                free_mib: 100,
            })) => assert_eq!(model, "m"),
            other => panic!("{other:?}"),
        }
    }
    assert!(!core.status(DeviceStatus::default()).degraded);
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

/// `(prep, evicted, states, gpu_retry, recycle)` of the one load among `actions`.
fn reload_fields(actions: &[Action]) -> (LoadPrep, usize, usize, bool, bool) {
    match actions {
        [
            Action::Load {
                prep,
                evict,
                states,
                gpu_retry,
                recycle,
                ..
            },
        ] => (*prep, evict.len(), *states, *gpu_retry, *recycle),
        other => panic!("expected one load, got {other:?}"),
    }
}

#[test]
fn every_reload_of_the_active_model_purges_and_flags_only_its_own_cause() {
    let mut core = ready_core(2, 16);
    put(&mut core, "a", Lane::Interactive, 0);
    core.dispatch();
    core.on_finished(0, Err(ChunkFailure::DeviceFault("-100".into())), 0.0);
    assert_eq!(
        reload_fields(&core.dispatch()),
        (LoadPrep::PurgeAll, 0, 2, false, false)
    );

    let mut core = ready_core(2, 16);
    core.set_gpu_retry(Some(Duration::from_millis(1)));
    core.mark_degraded();
    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(
        reload_fields(&core.dispatch()),
        (LoadPrep::PurgeAll, 0, 2, true, false)
    );
    assert!(core.retry_at.is_none());

    let mut core = ready_core(2, 16);
    core.set_recycle(1);
    core.chunks_since_recycle = 1;
    assert_eq!(
        reload_fields(&core.dispatch()),
        (LoadPrep::PurgeAll, 0, 2, false, true)
    );
}
