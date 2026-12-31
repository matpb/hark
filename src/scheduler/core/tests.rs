//! Tests of the pure state machine, without threads.

use super::*;
use crate::scheduler::tests::{model, report, req};
use crate::scheduler::{ChunkFailure, DeviceStatus, LoadReport};
use std::sync::mpsc::{self, Receiver};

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

fn put_for(core: &mut Core, id: &str, m: &'static str) -> Receiver<Reply> {
    let (tx, rx) = mpsc::channel();
    core.submit(req(id, Lane::Interactive, m, 0, true), tx)
        .expect("admitted");
    rx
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
