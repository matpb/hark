use super::runner::{DAY_MS, Pass, Stop};
use super::store::{JobStore, commit_tmp, write_tmp};
use super::*;
use crate::config::Config;
use crate::diarize::DiarError;
use crate::engine::{EngineError, Transcriber};
use crate::engine::{JobChunk, ModelRef};
use crate::models::Registry;
use crate::pipeline::Word;
use crate::pipeline::{self, Span};
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("hark-jobs-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(crate) fn opts() -> JobOptions {
    JobOptions {
        model: "base".into(),
        language: None,
        prompt: None,
        vocabulary: vec!["Kubernetes".into()],
        keywords: Vec::new(),
        corrections: Vec::new(),
        temperature: 0.0,
        vad: None,
        granularities: Vec::new(),
        response_format: None,
        diarize: false,
    }
}

#[test]
fn old_job_json_loads_and_a_job_without_speakers_keeps_its_view() {
    let rec = JobRecord::new(
        "job_aaaaaaaaaaaaaaaa".into(),
        opts(),
        Source::Path { path: "/a".into() },
        1,
    );
    let mut stored: Value = serde_json::to_value(&rec).unwrap();
    assert!(stored.get("diarization").is_none());
    assert!(stored["options"].get("diarize").is_none());
    assert!(rec.view().get("diarization").is_none());
    stored["options"].as_object_mut().unwrap().remove("diarize");
    let back: JobRecord = serde_json::from_value(stored).unwrap();
    assert!(!back.options.diarize && back.diarization.is_none());

    let mut with = rec.clone();
    with.options.diarize = true;
    with.diarization = Some(DiarStatus::failed("diarization_failed"));
    assert_eq!(
        with.view()["diarization"],
        json!({"status": "failed", "error": "diarization_failed"})
    );
}

fn seg(id: usize, start: f64, end: f64, text: &str) -> Segment {
    Segment {
        id,
        seek_cs: 0,
        start,
        end,
        text: text.into(),
        tokens: vec![1],
        avg_logprob: -0.1,
        no_speech_prob: 0.0,
        words: vec![Word {
            word: text.trim().into(),
            start,
            end,
        }],
    }
}

/// Fake engine: every chunk yields one segment named after its index.
struct Fake {
    runs: AtomicUsize,
    gate: Option<Arc<AtomicBool>>,
}

impl Transcriber for Fake {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        let n = self.runs.fetch_add(1, Ordering::SeqCst);
        if let Some(g) = &self.gate {
            while !g.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        Ok(Transcription {
            language: Some("en".into()),
            segments: vec![seg(0, 0.0, 1.0, &format!(" chunk{n}"))],
            ..Default::default()
        })
    }
}

fn manager(tag: &str, engine: Arc<dyn Transcriber>) -> (Arc<JobManager>, PathBuf) {
    let base = tmp(tag);
    let models = base.join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("ggml-base.bin"), b"fake").unwrap();
    let mut cfg = Config::default();
    cfg.jobs.dir = base.join("jobs").display().to_string();
    cfg.jobs.path_roots = vec![base.display().to_string()];
    let registry = Arc::new(Registry::new(vec![models], Default::default()));
    let m = JobManager::open(Arc::new(cfg), registry, engine).unwrap();
    (m, base)
}

/// Reopens a store once the previous manager is gone; a child forked by another test may hold the lock for a moment.
fn reopen(
    cfg: Arc<Config>,
    registry: Arc<Registry>,
    engine: Arc<dyn Transcriber>,
) -> Arc<JobManager> {
    let end = Instant::now() + Duration::from_secs(30);
    while Instant::now() < end {
        match JobManager::open(cfg.clone(), registry.clone(), engine.clone()) {
            Ok(m) => return m,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => panic!("{e}"),
        }
    }
    panic!("the jobs directory stayed locked");
}

fn fake() -> Arc<Fake> {
    Arc::new(Fake {
        runs: AtomicUsize::new(0),
        gate: None,
    })
}

fn wait_for(m: &JobManager, id: &str, want: Status) -> JobRecord {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        let r = m.get(id).unwrap();
        if r.status == want {
            return r;
        }
        assert!(Instant::now() < end, "job stuck in {:?}", r.status);
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn finished_job(m: &JobManager, id: &str, status: Status, finished_ms: u64) {
    let mut rec = JobRecord::new(id.into(), opts(), Source::Path { path: "/x".into() }, 1);
    rec.status = status;
    rec.finished_ms = Some(finished_ms);
    m.store.write_job(&rec).unwrap();
    m.state().jobs.insert(id.into(), rec);
}

/// Fake engine whose every chunk fails with a message that names a model file.
struct PathError;

impl Transcriber for PathError {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        Err(EngineError::Run(
            "cannot load /srv/My Models/x.gguf: bad magic".into(),
        ))
    }
}

#[test]
fn an_engine_error_reaches_the_job_without_the_path() {
    let (m, base) = manager("error-path", Arc::new(PathError));
    let id = "job_aaaaaaaaaaaaaaaa";
    std::fs::copy(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/jfk.wav"),
        base.join("jfk.wav"),
    )
    .unwrap();
    let path = base.join("jfk.wav").display().to_string();
    m.submit(id.into(), opts(), Source::Path { path }).unwrap();
    m.start();
    let rec = wait_for(&m, id, Status::Failed);
    let want = "transcription failed: cannot load <path> bad magic";
    assert_eq!(rec.error.as_deref(), Some(want));
    assert_eq!(rec.view()["error"], json!(want));
    m.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn a_speaker_pass_failing_during_a_stop_is_not_recorded() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (m, dir) = manager("diar-stop", fake());
    let id = "job_aaaaaaaaaaaaaaaa";
    let options = JobOptions {
        diarize: true,
        ..opts()
    };
    let source = Source::Path { path: "/x".into() };
    m.submit(id.into(), options, source).unwrap();
    assert_eq!(m.claim_next().as_deref(), Some(id));
    let running = DiarStatus::of(DiarState::Running);
    assert!(m.update_running(id, |r| r.diarization = Some(running.clone())));
    let handle = rt.spawn(async {
        Err(DiarError {
            param: "x_diarize",
            code: "diarization_failed",
            message: "killed".into(),
        })
    });
    let end = Instant::now() + Duration::from_secs(20);
    while !handle.is_finished() {
        assert!(Instant::now() < end, "the pass never finished");
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut pass = Some(Pass {
        handle,
        rt: rt.handle().clone(),
    });
    m.begin_shutdown();
    let settled = m.settle_diarization(id, &mut pass, true, &AtomicBool::new(false));
    assert!(matches!(settled, Err(Stop::Halted)));
    assert_eq!(m.get(id).unwrap().diarization, Some(running));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_second_open_on_the_same_jobs_dir_is_refused_and_touches_nothing() {
    let (m, base) = manager("lock", fake());
    let mut rec = JobRecord::new(
        "job_aaaaaaaaaaaaaaaa".into(),
        opts(),
        Source::Path { path: "/x".into() },
        1,
    );
    rec.status = Status::Running;
    m.store.write_job(&rec).unwrap();
    let mut cfg = Config::default();
    cfg.jobs.dir = base.join("jobs").display().to_string();
    let registry = Arc::new(Registry::new(vec![base.join("models")], Default::default()));
    let err = JobManager::open(Arc::new(cfg.clone()), registry.clone(), fake())
        .err()
        .expect("the second manager is refused");
    assert_eq!(err.kind(), std::io::ErrorKind::WouldBlock);
    assert!(err.to_string().contains("in use by another hark"), "{err}");
    let on_disk = m.store.read_job("job_aaaaaaaaaaaaaaaa").unwrap();
    assert_eq!(on_disk.status, Status::Running, "not recovered or requeued");
    drop(m);
    let again = reopen(Arc::new(cfg), registry, fake());
    assert_eq!(
        again.get("job_aaaaaaaaaaaaaaaa").unwrap().status,
        Status::Queued,
        "the lock is released with the first manager"
    );
}

#[test]
fn a_submit_that_cannot_write_job_json_leaves_no_staged_upload() {
    let (m, base) = manager("submit-fail", fake());
    let id = "job_aaaaaaaaaaaaaaaa";
    let file = m.stage_upload(id, b"some audio").unwrap();
    // A directory where job.json goes: the rename onto it fails.
    std::fs::create_dir(m.store.job_dir(id).join("job.json")).unwrap();
    let err = m
        .submit(id.into(), opts(), Source::Upload { file })
        .unwrap_err();
    assert!(matches!(err, JobError::Io(_)), "{err:?}");
    assert!(!m.store.job_dir(id).exists());
    assert!(m.get(id).is_none());

    let audio = base.join("talk.wav");
    std::fs::write(&audio, b"the original").unwrap();
    let id = "job_bbbbbbbbbbbbbbbb";
    std::fs::create_dir_all(m.store.job_dir(id).join("job.json")).unwrap();
    let path = audio.display().to_string();
    let err = m
        .submit(id.into(), opts(), Source::Path { path })
        .unwrap_err();
    assert!(matches!(err, JobError::Io(_)), "{err:?}");
    assert!(m.get(id).is_none());
    assert_eq!(std::fs::read(&audio).unwrap(), b"the original");
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn a_job_directory_without_a_job_json_is_removed_at_startup() {
    let (m, base) = manager("orphan", fake());
    let dir = base.join("jobs").join("job_bbbbbbbbbbbbbbbb");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("upload.bin"), b"left behind").unwrap();
    drop(m);
    let mut cfg = Config::default();
    cfg.jobs.dir = base.join("jobs").display().to_string();
    let registry = Arc::new(Registry::new(vec![base.join("models")], Default::default()));
    let again = reopen(Arc::new(cfg), registry, fake());
    assert!(!dir.exists());
    assert!(again.list(None, 10).is_empty());
}

#[test]
fn job_ids_are_random_base32_and_valid() {
    let mut seen = std::collections::HashSet::new();
    for _ in 0..1000 {
        let id = new_job_id().unwrap();
        assert_eq!(id.len(), 20, "{id}");
        assert!(id.starts_with("job_"));
        assert!(
            id[4..]
                .bytes()
                .all(|b| b.is_ascii_lowercase() || (b'2'..=b'7').contains(&b)),
            "{id}"
        );
        assert!(valid_job_id(&id));
        assert!(seen.insert(id), "duplicate id");
    }
    for bad in [
        "",
        "job_",
        "job_ABCDEFGHIJKLMNOP",
        "job_abcdefghijklmnop1",
        "job_abcdefghijklmno1",
        "job_../etc/passwd..",
        "xxx_abcdefghijklmnop",
    ] {
        assert!(!valid_job_id(bad), "{bad:?}");
    }
}

#[test]
fn a_crash_before_the_rename_keeps_the_previous_job_json() {
    let d = tmp("atomic");
    let store = JobStore::open(&d.join("jobs")).unwrap();
    let mut rec = JobRecord::new(
        "job_aaaaaaaaaaaaaaaa".into(),
        opts(),
        Source::Path { path: "/x".into() },
        5,
    );
    store.write_job(&rec).unwrap();
    rec.progress = 0.5;
    let path = store.job_dir(&rec.id).join("job.json");
    let tmp_file = write_tmp(&path, &serde_json::to_vec(&rec).unwrap()).unwrap();
    assert!(tmp_file.exists(), "the new content sits in the temp file");
    let read = store.read_job(&rec.id).unwrap();
    assert_eq!(read.progress, 0.0, "the old job.json is untouched");
    assert!(store.ids().contains(&rec.id));
    commit_tmp(&tmp_file, &path).unwrap();
    assert_eq!(store.read_job(&rec.id).unwrap().progress, 0.5);
    assert!(!tmp_file.exists());
}

#[cfg(unix)]
#[test]
fn the_store_is_private_and_chunks_count_from_zero() {
    use std::os::unix::fs::MetadataExt;
    let d = tmp("store");
    let store = JobStore::open(&d.join("jobs")).unwrap();
    assert_eq!(
        std::fs::metadata(d.join("jobs")).unwrap().mode() & 0o777,
        0o700
    );
    let id = "job_aaaaaaaaaaaaaaaa";
    store
        .write_job(&JobRecord::new(
            id.into(),
            opts(),
            Source::Path { path: "/x".into() },
            1,
        ))
        .unwrap();
    assert_eq!(store.done_chunks(id), 0);
    for index in [0usize, 1] {
        store
            .write_chunk(
                id,
                &ChunkFile {
                    index,
                    span: [0, 1],
                    language: None,
                    detected: None,
                    segments: vec![],
                },
            )
            .unwrap();
    }
    store
        .write_chunk(
            id,
            &ChunkFile {
                index: 3,
                span: [0, 1],
                language: None,
                detected: None,
                segments: vec![],
            },
        )
        .unwrap();
    assert_eq!(store.done_chunks(id), 2, "a gap ends the finished run");
    store.write_audio(id, &[0.5, -0.25]).unwrap();
    assert_eq!(store.read_audio(id).unwrap(), vec![0.5, -0.25]);
}

#[test]
fn running_jobs_requeue_at_their_checkpoint_and_corrupt_dirs_are_skipped() {
    let (m, base) = manager("recover", fake());
    let id = "job_bbbbbbbbbbbbbbbb";
    let mut rec = JobRecord::new(id.into(), opts(), Source::Path { path: "/x".into() }, 10);
    rec.status = Status::Running;
    rec.progress = 0.4;
    m.store.write_job(&rec).unwrap();
    for index in 0..2 {
        m.store
            .write_chunk(
                id,
                &ChunkFile {
                    index,
                    span: [0, 1],
                    language: None,
                    detected: None,
                    segments: vec![],
                },
            )
            .unwrap();
    }
    let bad = base.join("jobs").join("job_cccccccccccccccc");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("job.json"), b"{ not json").unwrap();
    let empty = base.join("jobs").join("job_dddddddddddddddd");
    std::fs::create_dir_all(&empty).unwrap();
    std::fs::create_dir_all(base.join("jobs").join("not-a-job")).unwrap();
    let (cfg, registry, engine) = (m.cfg.clone(), m.registry.clone(), m.engine.clone());
    drop(m);

    let m2 = reopen(cfg, registry, engine);
    let r = m2.get(id).unwrap();
    assert_eq!(r.status, Status::Queued);
    assert_eq!(r.resumed_from_chunk, Some(2));
    assert_eq!(m2.store.read_job(id).unwrap().status, Status::Queued);
    assert!(m2.get("job_cccccccccccccccc").is_none());
    assert!(m2.get("job_dddddddddddddddd").is_none());
    assert_eq!(m2.list(None, 100).len(), 1);
}

#[test]
fn expiry_deletes_old_finished_jobs_only() {
    let (m, _) = manager("expiry", fake());
    let day = DAY_MS;
    let now = 100 * day;
    finished_job(&m, "job_aaaaaaaaaaaaaaaa", Status::Succeeded, now - 8 * day);
    finished_job(&m, "job_bbbbbbbbbbbbbbbb", Status::Failed, now - 7 * day);
    finished_job(&m, "job_cccccccccccccccc", Status::Cancelled, now - 6 * day);
    finished_job(&m, "job_dddddddddddddddd", Status::Succeeded, now - 1);
    for (id, status) in [
        ("job_eeeeeeeeeeeeeeee", Status::Queued),
        ("job_ffffffffffffffff", Status::Running),
    ] {
        let mut rec = JobRecord::new(id.into(), opts(), Source::Path { path: "/x".into() }, 1);
        rec.status = status;
        m.store.write_job(&rec).unwrap();
        m.state().jobs.insert(id.into(), rec);
    }
    assert_eq!(m.sweep_expired(now), 2);
    for gone in ["job_aaaaaaaaaaaaaaaa", "job_bbbbbbbbbbbbbbbb"] {
        assert!(m.get(gone).is_none());
        assert!(!m.store.job_dir(gone).exists());
    }
    for kept in [
        "job_cccccccccccccccc",
        "job_dddddddddddddddd",
        "job_eeeeeeeeeeeeeeee",
        "job_ffffffffffffffff",
    ] {
        assert!(m.get(kept).is_some(), "{kept}");
        assert!(m.store.job_dir(kept).exists(), "{kept}");
    }
    assert_eq!(
        m.sweep_expired(now + 365 * day),
        2,
        "only finished jobs ever expire"
    );
}

/// A manager over the jobs directory of `base` that keeps results for two days.
fn keeping_two_days(base: &std::path::Path) -> Arc<JobManager> {
    let mut cfg = Config::default();
    cfg.jobs.dir = base.join("jobs").display().to_string();
    cfg.jobs.keep_results_days = 2;
    let registry = Arc::new(Registry::new(vec![base.join("models")], Default::default()));
    reopen(Arc::new(cfg), registry, fake())
}

#[test]
fn a_start_removes_the_results_older_than_keep_results_days() {
    let (m, base) = manager("keep-start", fake());
    let ago = |days| now_ms() - days * DAY_MS;
    finished_job(&m, "job_aaaaaaaaaaaaaaaa", Status::Succeeded, ago(3));
    finished_job(&m, "job_bbbbbbbbbbbbbbbb", Status::Succeeded, ago(1));
    let mut running = JobRecord::new(
        "job_cccccccccccccccc".into(),
        opts(),
        Source::Path { path: "/x".into() },
        1,
    );
    running.status = Status::Running;
    m.store.write_job(&running).unwrap();
    drop(m);

    let again = keeping_two_days(&base);
    assert!(again.get("job_aaaaaaaaaaaaaaaa").is_none());
    assert!(!again.store.job_dir("job_aaaaaaaaaaaaaaaa").exists());
    assert!(again.get("job_bbbbbbbbbbbbbbbb").is_some());
    assert!(again.get("job_cccccccccccccccc").is_some());
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn the_periodic_sweep_removes_old_results_and_never_a_running_job() {
    let (m, base) = manager("keep-sweep", fake());
    drop(m);
    let m = keeping_two_days(&base);
    m.start_sweeping(Duration::from_millis(10));
    let ago = |days| now_ms() - days * DAY_MS;
    finished_job(&m, "job_bbbbbbbbbbbbbbbb", Status::Succeeded, ago(1));
    // A finish time on a running job, so that only its status protects it.
    finished_job(&m, "job_cccccccccccccccc", Status::Running, ago(3));
    finished_job(&m, "job_aaaaaaaaaaaaaaaa", Status::Succeeded, ago(3));
    let dir = m.store.job_dir("job_aaaaaaaaaaaaaaaa");
    let end = Instant::now() + Duration::from_secs(20);
    while dir.exists() {
        assert!(Instant::now() < end, "the old result was never swept");
        std::thread::sleep(Duration::from_millis(10));
    }
    m.stop();
    assert!(m.get("job_aaaaaaaaaaaaaaaa").is_none());
    for kept in ["job_bbbbbbbbbbbbbbbb", "job_cccccccccccccccc"] {
        assert!(m.get(kept).is_some(), "{kept}");
        assert!(m.store.job_dir(kept).exists(), "{kept}");
    }
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn list_is_newest_first_and_filters_by_status() {
    let (m, _) = manager("list", fake());
    for (i, (id, status)) in [
        ("job_aaaaaaaaaaaaaaaa", Status::Succeeded),
        ("job_bbbbbbbbbbbbbbbb", Status::Failed),
        ("job_cccccccccccccccc", Status::Succeeded),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rec = JobRecord::new(
            id.into(),
            opts(),
            Source::Path { path: "/x".into() },
            1000 + i as u64,
        );
        rec.status = status;
        rec.finished_ms = Some(2000);
        m.state().jobs.insert(id.into(), rec);
    }
    let ids =
        |s: Option<Status>, n| -> Vec<String> { m.list(s, n).into_iter().map(|r| r.id).collect() };
    assert_eq!(
        ids(None, 10),
        [
            "job_cccccccccccccccc",
            "job_bbbbbbbbbbbbbbbb",
            "job_aaaaaaaaaaaaaaaa"
        ]
    );
    assert_eq!(
        ids(Some(Status::Succeeded), 10),
        ["job_cccccccccccccccc", "job_aaaaaaaaaaaaaaaa"]
    );
    assert_eq!(ids(None, 1), ["job_cccccccccccccccc"]);
    assert!(ids(Some(Status::Running), 10).is_empty());
}

#[test]
fn a_job_runs_to_a_stored_result_and_drops_its_audio() {
    let (m, base) = manager("run", fake());
    let wav = base.join("a.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&wav, spec).unwrap();
    for _ in 0..(16000 * 3) {
        w.write_sample(0i16).unwrap();
    }
    w.finalize().unwrap();
    m.start();
    let rec = m
        .submit(
            "job_gggggggggggggggg".into(),
            opts(),
            Source::Path {
                path: wav.display().to_string(),
            },
        )
        .unwrap();
    let done = wait_for(&m, &rec.id, Status::Succeeded);
    assert_eq!(done.progress, 1.0);
    assert_eq!(done.audio_seconds, Some(3.0));
    assert!(done.finished_ms.is_some() && done.started_ms.is_some());
    let end = Instant::now() + Duration::from_secs(20);
    while m.store.audio_path(&rec.id).exists() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        !m.store.audio_path(&rec.id).exists(),
        "audio.f32 is deleted on success"
    );
    let (r, _) = m.result(&rec.id).unwrap();
    assert_eq!(r.language.as_deref(), Some("en"));
    assert_eq!(r.segments.len(), 1);
    assert_eq!(r.segments[0].text, " chunk0");
    m.stop();
}

#[test]
fn a_job_that_cannot_decode_fails_with_a_message() {
    crate::require::ffmpeg();
    let (m, base) = manager("fail", fake());
    let junk = base.join("junk.bin");
    std::fs::write(&junk, b"definitely not audio").unwrap();
    m.start();
    let rec = m
        .submit(
            "job_hhhhhhhhhhhhhhhh".into(),
            opts(),
            Source::Path {
                path: junk.display().to_string(),
            },
        )
        .unwrap();
    let done = wait_for(&m, &rec.id, Status::Failed);
    assert!(done.error.unwrap().contains("could not decode"));
    assert!(matches!(m.result(&rec.id), Err(JobError::Failed(_))));
    m.stop();
}

const OPTIONS_1_1_1: &str = r#"{"model":"base","language":null,"prompt":null,"vocabulary":["Kubernetes"],"temperature":0.0,"vad":null,"granularities":[],"response_format":null}"#;

#[test]
fn job_options_from_1_1_1_load_without_keywords_and_serialise_unchanged() {
    let o: JobOptions = serde_json::from_str(OPTIONS_1_1_1).unwrap();
    assert!(o.keywords.is_empty());
    assert_eq!(o, opts());
    assert_eq!(serde_json::to_string(&o).unwrap(), OPTIONS_1_1_1);
    assert!(o.decode_options().keywords.is_empty());
}

#[test]
fn job_options_keywords_round_trip_and_reach_the_decode_options() {
    let mut o = opts();
    o.keywords = vec!["Ghidra".into(), "Zstandard".into()];
    let json = serde_json::to_string(&o).unwrap();
    assert!(json.contains(r#""keywords":["Ghidra","Zstandard"]"#));
    let back: JobOptions = serde_json::from_str(&json).unwrap();
    assert_eq!(back, o);
    assert_eq!(back.decode_options().keywords, ["Ghidra", "Zstandard"]);
}

/// Fake engine that applies the rules it is given, as `WhisperEngine::run` does.
struct Applying;

impl Transcriber for Applying {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        let mut segments = vec![seg(0, 0.0, 1.0, " okpi")];
        pipeline::correct_segments(&mut segments, &o.corrections);
        Ok(Transcription {
            segments,
            ..Default::default()
        })
    }
}

fn rules(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(f, t)| (f.to_string(), t.to_string()))
        .collect()
}

#[test]
fn corrections_are_stored_at_submit_and_applied_to_the_result_once() {
    for (tag, engine) in [
        (
            "fix-raw",
            Arc::new(Fake {
                runs: AtomicUsize::new(0),
                gate: None,
            }) as Arc<dyn Transcriber>,
        ),
        ("fix-applying", Arc::new(Applying)),
    ] {
        let said = if tag == "fix-raw" { "chunk0" } else { "okpi" };
        let (m, base) = manager(tag, engine);
        let wav = base.join("c.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&wav, spec).unwrap();
        for _ in 0..(16000 * 3) {
            w.write_sample(0i16).unwrap();
        }
        w.finalize().unwrap();
        m.start();
        let mut o = opts();
        // Chaining rules: a second pass would turn "mid" into "end".
        o.corrections = rules(&[(said, "mid"), ("mid", "end")]);
        let rec = m
            .submit(
                "job_cccccccccccccccc".into(),
                o.clone(),
                Source::Path {
                    path: wav.display().to_string(),
                },
            )
            .unwrap();
        wait_for(&m, &rec.id, Status::Succeeded);
        let stored: Value = serde_json::from_slice(
            &std::fs::read(m.store.job_dir(&rec.id).join("job.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            stored["options"]["corrections"],
            json!([[said, "mid"], ["mid", "end"]])
        );
        assert_eq!(m.get(&rec.id).unwrap().options, o);
        let (r, _) = m.result(&rec.id).unwrap();
        assert_eq!(r.segments[0].text, " mid", "{tag}");
        assert_eq!(r.segments[0].words[0].word, "mid", "{tag}");
        m.stop();
    }
}

#[test]
fn job_json_without_corrections_loads_and_rules_reach_the_decode_options() {
    let rec = JobRecord::new(
        "job_aaaaaaaaaaaaaaaa".into(),
        opts(),
        Source::Path { path: "/a".into() },
        1,
    );
    let stored = serde_json::to_string(&rec).unwrap();
    assert!(!stored.contains("corrections"), "{stored}");
    let back: JobRecord = serde_json::from_str(&stored).unwrap();
    assert!(back.options.corrections.is_empty());
    assert!(back.options.decode_options().corrections.is_empty());
    let mut with = opts();
    with.corrections = rules(&[("OKPI", "OKAPI")]);
    let json = serde_json::to_string(&with).unwrap();
    let back: JobOptions = serde_json::from_str(&json).unwrap();
    assert_eq!(back.decode_options().corrections, with.corrections);
}

/// Fake engine that records the keywords it is given and refuses them as too long.
struct Refusing {
    seen: Mutex<Vec<Vec<String>>>,
}

impl Transcriber for Refusing {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        self.seen.lock().unwrap().push(o.keywords.clone());
        Err(EngineError::KeywordsTooLong {
            needed: 300,
            limit: 223,
        })
    }
}

#[test]
fn a_job_whose_keywords_do_not_fit_fails_with_the_message() {
    let eng = Arc::new(Refusing {
        seen: Mutex::new(Vec::new()),
    });
    let (m, base) = manager("keywords-long", eng.clone());
    let wav = base.join("k.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&wav, spec).unwrap();
    for _ in 0..(16000 * 3) {
        w.write_sample(0i16).unwrap();
    }
    w.finalize().unwrap();
    m.start();
    let mut o = opts();
    o.keywords = vec!["Ghidra".into()];
    let rec = m
        .submit(
            "job_kkkkkkkkkkkkkkkk".into(),
            o,
            Source::Path {
                path: wav.display().to_string(),
            },
        )
        .unwrap();
    let done = wait_for(&m, &rec.id, Status::Failed);
    assert_eq!(
        done.error.as_deref(),
        Some("keywords and prompt need 300 prompt tokens; the model keeps at most 223")
    );
    assert_eq!(*eng.seen.lock().unwrap(), [vec!["Ghidra".to_string()]]);
    assert!(matches!(m.result(&rec.id), Err(JobError::Failed(_))));
    m.stop();
}

struct NoRoom;

impl Transcriber for NoRoom {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        Err(EngineError::NoGpuMemory {
            model: "small".into(),
            need_mib: 1600,
            free_mib: 12,
        })
    }
}

#[test]
fn a_job_refused_for_gpu_memory_fails_with_the_message() {
    let (m, base) = manager("no-gpu-room", Arc::new(NoRoom));
    let wav = base.join("n.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&wav, spec).unwrap();
    for _ in 0..(16000 * 3) {
        w.write_sample(0i16).unwrap();
    }
    w.finalize().unwrap();
    m.start();
    let rec = m
        .submit(
            "job_nnnnnnnnnnnnnnnn".into(),
            opts(),
            Source::Path {
                path: wav.display().to_string(),
            },
        )
        .unwrap();
    let done = wait_for(&m, &rec.id, Status::Failed);
    assert_eq!(
        done.error.as_deref(),
        Some(
            "not enough free GPU memory to load small beside the default model: needs about 1600 MiB, 12 MiB free; try again later or use the default model"
        )
    );
    m.stop();
}

#[test]
fn cancel_then_delete_and_result_of_unfinished_jobs() {
    let gate = Arc::new(AtomicBool::new(false));
    let eng = Arc::new(Fake {
        runs: AtomicUsize::new(0),
        gate: Some(gate.clone()),
    });
    let (m, base) = manager("cancel", eng);
    let wav = base.join("b.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&wav, spec).unwrap();
    for _ in 0..(16000 * 3) {
        w.write_sample(0i16).unwrap();
    }
    w.finalize().unwrap();
    let src = Source::Path {
        path: wav.display().to_string(),
    };
    m.start();
    let rec = m
        .submit("job_iiiiiiiiiiiiiiii".into(), opts(), src)
        .unwrap();
    wait_for(&m, &rec.id, Status::Running);
    assert!(matches!(m.result(&rec.id), Err(JobError::NotFinished)));
    let (kind, snap) = m.remove(&rec.id).unwrap();
    assert_eq!(kind, Removed::Cancelled);
    assert_eq!(snap.status, Status::Cancelled);
    assert_eq!(m.get(&rec.id).unwrap().status, Status::Cancelled);
    gate.store(true, Ordering::SeqCst);
    let (kind, _) = m.remove(&rec.id).unwrap();
    assert_eq!(kind, Removed::Deleted);
    assert!(m.get(&rec.id).is_none());
    assert!(!m.store.job_dir(&rec.id).exists());
    assert!(matches!(m.remove(&rec.id), Err(JobError::NotFound)));
    m.stop();
}

#[cfg(unix)]
#[test]
fn job_paths_must_resolve_inside_a_root() {
    let base = tmp("paths");
    let root = base.join("root");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(root.join("in.wav"), b"x").unwrap();
    std::fs::write(outside.join("out.wav"), b"x").unwrap();
    std::os::unix::fs::symlink(outside.join("out.wav"), root.join("link.wav")).unwrap();
    std::os::unix::fs::symlink(&outside, root.join("dirlink")).unwrap();
    let roots = vec![root.display().to_string()];
    let ok = resolve_job_path(&root.join("in.wav").display().to_string(), &roots);
    assert_eq!(
        ok,
        Some(std::fs::canonicalize(root.join("in.wav")).unwrap())
    );
    for bad in [
        outside.join("out.wav").display().to_string(),
        root.join("link.wav").display().to_string(),
        root.join("dirlink/out.wav").display().to_string(),
        format!("{}/../outside/out.wav", root.display()),
        root.display().to_string(),
        root.join("missing.wav").display().to_string(),
        "relative.wav".into(),
        String::new(),
    ] {
        assert!(resolve_job_path(&bad, &roots).is_none(), "{bad:?}");
    }
    assert!(resolve_job_path(&root.join("in.wav").display().to_string(), &[]).is_none());
}

#[test]
fn stored_result_round_trips() {
    let r = StoredResult {
        language: Some("en".into()),
        duration: 4.5,
        temperature: 0.2,
        segments: vec![seg(0, 0.0, 1.0, " hi")],
        repetitions: 0,
    };
    let back: StoredResult = serde_json::from_slice(&serde_json::to_vec(&r).unwrap()).unwrap();
    assert_eq!(back, r);
    assert_eq!(back.transcription().text(), "hi");
}

/// Plans four 1 s chunks and records which indexes the runner asks for.
struct Planned {
    seen: Mutex<Vec<usize>>,
}

impl Transcriber for Planned {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        unreachable!("run_job_chunk is overridden")
    }

    fn plan_chunks(&self, audio: &[f32], _o: &DecodeOptions, _c: &AtomicBool) -> Option<Vec<Span>> {
        let n = audio.len() / 16000;
        Some(
            (0..n)
                .map(|i| Span {
                    start: i * 16000,
                    end: (i + 1) * 16000,
                })
                .collect(),
        )
    }

    fn run_job_chunk(&self, c: &JobChunk) -> Result<crate::scheduler::ChunkOut, EngineError> {
        self.seen.lock().unwrap().push(c.index);
        let t = c.index as f64;
        Ok(crate::scheduler::ChunkOut {
            segments: vec![seg(0, t, t + 1.0, &format!(" new{}", c.index))],
            detected: Some("fr".into()),
        })
    }
}

#[test]
fn a_restarted_job_resumes_at_its_first_unfinished_chunk() {
    let eng = Arc::new(Planned {
        seen: Mutex::new(Vec::new()),
    });
    let (m, _) = manager("resume", eng.clone());
    let id = "job_jjjjjjjjjjjjjjjj";
    let mut rec = JobRecord::new(
        id.into(),
        opts(),
        Source::Path {
            path: "/gone".into(),
        },
        10,
    );
    rec.status = Status::Running;
    rec.chunks = Some((0..4).map(|i| [i * 16000, (i + 1) * 16000]).collect());
    rec.language = Some("fr".into());
    m.store.write_job(&rec).unwrap();
    m.store.write_audio(id, &vec![0.0; 4 * 16000]).unwrap();
    for index in 0..2 {
        let t = index as f64;
        m.store
            .write_chunk(
                id,
                &ChunkFile {
                    index,
                    span: [index * 16000, (index + 1) * 16000],
                    language: Some("fr".into()),
                    detected: Some("fr".into()),
                    segments: vec![seg(0, t, t + 1.0, &format!(" old{index}"))],
                },
            )
            .unwrap();
    }
    let (cfg, registry) = (m.cfg.clone(), m.registry.clone());
    drop(m);

    let m2 = reopen(cfg, registry, eng.clone());
    assert_eq!(m2.get(id).unwrap().resumed_from_chunk, Some(2));
    m2.start();
    let done = wait_for(&m2, id, Status::Succeeded);
    assert_eq!(done.resumed_from_chunk, Some(2));
    assert_eq!(
        *eng.seen.lock().unwrap(),
        vec![2, 3],
        "chunks 0 and 1 were not redone"
    );
    let (r, _) = m2.result(id).unwrap();
    let texts: Vec<&str> = r.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(texts, [" old0", " old1", " new2", " new3"]);
    assert_eq!(r.language.as_deref(), Some("fr"));
    assert!(r.segments.windows(2).all(|w| w[0].end <= w[1].start));
    assert_eq!(
        r.segments.iter().map(|s| s.id).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    m2.stop();
}

#[test]
fn an_old_diarization_file_loads_and_is_rewritten_with_the_same_bytes() {
    let d = tmp("old-diarization");
    let store = JobStore::open(&d.join("jobs")).unwrap();
    let old = r#"{"duration":4.0,"turns":[{"slot":1,"start_ms":0,"end_ms":1000},{"slot":0,"start_ms":1000,"end_ms":4000}]}"#;
    let file = store.job_dir("job_a").join("diarization.json");
    std::fs::create_dir(store.job_dir("job_a")).unwrap();
    std::fs::write(&file, old).unwrap();
    let read = store.read_diarization("job_a").unwrap();
    let turns: Vec<(u8, i64, i64)> = read
        .turns
        .iter()
        .map(|t| (t.slot, t.start_ms, t.end_ms))
        .collect();
    assert_eq!(turns, [(1, 0, 1000), (0, 1000, 4000)]);
    assert_eq!(read.duration, 4.0);
    store.write_diarization("job_a", &read).unwrap();
    assert_eq!(std::fs::read_to_string(file).unwrap(), old);
    let _ = std::fs::remove_dir_all(d);
}

/// Stores `left` chunks of a run, then panics, which ends the runner thread with the job still running.
struct Crasher {
    left: AtomicUsize,
    crashed: AtomicBool,
}

impl Transcriber for Crasher {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        unreachable!("run_job_chunk is overridden")
    }

    fn plan_chunks(&self, _a: &[f32], _o: &DecodeOptions, _c: &AtomicBool) -> Option<Vec<Span>> {
        Some(
            (0..4)
                .map(|i| Span {
                    start: i * 16000,
                    end: (i + 1) * 16000,
                })
                .collect(),
        )
    }

    fn run_job_chunk(&self, c: &JobChunk) -> Result<crate::scheduler::ChunkOut, EngineError> {
        if self.left.load(Ordering::SeqCst) == 0 {
            self.crashed.store(true, Ordering::SeqCst);
            panic!("simulated crash");
        }
        self.left.fetch_sub(1, Ordering::SeqCst);
        let t = c.index as f64;
        Ok(crate::scheduler::ChunkOut {
            segments: vec![seg(0, t, t + 1.0, &format!(" c{}", c.index))],
            detected: Some("en".into()),
        })
    }
}

fn job_json(m: &JobManager, id: &str) -> Value {
    let path = m.store.job_dir(id).join("job.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Starts `m`, lets its run store `chunks` chunks and crash, then opens the store again.
fn crash_after(m: Arc<JobManager>, engine: &Arc<Crasher>, chunks: usize) -> Arc<JobManager> {
    engine.left.store(chunks, Ordering::SeqCst);
    engine.crashed.store(false, Ordering::SeqCst);
    m.start();
    let end = Instant::now() + Duration::from_secs(20);
    while !engine.crashed.load(Ordering::SeqCst) {
        assert!(Instant::now() < end, "the run never reached the crash");
        std::thread::sleep(Duration::from_millis(5));
    }
    m.stop();
    let (cfg, registry) = (m.cfg.clone(), m.registry.clone());
    drop(m);
    reopen(cfg, registry, engine.clone())
}

fn crasher() -> Arc<Crasher> {
    Arc::new(Crasher {
        left: AtomicUsize::new(0),
        crashed: AtomicBool::new(false),
    })
}

#[test]
fn a_job_that_crashes_hark_three_times_fails_and_the_next_one_runs() {
    let engine = crasher();
    let (mut m, base) = manager("crash-loop", engine.clone());
    let (bad, next) = ("job_aaaaaaaaaaaaaaaa", "job_bbbbbbbbbbbbbbbb");
    for id in [bad, next] {
        let file = m.stage_upload(id, b"audio").unwrap();
        m.submit(id.into(), opts(), Source::Upload { file })
            .unwrap();
        m.store.write_audio(id, &vec![0.0; 4 * 16000]).unwrap();
    }
    for crash in 1..=2 {
        m = crash_after(m, &engine, 0);
        let rec = m.get(bad).unwrap();
        assert_eq!(rec.status, Status::Queued, "after crash {crash}");
        assert_eq!(job_json(&m, bad)["attempts"], json!(crash));
        assert!(rec.view().get("attempts").is_none());
    }
    m = crash_after(m, &engine, 0);

    let rec = m.get(bad).unwrap();
    let want = "hark stopped unexpectedly 3 times while running this job";
    assert_eq!(rec.status, Status::Failed);
    assert_eq!(rec.error.as_deref(), Some(want));
    assert!(rec.finished_ms.is_some());
    assert_eq!(job_json(&m, bad)["status"], json!("failed"));
    assert_eq!(job_json(&m, bad)["error"], json!(want));
    assert!(
        !m.store.audio_path(bad).exists(),
        "the audio is left behind"
    );

    engine.left.store(4, Ordering::SeqCst);
    m.start();
    wait_for(&m, next, Status::Succeeded);
    assert_eq!(m.get(bad).unwrap().status, Status::Failed);
    m.stop();
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn a_job_that_crashed_three_times_while_decoding_loses_its_upload() {
    let (m, base) = manager("crash-decode", fake());
    let id = "job_aaaaaaaaaaaaaaaa";
    let file = m.stage_upload(id, b"audio").unwrap();
    let options = JobOptions {
        diarize: true,
        ..opts()
    };
    m.submit(id.into(), options, Source::Upload { file })
        .unwrap();
    let mut stored = job_json(&m, id);
    stored["status"] = json!("running");
    stored["attempts"] = json!(3);
    let path = m.store.job_dir(id).join("job.json");
    std::fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
    let upload = m.store.job_dir(id).join("upload.bin");
    assert!(upload.is_file());
    let (cfg, registry, engine) = (m.cfg.clone(), m.registry.clone(), m.engine.clone());
    drop(m);
    let m = reopen(cfg, registry, engine);
    let rec = m.get(id).unwrap();
    assert_eq!(rec.status, Status::Failed);
    assert_eq!(rec.diarization, Some(DiarStatus::failed("job_failed")));
    assert!(!upload.exists(), "the upload is left behind");
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn a_stored_chunk_resets_the_crash_count() {
    let engine = crasher();
    let (mut m, base) = manager("crash-progress", engine.clone());
    let id = "job_aaaaaaaaaaaaaaaa";
    let file = m.stage_upload(id, b"audio").unwrap();
    m.submit(id.into(), opts(), Source::Upload { file })
        .unwrap();
    m.store.write_audio(id, &vec![0.0; 4 * 16000]).unwrap();
    for (chunks, attempts) in [(0, 1), (0, 2), (1, 0), (0, 1), (0, 2), (1, 0), (1, 0)] {
        m = crash_after(m, &engine, chunks);
        assert_eq!(m.get(id).unwrap().status, Status::Queued);
        assert_eq!(job_json(&m, id)["attempts"], json!(attempts));
    }
    engine.left.store(4, Ordering::SeqCst);
    m.start();
    wait_for(&m, id, Status::Succeeded);
    m.stop();
    let _ = std::fs::remove_dir_all(base);
}

/// Holds every chunk until the run is cancelled.
struct UntilCancelled {
    entered: AtomicUsize,
}

impl Transcriber for UntilCancelled {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        unreachable!("run_job_chunk is overridden")
    }

    fn run_job_chunk(&self, c: &JobChunk) -> Result<crate::scheduler::ChunkOut, EngineError> {
        self.entered.fetch_add(1, Ordering::SeqCst);
        while !c.cancel.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(EngineError::Cancelled)
    }
}

#[test]
fn a_clean_stop_never_counts_as_a_crash() {
    let engine = Arc::new(UntilCancelled {
        entered: AtomicUsize::new(0),
    });
    let (mut m, base) = manager("clean-stops", engine.clone());
    let id = "job_aaaaaaaaaaaaaaaa";
    let file = m.stage_upload(id, b"audio").unwrap();
    m.submit(id.into(), opts(), Source::Upload { file })
        .unwrap();
    m.store.write_audio(id, &vec![0.0; 16000]).unwrap();
    for stop in 1..=4 {
        m.start();
        let end = Instant::now() + Duration::from_secs(20);
        while engine.entered.load(Ordering::SeqCst) < stop {
            assert!(Instant::now() < end, "run {stop} never started");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(job_json(&m, id)["attempts"], json!(1));
        m.stop();
        assert_eq!(job_json(&m, id)["attempts"], json!(0), "after stop {stop}");
        let (cfg, registry) = (m.cfg.clone(), m.registry.clone());
        drop(m);
        m = reopen(cfg, registry, engine.clone());
        assert_eq!(m.get(id).unwrap().status, Status::Queued);
    }
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn a_running_job_json_without_attempts_is_requeued() {
    let (m, base) = manager("old-attempts", fake());
    let id = "job_aaaaaaaaaaaaaaaa";
    let mut rec = JobRecord::new(id.into(), opts(), Source::Path { path: "/x".into() }, 1);
    rec.status = Status::Running;
    m.store.write_job(&rec).unwrap();
    let mut stored = job_json(&m, id);
    stored.as_object_mut().unwrap().remove("attempts");
    let path = m.store.job_dir(id).join("job.json");
    std::fs::write(path, serde_json::to_vec(&stored).unwrap()).unwrap();
    let (cfg, registry, engine) = (m.cfg.clone(), m.registry.clone(), m.engine.clone());
    drop(m);
    let m = reopen(cfg, registry, engine);
    assert_eq!(m.get(id).unwrap().status, Status::Queued);
    assert_eq!(job_json(&m, id)["attempts"], json!(0));
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn a_staged_name_that_leaves_the_job_directory_is_refused() {
    let (m, base) = manager("staged-name", fake());
    let id = "job_aaaaaaaaaaaaaaaa";
    for name in [
        "", "a/b", "/a", r"a\b", r"\a", r"..\a", r"C:\a", "C:a", "z:", ".hidden", "a\0b",
    ] {
        assert_eq!(m.store.staged_path(id, name), None, "{name:?}");
    }
    assert_eq!(
        m.store.staged_path(id, "upload.bin"),
        Some(m.store.job_dir(id).join("upload.bin"))
    );
    let _ = std::fs::remove_dir_all(base);
}
