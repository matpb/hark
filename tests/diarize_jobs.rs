//! Speakers on `POST /hark/v1/jobs` against a fake whisper engine and the fake `speaker-helper` (no GPU).

#![cfg(unix)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use hark::config::Config;
use hark::diarize::Diarizer;
use hark::engine::{DecodeOptions, EngineError, JobChunk, ModelRef, Transcriber};
use hark::jobs::{JobManager, JobOptions, Source, Status};
use hark::models::Registry;
use hark::pipeline::{Segment, Span, Transcription, Word};
use hark::scheduler::{ChunkOut, DeviceStatus, StatusReport};
use hark::server::{AppState, router};
use hark::vocabulary::VocabularyStore;

mod support;

const DIAR_FILE: &str = "Nemotron-3-Diarization.q8_0.gguf";

/// Slot 1 speaks first (letter A), slot 0 second (letter B).
const TURNS: &str = r#"[{"slot":1,"start":0.0,"end":1.0},{"slot":0,"start":1.0,"end":4.0}]"#;

fn word(w: &str, start: f64, end: f64) -> Word {
    Word {
        word: w.into(),
        start,
        end,
    }
}

fn segment(id: usize, start: f64, end: f64, text: &str, words: Vec<Word>) -> Segment {
    Segment {
        id,
        seek_cs: 0,
        start,
        end,
        text: text.into(),
        tokens: vec![1],
        avg_logprob: -0.25,
        no_speech_prob: 0.01,
        words,
    }
}

fn canned() -> Transcription {
    Transcription {
        language: Some("en".into()),
        segments: vec![
            segment(
                0,
                0.0,
                1.5,
                " Hello there friend.",
                vec![
                    word(" Hello", 0.0, 0.5),
                    word(" there", 0.5, 1.0),
                    word(" friend.", 1.0, 1.5),
                ],
            ),
            segment(
                1,
                2.0,
                3.5,
                " How are you.",
                vec![
                    word(" How", 2.0, 2.5),
                    word(" are", 2.5, 3.0),
                    word(" you.", 3.0, 3.5),
                ],
            ),
        ],
        ..Default::default()
    }
}

/// Answers every chunk with the canned transcript; chunks block while `hold` is set unless cancelled.
struct Eng {
    hold: AtomicBool,
    /// Chunks per job.
    spans: usize,
    /// Chunks from this index on block while `hold` is set.
    hold_from: usize,
    /// Chunks before `hold_from` block while this is set.
    hold_early: AtomicBool,
}

impl Eng {
    fn new(hold: bool) -> Eng {
        Eng {
            hold: AtomicBool::new(hold),
            spans: 1,
            hold_from: 0,
            hold_early: AtomicBool::new(false),
        }
    }
}

impl Transcriber for Eng {
    fn transcribe(
        &self,
        _: &ModelRef,
        _: &[f32],
        _: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        Ok(canned())
    }

    fn plan_chunks(&self, audio: &[f32], _: &DecodeOptions, _: &AtomicBool) -> Option<Vec<Span>> {
        let step = audio.len() / self.spans;
        Some(
            (0..self.spans)
                .map(|i| Span {
                    start: i * step,
                    end: if i + 1 == self.spans {
                        audio.len()
                    } else {
                        (i + 1) * step
                    },
                })
                .collect(),
        )
    }

    fn run_job_chunk(&self, chunk: &JobChunk) -> Result<ChunkOut, EngineError> {
        let gate = if chunk.index < self.hold_from {
            &self.hold_early
        } else {
            &self.hold
        };
        while gate.load(Ordering::SeqCst) {
            if chunk.cancel.load(Ordering::SeqCst) {
                return Err(EngineError::Cancelled);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if chunk.cancel.load(Ordering::SeqCst) {
            return Err(EngineError::Cancelled);
        }
        let t = canned();
        Ok(ChunkOut {
            segments: t.segments,
            detected: t.language,
        })
    }

    fn status(&self) -> StatusReport {
        StatusReport {
            device: DeviceStatus {
                name: "Test GPU".into(),
                index: Some(0),
                fell_back_from: None,
            },
            ..Default::default()
        }
    }
}

struct Opts {
    enabled: bool,
    helper: bool,
    /// Hand the shared diarizer to the job manager.
    attach: bool,
    run: bool,
    hold: bool,
    env: Vec<(&'static str, &'static str)>,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            enabled: true,
            helper: true,
            attach: true,
            run: true,
            hold: false,
            env: vec![("FAKE_TURNS", TURNS)],
        }
    }
}

struct Rig {
    app: Router,
    state: AppState,
    jobs: Arc<JobManager>,
    engine: Arc<Eng>,
    dir: PathBuf,
}

impl Rig {
    /// Lines the fake helper appended, one per offline start.
    fn starts(&self) -> usize {
        helper_runs(&self.dir)
    }

    /// Lets every pass held by `FAKE_HOLD` answer.
    fn release_pass(&self) {
        std::fs::write(self.dir.join("release"), b"").unwrap();
    }

    fn job_dir(&self, id: &str) -> PathBuf {
        self.dir.join("jobs").join(id)
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.jobs.stop();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn config(dir: &std::path::Path, o: &Opts) -> Config {
    support::require_python3();
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("ggml-base.bin"), b"x").unwrap();
    std::fs::write(models.join(DIAR_FILE), b"x").unwrap();
    let helper = dir.join("helper.sh");
    if o.helper {
        let mut env = vec![("FAKE_RUNS_FILE", dir.join("runs.txt").display().to_string())];
        env.extend(o.env.iter().map(|(k, v)| (*k, v.to_string())));
        support::link_speaker_helper(&helper, &env);
    }
    std::fs::create_dir_all(dir.join("audio")).unwrap();
    std::fs::write(dir.join("audio").join("a.wav"), wav(4.0)).unwrap();
    let mut cfg = Config::default();
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.jobs.path_roots = vec![dir.join("audio").display().to_string()];
    cfg.models.dir = models.display().to_string();
    cfg.models.extra_dirs = Vec::new();
    cfg.engine.default_model = "base".into();
    cfg.diarization.enabled = o.enabled;
    cfg.diarization.helper = helper.display().to_string();
    cfg.diarization.device = "cpu".into();
    cfg
}

fn scratch(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "hark-diar-jobs-{}-{tag}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    ))
}

/// Opens a manager on `dir` with the shared diarizer attached when `attach` is set.
fn open_manager(
    cfg: &Arc<Config>,
    registry: &Arc<Registry>,
    engine: &Arc<Eng>,
    attach: bool,
    run: bool,
) -> Arc<JobManager> {
    // A child forked by another test can hold the lock of a stopped manager for a moment.
    let end = Instant::now() + Duration::from_secs(20);
    let jobs = loop {
        match JobManager::open(cfg.clone(), registry.clone(), engine.clone()) {
            Ok(m) => break m,
            Err(e) => {
                assert_eq!(e.kind(), std::io::ErrorKind::WouldBlock, "{e}");
                assert!(Instant::now() < end, "the jobs directory stayed locked");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    };
    if attach {
        let d = Arc::new(Diarizer::new(cfg.clone(), registry.clone()));
        jobs.set_diarizer(d, tokio::runtime::Handle::current());
    }
    if run {
        jobs.start();
    }
    jobs
}

fn rig(tag: &str, o: Opts) -> Rig {
    let dir = scratch(tag);
    let cfg = Arc::new(config(&dir, &o));
    let registry = Arc::new(Registry::from_config(&cfg));
    let engine = Arc::new(Eng::new(o.hold));
    let jobs = open_manager(&cfg, &registry, &engine, o.attach, o.run);
    let state = AppState::new(
        cfg.clone(),
        registry.clone(),
        engine.clone(),
        Arc::new(VocabularyStore::new(&cfg.vocabulary)),
        jobs.clone(),
    );
    Rig {
        app: router(state.clone()),
        state,
        jobs,
        engine,
        dir,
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

fn upload(fields: &[(&str, &str)]) -> Request<Body> {
    let b = "jobs-boundary";
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!("--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
    );
    body.extend_from_slice(&wav(4.0));
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    Request::post("/hark/v1/jobs")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap()
}

fn json_post(r: &Rig, body: Value) -> Request<Body> {
    let mut body = body;
    body["path"] = json!(r.dir.join("audio").join("a.wav").display().to_string());
    Request::post("/hark/v1/jobs")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn raw(app: &Router, req: Request<Body>) -> (StatusCode, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn call(app: &Router, req: Request<Body>) -> (StatusCode, Value) {
    let (s, b) = raw(app, req).await;
    (s, serde_json::from_str(&b).unwrap_or(Value::Null))
}

fn get(uri: &str) -> Request<Body> {
    Request::get(uri).body(Body::empty()).unwrap()
}

const M: (&str, &str) = ("model", "whisper-1");

async fn submit(r: &Rig, fields: &[(&str, &str)]) -> (StatusCode, Value) {
    call(&r.app, upload(fields)).await
}

async fn submit_ok(r: &Rig, fields: &[(&str, &str)]) -> String {
    let (s, v) = submit(r, fields).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    v["id"].as_str().unwrap().to_string()
}

async fn wait_job(r: &Rig, id: &str, want: &str) -> Value {
    for _ in 0..1500 {
        let (_, v) = call(&r.app, get(&format!("/hark/v1/jobs/{id}"))).await;
        if v["status"] == want {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("job {id} never reached {want}");
}

async fn result(r: &Rig, id: &str, query: &str) -> (StatusCode, String) {
    raw(&r.app, get(&format!("/hark/v1/jobs/{id}/result{query}"))).await
}

fn assert_400(r: &(StatusCode, Value), param: &str, code: &str) {
    assert_eq!(r.0, StatusCode::BAD_REQUEST, "{}", r.1);
    assert_eq!(r.1["error"]["param"], param, "{}", r.1);
    assert_eq!(r.1["error"]["code"], code, "{}", r.1);
    assert_eq!(r.1["error"]["type"], "invalid_request_error", "{}", r.1);
}

fn as_400(r: (StatusCode, String)) -> (StatusCode, Value) {
    (r.0, serde_json::from_str(&r.1).unwrap_or(Value::Null))
}

fn nothing_stored(r: &Rig) {
    let dirs: Vec<_> = std::fs::read_dir(r.dir.join("jobs"))
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("job_"))
        .collect();
    assert!(dirs.is_empty(), "a refused submit left {dirs:?}");
    assert!(r.jobs.list(None, 10).is_empty());
}

const DIARIZED_JSON: &str = concat!(
    r#"{"task":"transcribe","duration":4.0,"text":"Hello there friend. How are you.","segments":["#,
    r#"{"type":"transcript.text.segment","id":"seg_001","start":0.0,"end":1.0,"text":"Hello there","speaker":"A"},"#,
    r#"{"type":"transcript.text.segment","id":"seg_002","start":1.0,"end":1.5,"text":"friend.","speaker":"B"},"#,
    r#"{"type":"transcript.text.segment","id":"seg_003","start":2.0,"end":3.5,"text":"How are you.","speaker":"B"}],"#,
    r#""usage":{"type":"duration","seconds":4.0}}"#
);

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_multipart_job_with_x_diarize_gets_speakers_in_every_format() {
    let r = rig("formats", Opts::default());
    let (s, v) = submit(&r, &[M, ("x_diarize", "true")]).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    assert_eq!(v["diarization"], json!({"status": "pending"}), "{v}");
    let id = v["id"].as_str().unwrap().to_string();
    let done = wait_job(&r, &id, "succeeded").await;
    assert_eq!(
        done["diarization"],
        json!({"status": "succeeded", "speakers": 2}),
        "{done}"
    );
    assert_eq!(r.starts(), 1);

    let (st, body) = result(&r, &id, "?response_format=diarized_json").await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(body, DIARIZED_JSON);
    let (_, text) = result(&r, &id, "?response_format=text").await;
    assert_eq!(text, "A: Hello there\nB: friend. How are you.");
    let (_, v) = as_400(result(&r, &id, "").await);
    assert_eq!(v["text"], "A: Hello there\nB: friend. How are you.");
    assert_eq!(v["usage"]["seconds"], 4.0);
    let (_, srt) = result(&r, &id, "?response_format=srt").await;
    assert_eq!(
        srt,
        "1\n00:00:00,000 --> 00:00:01,000\nA: Hello there\n\n2\n00:00:01,000 --> 00:00:01,500\nB: friend.\n\n3\n00:00:02,000 --> 00:00:03,500\nB: How are you.\n\n"
    );
    let (_, vtt) = result(&r, &id, "?response_format=vtt&x_diarize=true").await;
    assert!(vtt.contains("<v A>Hello there"), "{vtt}");
    let (_, v) = as_400(
        result(
            &r,
            &id,
            "?response_format=verbose_json&timestamp_granularities[]=word",
        )
        .await,
    );
    let words: Vec<&str> = v["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w["speaker"].as_str().unwrap())
        .collect();
    assert_eq!(words, ["A", "A", "B", "B", "B", "B"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_stored_files_hold_turns_in_the_agreed_shape_and_nothing_leaks_into_the_view() {
    let r = rig("files", Opts::default());
    let id = submit_ok(&r, &[M, ("x_diarize", "true")]).await;
    let done = wait_job(&r, &id, "succeeded").await;
    let d: Value =
        serde_json::from_slice(&std::fs::read(r.job_dir(&id).join("diarization.json")).unwrap())
            .unwrap();
    assert_eq!(
        d,
        json!({"duration": 4.0, "turns": [
            {"slot": 1, "start_ms": 0, "end_ms": 1000},
            {"slot": 0, "start_ms": 1000, "end_ms": 4000}
        ]})
    );
    let keys: Vec<&str> = done["diarization"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, ["speakers", "status"]);
    let res: Value =
        serde_json::from_slice(&std::fs::read(r.job_dir(&id).join("result.json")).unwrap())
            .unwrap();
    let mut res_keys: Vec<&str> = res
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    res_keys.sort_unstable();
    assert_eq!(
        res_keys,
        [
            "duration",
            "language",
            "repetitions",
            "segments",
            "temperature"
        ]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn json_submit_accepts_x_diarize_and_diarized_json_implies_it() {
    let r = rig("json", Opts::default());
    let (s, v) = call(
        &r.app,
        json_post(&r, json!({"model": "whisper-1", "x_diarize": true})),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    let id = v["id"].as_str().unwrap().to_string();
    wait_job(&r, &id, "succeeded").await;
    let (_, body) = result(&r, &id, "?response_format=diarized_json").await;
    assert_eq!(body, DIARIZED_JSON);

    // diarized_json at submit stores the raw format, implies speakers and is the default render.
    let (s, v) = call(
        &r.app,
        json_post(
            &r,
            json!({"model": "whisper-1", "response_format": "diarized_json"}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    assert_eq!(v["diarization"]["status"], "pending");
    let id2 = v["id"].as_str().unwrap().to_string();
    wait_job(&r, &id2, "succeeded").await;
    let stored: Value =
        serde_json::from_slice(&std::fs::read(r.job_dir(&id2).join("job.json")).unwrap()).unwrap();
    assert_eq!(stored["options"]["response_format"], "diarized_json");
    assert_eq!(stored["options"]["diarize"], true);
    let (st, body) = result(&r, &id2, "").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body, DIARIZED_JSON);

    let (s, v) = submit(&r, &[M, ("response_format", "diarized_json")]).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    assert_eq!(v["diarization"]["status"], "pending");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn x_diarize_false_or_absent_keeps_the_job_json_and_never_starts_the_helper() {
    let r = rig("plain", Opts::default());
    for fields in [vec![M], vec![M, ("x_diarize", "false")]] {
        let (s, v) = submit(&r, &fields).await;
        assert_eq!(s, StatusCode::ACCEPTED, "{v}");
        assert!(v.get("diarization").is_none(), "{v}");
        let id = v["id"].as_str().unwrap().to_string();
        let done = wait_job(&r, &id, "succeeded").await;
        assert!(done.get("diarization").is_none(), "{done}");
        let stored: Value =
            serde_json::from_slice(&std::fs::read(r.job_dir(&id).join("job.json")).unwrap())
                .unwrap();
        assert!(stored.get("diarization").is_none(), "{stored}");
        assert!(stored["options"].get("diarize").is_none(), "{stored}");
        assert!(!r.job_dir(&id).join("diarization.json").exists());

        // Without speakers: plain results, byte for byte as before.
        let (st, text) = result(&r, &id, "?response_format=text").await;
        assert_eq!(
            (st, text.as_str()),
            (StatusCode::OK, "Hello there friend. How are you.")
        );
        let (st, text) = result(&r, &id, "?x_diarize=false").await;
        assert_eq!(st, StatusCode::OK, "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            v,
            json!({"text": "Hello there friend. How are you.", "usage": {"type": "duration", "seconds": 4.0}})
        );

        // Asking a speaker-less job for speakers is a 400 naming the asking param.
        assert_400(
            &as_400(result(&r, &id, "?response_format=diarized_json").await),
            "response_format",
            "diarization_not_requested",
        );
        assert_400(
            &as_400(result(&r, &id, "?x_diarize=true").await),
            "x_diarize",
            "diarization_not_requested",
        );
        assert_400(
            &as_400(result(&r, &id, "?response_format=text&x_diarize=true").await),
            "x_diarize",
            "diarization_not_requested",
        );
    }
    assert_eq!(r.starts(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn x_diarize_false_on_a_speaker_job_gives_the_plain_rendering_but_diarized_json_wins() {
    let r = rig("false-result", Opts::default());
    let id = submit_ok(&r, &[M, ("x_diarize", "true")]).await;
    wait_job(&r, &id, "succeeded").await;
    let (st, text) = result(&r, &id, "?response_format=text&x_diarize=false").await;
    assert_eq!(
        (st, text.as_str()),
        (StatusCode::OK, "Hello there friend. How are you.")
    );
    let (_, v) = as_400(result(&r, &id, "?x_diarize=false").await);
    assert_eq!(v["text"], "Hello there friend. How are you.");
    let (st, body) = result(&r, &id, "?response_format=diarized_json&x_diarize=false").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body, DIARIZED_JSON);
    assert_400(
        &as_400(result(&r, &id, "?x_diarize=maybe").await),
        "x_diarize",
        "invalid_value",
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_pass_keeps_the_transcript_and_speaker_renderings_answer_diarization_failed() {
    let r = rig(
        "failed-pass",
        Opts {
            env: vec![("FAKE_GARBAGE_CPU", "1")],
            ..Opts::default()
        },
    );
    let id = submit_ok(&r, &[M, ("x_diarize", "true")]).await;
    let done = wait_job(&r, &id, "succeeded").await;
    assert_eq!(
        done["diarization"],
        json!({"status": "failed", "error": "diarization_failed"}),
        "{done}"
    );
    assert!(done["error"].is_null());
    assert!(!r.job_dir(&id).join("diarization.json").exists());
    let bad = as_400(result(&r, &id, "?response_format=diarized_json").await);
    assert_400(&bad, "response_format", "diarization_failed");
    assert!(
        bad.1["error"]["message"]
            .as_str()
            .unwrap()
            .contains("diarization_failed"),
        "{}",
        bad.1
    );
    assert_400(
        &as_400(result(&r, &id, "?response_format=text").await),
        "x_diarize",
        "diarization_failed",
    );
    let (st, text) = result(&r, &id, "?response_format=text&x_diarize=false").await;
    assert_eq!(
        (st, text.as_str()),
        (StatusCode::OK, "Hello there friend. How are you.")
    );
    let (st, body) = result(&r, &id, "?response_format=verbose_json&x_diarize=false").await;
    assert_eq!(st, StatusCode::OK, "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_helper_that_refuses_the_model_records_its_code_without_failing_the_job() {
    let r = rig(
        "refused",
        Opts {
            env: vec![("FAKE_EXIT_CPU", "4"), ("FAKE_ERR_CPU", "model_unusable")],
            ..Opts::default()
        },
    );
    let id = submit_ok(&r, &[M, ("x_diarize", "true")]).await;
    let done = wait_job(&r, &id, "succeeded").await;
    assert_eq!(done["diarization"]["status"], "failed", "{done}");
    assert_eq!(
        done["diarization"]["error"], "diarizer_not_installed",
        "{done}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn speakers_are_refused_at_submit_when_off_or_not_installed_and_nothing_is_stored() {
    let off = rig(
        "off",
        Opts {
            enabled: false,
            ..Opts::default()
        },
    );
    assert_400(
        &submit(&off, &[M, ("x_diarize", "true")]).await,
        "x_diarize",
        "diarization_disabled",
    );
    assert_400(
        &submit(&off, &[M, ("response_format", "diarized_json")]).await,
        "response_format",
        "diarization_disabled",
    );
    assert_400(
        &submit(
            &off,
            &[
                M,
                ("response_format", "diarized_json"),
                ("x_diarize", "true"),
            ],
        )
        .await,
        "response_format",
        "diarization_disabled",
    );
    nothing_stored(&off);
    // Off is fine for jobs that do not ask for speakers.
    submit_ok(&off, &[M]).await;

    let no_helper = rig(
        "nohelper",
        Opts {
            helper: false,
            ..Opts::default()
        },
    );
    for (fields, param) in [
        (vec![M, ("x_diarize", "true")], "x_diarize"),
        (
            vec![M, ("response_format", "diarized_json")],
            "response_format",
        ),
    ] {
        assert_400(
            &submit(&no_helper, &fields).await,
            param,
            "diarizer_not_installed",
        );
    }
    nothing_stored(&no_helper);

    // The manager was never handed a diarizer.
    let bare = rig(
        "bare",
        Opts {
            attach: false,
            ..Opts::default()
        },
    );
    assert_400(
        &submit(&bare, &[M, ("x_diarize", "true")]).await,
        "x_diarize",
        "diarizer_not_installed",
    );
    assert_400(
        &call(
            &bare.app,
            json_post(&bare, json!({"model": "whisper-1", "x_diarize": true})),
        )
        .await,
        "x_diarize",
        "diarizer_not_installed",
    );
    nothing_stored(&bare);
    submit_ok(&bare, &[M]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn x_embeddings_is_refused_whatever_its_value_and_a_bad_x_diarize_is_invalid() {
    let r = rig("emb", Opts::default());
    let message = "voiceprints are not available on transcriptions or jobs; use POST /hark/v1/diarize or the session routes";
    for fields in [
        vec![M, ("x_embeddings", "true")],
        vec![M, ("x_embeddings", "false")],
        vec![M, ("x_embeddings", "")],
        vec![M, ("x_embeddings", "banana")],
        vec![M, ("x_embeddings", "true"), ("x_diarize", "true")],
    ] {
        let res = submit(&r, &fields).await;
        assert_400(&res, "x_embeddings", "invalid_value");
        assert_eq!(res.1["error"]["message"], message);
    }
    for v in [
        json!(true),
        json!(false),
        json!(null),
        json!("x"),
        json!({"a": 1}),
        json!(0),
    ] {
        let res = call(
            &r.app,
            json_post(&r, json!({"model": "whisper-1", "x_embeddings": v})),
        )
        .await;
        assert_400(&res, "x_embeddings", "invalid_value");
        assert_eq!(res.1["error"]["message"], message);
    }
    for fields in [vec![M, ("x_diarize", "yes")], vec![M, ("x_diarize", "1")]] {
        assert_400(&submit(&r, &fields).await, "x_diarize", "invalid_value");
    }
    assert_400(
        &call(
            &r.app,
            json_post(&r, json!({"model": "whisper-1", "x_diarize": "perhaps"})),
        )
        .await,
        "x_diarize",
        "invalid_value",
    );
    nothing_stored(&r);
    assert_eq!(r.starts(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_that_is_not_finished_answers_as_before_whatever_speakers_were_asked() {
    let r = rig(
        "unfinished",
        Opts {
            run: false,
            ..Opts::default()
        },
    );
    let id = submit_ok(&r, &[M, ("x_diarize", "true")]).await;
    for q in ["", "?response_format=diarized_json", "?x_diarize=true"] {
        let res = as_400(result(&r, &id, q).await);
        assert_eq!(res.0, StatusCode::CONFLICT, "{q}");
        assert_eq!(res.1["error"]["code"], "job_not_finished", "{q}");
    }
}

/// Chunks finish while the speaker pass is still running; the job then waits for the pass.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chunks_do_not_wait_for_the_pass_and_the_job_waits_for_it_at_the_end() {
    let r = rig(
        "overlap",
        Opts {
            env: vec![("FAKE_TURNS", TURNS), ("FAKE_HOLD", "1")],
            ..Opts::default()
        },
    );
    let id = submit_ok(&r, &[M, ("x_diarize", "true")]).await;
    // The pass is held: the chunks finish first, and the shared diarizer counts the job's pass.
    let end = Instant::now() + Duration::from_secs(30);
    loop {
        let (_, v) = call(&r.app, get(&format!("/hark/v1/jobs/{id}"))).await;
        let (_, s) = call(&r.app, get("/hark/v1/status")).await;
        if v["progress"] == 1.0
            && v["status"] == "running"
            && v["diarization"]["status"] == "running"
            && s["diarization"]["running"] == 1
        {
            break;
        }
        assert!(Instant::now() < end, "{v} {s}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // A job that does not wait for its pass would be over by now.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(r.jobs.get(&id).unwrap().status, Status::Running);
    r.release_pass();
    let v = wait_job(&r, &id, "succeeded").await;
    assert_eq!(v["diarization"]["status"], "succeeded", "{v}");
    assert_eq!(r.state.diarizer.status_json()["running"], 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_does_not_wait_for_the_pass_and_delete_removes_the_turns() {
    let r = rig(
        "cancel",
        Opts {
            hold: true,
            env: vec![("FAKE_TURNS", TURNS), ("FAKE_HOLD", "1")],
            ..Opts::default()
        },
    );
    let id = submit_ok(&r, &[M, ("x_diarize", "true")]).await;
    wait_job(&r, &id, "running").await;
    wait_for("the pass to start", || {
        r.state.diarizer.status_json()["running"] == 1
    })
    .await;
    let t = Instant::now();
    let (st, v) = call(
        &r.app,
        Request::delete(format!("/hark/v1/jobs/{id}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "cancelled");
    // A second job runs while the abandoned pass may still be going.
    r.engine.hold.store(false, Ordering::SeqCst);
    let id2 = submit_ok(&r, &[M]).await;
    wait_job(&r, &id2, "succeeded").await;
    // Waiting for the held pass would take its 60 s limit.
    assert!(t.elapsed() < Duration::from_secs(30), "{:?}", t.elapsed());
    assert_eq!(r.jobs.get(&id).unwrap().status, Status::Cancelled);
    r.release_pass();

    // A finished speaker job: delete takes diarization.json with the directory.
    let id3 = submit_ok(&r, &[M, ("x_diarize", "true")]).await;
    wait_job(&r, &id3, "succeeded").await;
    assert!(r.job_dir(&id3).join("diarization.json").exists());
    let (st, v) = call(
        &r.app,
        Request::delete(format!("/hark/v1/jobs/{id3}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["deleted"], true);
    assert!(!r.job_dir(&id3).exists());
}

fn speaker_options() -> JobOptions {
    JobOptions {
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
        diarize: true,
    }
}

async fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(20);
    while !ok() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A restart after `diarization.json` was written reuses it; the helper starts once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restart_after_the_pass_reuses_diarization_json_and_starts_the_helper_once() {
    let dir = scratch("d21");
    let o = Opts {
        hold: true,
        ..Opts::default()
    };
    let cfg = Arc::new(config(&dir, &o));
    let registry = Arc::new(Registry::from_config(&cfg));
    let engine = Arc::new(Eng {
        spans: 2,
        hold_from: 1,
        hold_early: AtomicBool::new(true),
        ..Eng::new(true)
    });
    let audio = dir.join("audio").join("a.wav").display().to_string();

    let first = open_manager(&cfg, &registry, &engine, true, true);
    let id = hark::jobs::new_job_id().unwrap();
    first
        .submit(id.clone(), speaker_options(), Source::Path { path: audio })
        .unwrap();
    let file = dir.join("jobs").join(&id).join("diarization.json");
    // The job stores the turns between two chunks, so chunk 0 is held until the pass task has ended.
    let tasks = tokio::runtime::Handle::current().metrics();
    wait_for("the speaker pass", || {
        helper_runs(&dir) == 1 && tasks.num_alive_tasks() == 0
    })
    .await;
    engine.hold_early.store(false, Ordering::SeqCst);
    // Chunk 1 is held, so the job stops there with the turns stored.
    wait_for("diarization.json", || {
        file.exists() && first.get(&id).unwrap().status == Status::Running
    })
    .await;
    let written = std::fs::read(&file).unwrap();
    first.stop();
    drop(first);
    assert_eq!(first_status(&dir, &id), "running");
    assert_eq!(helper_runs(&dir), 1);

    engine.hold.store(false, Ordering::SeqCst);
    let second = open_manager(&cfg, &registry, &engine, true, true);
    wait_for("the resumed job", || {
        second
            .get(&id)
            .is_some_and(|j| j.status == Status::Succeeded)
    })
    .await;
    let rec = second.get(&id).unwrap();
    let d = rec.diarization.unwrap();
    assert_eq!(d.speakers, Some(2));
    assert_eq!(
        helper_runs(&dir),
        1,
        "the helper ran again after the restart"
    );
    assert_eq!(std::fs::read(&file).unwrap(), written);
    let turns = second.diarization(&id).unwrap();
    assert_eq!(turns.turns.len(), 2);
    second.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Lines the fake helper appended under `dir`, one per offline start.
fn helper_runs(dir: &std::path::Path) -> usize {
    std::fs::read_to_string(dir.join("runs.txt"))
        .unwrap_or_default()
        .lines()
        .count()
}

fn first_status(dir: &std::path::Path, id: &str) -> String {
    let v: Value =
        serde_json::from_slice(&std::fs::read(dir.join("jobs").join(id).join("job.json")).unwrap())
            .unwrap();
    v["status"].as_str().unwrap().to_string()
}

/// Without `diarization.json` a resume runs the pass again over the whole audio.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restart_before_the_pass_wrote_its_turns_runs_it_again() {
    let dir = scratch("rerun");
    let o = Opts {
        env: vec![("FAKE_TURNS", TURNS), ("FAKE_SLEEP", "1.5")],
        ..Opts::default()
    };
    let cfg = Arc::new(config(&dir, &o));
    let registry = Arc::new(Registry::from_config(&cfg));
    let engine = Arc::new(Eng::new(true));
    let first = open_manager(&cfg, &registry, &engine, true, true);
    let id = hark::jobs::new_job_id().unwrap();
    let source = Source::Path {
        path: dir.join("audio").join("a.wav").display().to_string(),
    };
    first.submit(id.clone(), speaker_options(), source).unwrap();
    wait_for("the first helper start", || helper_runs(&dir) == 1).await;
    first.stop();
    drop(first);
    let file = dir.join("jobs").join(&id).join("diarization.json");
    assert!(!file.exists());

    engine.hold.store(false, Ordering::SeqCst);
    let second = open_manager(&cfg, &registry, &engine, true, true);
    wait_for("the resumed job", || {
        second
            .get(&id)
            .is_some_and(|j| j.status == Status::Succeeded)
    })
    .await;
    assert!(file.exists());
    assert_eq!(
        second.get(&id).unwrap().diarization.unwrap().speakers,
        Some(2)
    );
    assert_eq!(helper_runs(&dir), 2);
    second.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A recorded failure is not retried on resume.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recorded_failure_is_not_retried_on_resume() {
    let dir = scratch("noretry");
    let o = Opts {
        run: false,
        ..Opts::default()
    };
    let cfg = Arc::new(config(&dir, &o));
    let registry = Arc::new(Registry::from_config(&cfg));
    let engine = Arc::new(Eng::new(false));
    let first = open_manager(&cfg, &registry, &engine, true, false);
    let id = hark::jobs::new_job_id().unwrap();
    first
        .submit(
            id.clone(),
            speaker_options(),
            Source::Path {
                path: dir.join("audio").join("a.wav").display().to_string(),
            },
        )
        .unwrap();
    drop(first);
    let path = dir.join("jobs").join(&id).join("job.json");
    let mut rec: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    rec["diarization"] = json!({"status": "failed", "error": "diarization_failed"});
    std::fs::write(&path, serde_json::to_vec(&rec).unwrap()).unwrap();

    let second = open_manager(&cfg, &registry, &engine, true, true);
    wait_for("the job", || {
        second
            .get(&id)
            .is_some_and(|j| j.status == Status::Succeeded)
    })
    .await;
    let d = second.get(&id).unwrap().diarization.unwrap();
    assert_eq!(d.error.as_deref(), Some("diarization_failed"));
    assert!(!dir.join("runs.txt").exists(), "the helper was started");
    second.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_job_rendering_is_pinned_byte_for_byte_with_and_without_speakers() {
    let turns = [
        hark::speaker_join::Turn {
            slot: 1,
            start_ms: 0,
            end_ms: 1000,
        },
        hark::speaker_join::Turn {
            slot: 0,
            start_ms: 1000,
            end_ms: 4000,
        },
    ];
    let spoken = hark::format::attribute(&canned(), &turns);
    let both = ["word".to_string(), "segment".to_string()];
    let verbose = |x: Value| serde_json::to_string(&x).unwrap();
    let plain_json =
        r#"{"text":"Hello there friend. How are you.","usage":{"seconds":4.0,"type":"duration"}}"#;
    let plain_text = "Hello there friend. How are you.";
    let plain_srt = "1\n00:00:00,000 --> 00:00:01,500\nHello there friend.\n\n2\n00:00:02,000 --> 00:00:03,500\nHow are you.\n\n";
    let plain_vtt = "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello there friend.\n\n00:00:02.000 --> 00:00:03.500\nHow are you.\n\n";
    let plain_verbose = verbose(hark::format::verbose_json(&canned(), 4.0, 0.0, &both));

    let speech = rig("pin", Opts::default());
    let none = rig(
        "pin-none",
        Opts {
            env: vec![("FAKE_NO_SPEECH", "1")],
            ..Opts::default()
        },
    );
    let mut ids = Vec::new();
    for (r, fields) in [
        (&speech, vec![M, ("x_diarize", "true")]),
        (&speech, vec![M]),
        (&none, vec![M, ("x_diarize", "true")]),
    ] {
        let id = submit_ok(r, &fields).await;
        wait_job(r, &id, "succeeded").await;
        ids.push(id);
    }
    let (with, without, silent) = ((&speech, &ids[0]), (&speech, &ids[1]), (&none, &ids[2]));

    let mut cases: Vec<((&Rig, &String), &str, &str, String)> = Vec::new();
    for (job, x_diarize) in [(without, ""), (with, "&x_diarize=false"), (silent, "")] {
        cases.push((job, "json", x_diarize, plain_json.into()));
        cases.push((job, "text", x_diarize, plain_text.into()));
        cases.push((job, "srt", x_diarize, plain_srt.into()));
        cases.push((job, "vtt", x_diarize, plain_vtt.into()));
    }
    cases.push((without, "verbose_json", "", plain_verbose.clone()));
    cases.push((with, "verbose_json", "&x_diarize=false", plain_verbose));
    cases.push((
        with,
        "json",
        "",
        r#"{"text":"A: Hello there\nB: friend. How are you.","usage":{"seconds":4.0,"type":"duration"}}"#.into(),
    ));
    cases.push((
        with,
        "text",
        "",
        "A: Hello there\nB: friend. How are you.".into(),
    ));
    cases.push((
        with,
        "srt",
        "",
        "1\n00:00:00,000 --> 00:00:01,000\nA: Hello there\n\n2\n00:00:01,000 --> 00:00:01,500\nB: friend.\n\n3\n00:00:02,000 --> 00:00:03,500\nB: How are you.\n\n".into(),
    ));
    cases.push((
        with,
        "vtt",
        "",
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v A>Hello there\n\n00:00:01.000 --> 00:00:01.500\n<v B>friend.\n\n00:00:02.000 --> 00:00:03.500\n<v B>How are you.\n\n".into(),
    ));
    cases.push((
        with,
        "verbose_json",
        "",
        verbose(hark::format::verbose_json_speakers(
            &canned(),
            4.0,
            0.0,
            &both,
            spoken.as_ref(),
        )),
    ));
    cases.push((with, "diarized_json", "", DIARIZED_JSON.into()));
    cases.push((
        silent,
        "verbose_json",
        "",
        verbose(hark::format::verbose_json_speakers(
            &canned(),
            4.0,
            0.0,
            &both,
            None,
        )),
    ));
    cases.push((
        silent,
        "diarized_json",
        "",
        r#"{"task":"transcribe","duration":4.0,"text":"Hello there friend. How are you.","segments":[],"usage":{"type":"duration","seconds":4.0}}"#.into(),
    ));
    for ((r, id), format, extra, expected) in cases {
        let granularities = if format == "verbose_json" {
            "&timestamp_granularities[]=word&timestamp_granularities[]=segment"
        } else {
            ""
        };
        let query = format!("?response_format={format}{extra}{granularities}");
        let resp = r
            .app
            .clone()
            .oneshot(get(&format!("/hark/v1/jobs/{id}/result{query}")))
            .await
            .unwrap();
        let kind = if format.ends_with("json") {
            "application/json"
        } else {
            "text/plain; charset=utf-8"
        };
        assert_eq!(resp.status(), StatusCode::OK, "{query}");
        assert_eq!(resp.headers()["content-type"], kind, "{query}");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(std::str::from_utf8(&body).unwrap(), expected, "{query}");
    }
}
