//! Transcript text stays out of the logs unless `server.log_text` asks for it, and then appears at debug only.
//! One test only: it installs the process-wide log subscriber, so that every thread is captured.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use hark::config::Config;
use hark::engine::{DecodeOptions, EngineError, ModelRef, Transcriber};
use hark::jobs::JobManager;
use hark::models::Registry;
use hark::pipeline::{Segment, Transcription};
use hark::server::{AppState, router};
use hark::vocabulary::VocabularyStore;

const SPOKEN: &str = "zebra quixotic marmalade";

struct Eng;

impl Transcriber for Eng {
    fn transcribe(
        &self,
        _: &ModelRef,
        _: &[f32],
        _: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        Ok(Transcription {
            segments: vec![Segment {
                id: 0,
                seek_cs: 0,
                start: 0.0,
                end: 1.0,
                text: format!(" {SPOKEN}"),
                tokens: vec![1],
                avg_logprob: -0.1,
                no_speech_prob: 0.0,
                words: Vec::new(),
            }],
            ..Default::default()
        })
    }
}

static LOG: Mutex<Vec<u8>> = Mutex::new(Vec::new());

struct Sink;

impl std::io::Write for Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        LOG.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn upload(uri: &str) -> Request<Body> {
    let mut wav = std::io::Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::new(&mut wav, spec).unwrap();
    for _ in 0..16_000 {
        w.write_sample(0i16).unwrap();
    }
    w.finalize().unwrap();
    let mut body = b"--XB\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nbase\r\n\
        --XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n"
        .to_vec();
    body.extend_from_slice(&wav.into_inner());
    body.extend_from_slice(b"\r\n--XB--\r\n");
    Request::post(uri)
        .header("content-type", "multipart/form-data; boundary=XB")
        .body(Body::from(body))
        .unwrap()
}

async fn call(app: &Router, req: Request<Body>) -> (StatusCode, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

/// One sync request and one job on a fresh app, both answering with the spoken text.
async fn transcribe_both_ways(log_text: bool) {
    let dir = std::env::temp_dir().join(format!("hark-log-text-{}-{log_text}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("ggml-base.bin"), b"fake").unwrap();
    let mut cfg = Config::default();
    cfg.server.log_text = log_text;
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.jobs.min_free_mb = 0;
    let cfg = Arc::new(cfg);
    let registry = Arc::new(Registry::new(vec![models], Default::default()));
    let engine = Arc::new(Eng);
    let jobs = JobManager::open(cfg.clone(), registry.clone(), engine.clone()).unwrap();
    jobs.start();
    let app = router(AppState::new(
        cfg,
        registry,
        engine,
        Arc::new(VocabularyStore::new(&Default::default())),
        jobs.clone(),
    ));

    let (st, body) = call(&app, upload("/v1/audio/transcriptions")).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert!(body.contains(SPOKEN), "{body}");

    let (st, body) = call(&app, upload("/hark/v1/jobs")).await;
    assert_eq!(st, StatusCode::ACCEPTED, "{body}");
    let id = serde_json::from_str::<Value>(&body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let end = Instant::now() + Duration::from_secs(30);
    loop {
        let get = Request::get(format!("/hark/v1/jobs/{id}/result"))
            .body(Body::empty())
            .unwrap();
        let (st, body) = call(&app, get).await;
        if st == StatusCode::OK {
            assert!(body.contains(SPOKEN), "{body}");
            break;
        }
        assert!(Instant::now() < end, "the job never finished: {body}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    jobs.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn transcript_text_is_logged_only_at_debug_and_only_with_log_text() {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .without_time()
        .with_writer(|| Sink)
        .init();
    for (log_text, levels_with_text) in [(false, vec![]), (true, vec!["DEBUG"])] {
        transcribe_both_ways(log_text).await;
        let log = String::from_utf8(std::mem::take(&mut *LOG.lock().unwrap())).unwrap();
        assert!(log.contains("transcription request"), "nothing captured");
        let found: Vec<&str> = log
            .lines()
            .filter(|line| line.contains(SPOKEN))
            .filter_map(|line| line.split_whitespace().next())
            .collect();
        assert_eq!(found, levels_with_text, "log_text = {log_text}:\n{log}");
    }
}
