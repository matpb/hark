//! Model-backed: the real `speaker-helper` on a meeting recording. Runs only with `HARK_DIAR_TESTS=1`;
//! needs HARK_SPEAKER_HELPER, HARK_DIAR_MODEL, HARK_EMBED_MODEL and HARK_DIAR_WAV.

#![cfg(unix)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use hark::config::Config;
use hark::engine::{Transcriber, WhisperEngine};
use hark::jobs::JobManager;
use hark::models::Registry;
use hark::server::{AppState, router};
use hark::vocabulary::VocabularyStore;

/// One model-backed test at a time: whisper and the helper together would leave the direct helper run without VRAM.
static GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} must be set"))
}

async fn call(app: &axum::Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn build_app(tag: &str) -> (axum::Router, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("hark-diar-live-{}-{tag}", std::process::id()));
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    for (var, file) in [
        ("HARK_DIAR_MODEL", "Nemotron-3-Diarization.q8_0.gguf"),
        ("HARK_EMBED_MODEL", "nemo_en_titanet_large.onnx"),
    ] {
        std::os::unix::fs::symlink(env(var), models.join(file)).unwrap();
    }
    let mut cfg = Config::default();
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.diarization.enabled = true;
    cfg.diarization.helper = env("HARK_SPEAKER_HELPER");
    let registry = Arc::new(Registry::new(vec![models], BTreeMap::new()));
    let engine = Arc::new(WhisperEngine::from_config(&cfg, &registry));
    let cfg = Arc::new(cfg);
    let jobs = JobManager::open(cfg.clone(), registry.clone(), engine.clone()).unwrap();
    let app = router(AppState::new(
        cfg.clone(),
        registry,
        engine,
        Arc::new(VocabularyStore::new(&cfg.vocabulary)),
        jobs,
    ));
    (app, dir)
}

#[tokio::test(flavor = "multi_thread")]
async fn real_helper_finds_two_speakers_and_unit_vectors() {
    if !std::env::var("HARK_DIAR_TESTS").is_ok_and(|v| v == "1") {
        eprintln!("skipped: set HARK_DIAR_TESTS=1 to run the diarization model test");
        return;
    }
    let _gate = GATE.lock().await;
    let (app, dir) = build_app("sessions");

    let req = Request::post("/hark/v1/diarize/sessions")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"x_embeddings":true}"#))
        .unwrap();
    let (st, open) = call(&app, req).await;
    assert_eq!(st, StatusCode::OK, "{open}");
    let id = open["id"].as_str().unwrap().to_string();

    let samples = hark::audio::decode_wav(&std::fs::read(env("HARK_DIAR_WAV")).unwrap()).unwrap();
    let mut slots = BTreeSet::new();
    let mut vectors: Vec<Vec<f64>> = Vec::new();
    let mut take = |v: &Value| {
        for t in v["turns"].as_array().into_iter().flatten() {
            slots.insert(t["slot"].as_u64().unwrap());
        }
        for p in v["voiceprints"]
            .as_object()
            .into_iter()
            .flat_map(|m| m.values())
        {
            vectors.push(
                p["vector"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect(),
            );
        }
    };
    for chunk in samples.chunks(16_000).take(120) {
        let pcm: Vec<u8> = chunk
            .iter()
            .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
            .collect();
        let req = Request::post(format!("/hark/v1/diarize/sessions/{id}/audio"))
            .header("content-type", "application/octet-stream")
            .body(Body::from(pcm))
            .unwrap();
        let (st, step) = call(&app, req).await;
        assert_eq!(st, StatusCode::OK, "{step}");
        take(&step);
    }
    let req = Request::delete(format!("/hark/v1/diarize/sessions/{id}"))
        .body(Body::empty())
        .unwrap();
    let (st, fin) = call(&app, req).await;
    assert_eq!(st, StatusCode::OK, "{fin}");
    take(&fin);

    assert!(slots.len() >= 2, "slots with turns: {slots:?}");
    assert!(
        vectors.iter().any(|v| {
            v.len() == 192 && (v.iter().map(|x| x * x).sum::<f64>().sqrt() - 1.0).abs() < 1e-3
        }),
        "no unit 192-float vector among {} vectors",
        vectors.len()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn file_pass_equals_the_helper_run_directly() {
    if !std::env::var("HARK_DIAR_TESTS").is_ok_and(|v| v == "1") {
        eprintln!("skipped: set HARK_DIAR_TESTS=1 to run the diarization model test");
        return;
    }
    let _gate = GATE.lock().await;
    let (app, dir) = build_app("file");
    let all = hark::audio::decode_wav(&std::fs::read(env("HARK_DIAR_WAV")).unwrap()).unwrap();
    let samples = &all[..all.len().min(300 * 16_000)];
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut cur = std::io::Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
        for s in samples {
            w.write_sample(*s).unwrap();
        }
        w.finalize().unwrap();
    }
    let wav = cur.into_inner();
    let b = "live-file-boundary";
    let mut body = format!(
        "--{b}\r\nContent-Disposition: form-data; name=\"x_embeddings\"\r\n\r\ntrue\r\n--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(&wav);
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    let req = Request::post("/hark/v1/diarize")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap();
    let started = std::time::Instant::now();
    let (st, got) = call(&app, req).await;
    eprintln!(
        "POST /hark/v1/diarize on 300 s: {:.2} s wall",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(st, StatusCode::OK, "{got}");

    let mut child = Command::new(env("HARK_SPEAKER_HELPER"))
        .args(["--protocol", "1", "--preset", "offline", "--diar-model"])
        .arg(env("HARK_DIAR_MODEL"))
        .args(["--device", "auto", "--embeddings", "false"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let writer = std::thread::spawn(move || {
        for block in bytes.chunks(65_536) {
            if stdin.write_all(block).is_err() {
                break;
            }
        }
    });
    let mut result = Value::Null;
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let v: Value = serde_json::from_str(&line.unwrap()).unwrap();
        if v["type"] == "result" {
            result = v;
        }
    }
    writer.join().unwrap();
    assert!(child.wait().unwrap().success(), "helper run failed");

    let direct = result["turns"].as_array().expect("helper result turns");
    let turns = got["turns"].as_array().unwrap();
    assert_eq!(turns.len(), direct.len(), "turn count");
    assert!(!turns.is_empty(), "no turns on 300 s of a meeting");
    let mut letter_of = BTreeMap::new();
    let mut slot_of = BTreeMap::new();
    for (h, d) in turns.iter().zip(direct) {
        for k in ["start", "end"] {
            let diff = (h[k].as_f64().unwrap() - d[k].as_f64().unwrap()).abs();
            assert!(diff < 1e-6, "{k} differs by {diff}: {h} vs {d}");
        }
        let letter = h["speaker"].as_str().unwrap().to_string();
        let slot = d["slot"].as_u64().unwrap();
        assert_eq!(
            letter_of.entry(slot).or_insert(letter.clone()),
            &letter,
            "slot {slot}"
        );
        assert_eq!(
            slot_of.entry(letter).or_insert(slot),
            &slot,
            "letters map one to one"
        );
    }
    assert_eq!(got["speakers"].as_array().unwrap().len(), letter_of.len());
    let vectors = got["voiceprints"]["speakers"].as_object().unwrap();
    assert!(
        vectors.values().any(|p| {
            let v: Vec<f64> = p["vector"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            v.len() == 192 && (v.iter().map(|x| x * x).sum::<f64>().sqrt() - 1.0).abs() < 1e-3
        }),
        "no unit 192-float voiceprint among {} entries",
        vectors.len()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Like `build_app`, with whisper models found as in tests/model_backed.rs and the default model set to large-v3-turbo.
fn build_app_with_whisper(tag: &str) -> (axum::Router, std::path::PathBuf, Arc<WhisperEngine>) {
    let dir = std::env::temp_dir().join(format!("hark-diar-live-{}-{tag}", std::process::id()));
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    for (var, file) in [
        ("HARK_DIAR_MODEL", "Nemotron-3-Diarization.q8_0.gguf"),
        ("HARK_EMBED_MODEL", "nemo_en_titanet_large.onnx"),
    ] {
        std::os::unix::fs::symlink(env(var), models.join(file)).unwrap();
    }
    let mut cfg = Config::default();
    if let Ok(extra) = std::env::var("HARK_TEST_MODELS_DIR") {
        cfg.models.extra_dirs = vec![extra];
    }
    cfg.models.dir = models.display().to_string();
    cfg.engine.default_model = "large-v3-turbo".into();
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.diarization.enabled = true;
    cfg.diarization.helper = env("HARK_SPEAKER_HELPER");
    let registry = Arc::new(Registry::from_config(&cfg));
    registry
        .resolve_installed("large-v3-turbo")
        .expect("large-v3-turbo installed in HARK_TEST_MODELS_DIR (default ~/.config/Wspr/models)");
    let engine = Arc::new(WhisperEngine::from_config(&cfg, &registry));
    let cfg = Arc::new(cfg);
    let jobs = JobManager::open(cfg.clone(), registry.clone(), engine.clone()).unwrap();
    jobs.set_diarizer(
        Arc::new(hark::diarize::Diarizer::new(cfg.clone(), registry.clone())),
        tokio::runtime::Handle::current(),
    );
    jobs.start();
    let app = router(AppState::new(
        cfg.clone(),
        registry,
        engine.clone(),
        Arc::new(VocabularyStore::new(&cfg.vocabulary)),
        jobs,
    ));
    (app, dir, engine)
}

fn float_wav(samples: &[f32]) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut cur = std::io::Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
        for s in samples {
            w.write_sample(*s).unwrap();
        }
        w.finalize().unwrap();
    }
    cur.into_inner()
}

fn transcription_request(wav: &[u8], format: &str) -> Request<Body> {
    let b = "live-tx-boundary";
    let mut body = format!(
        "--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ngpt-4o-transcribe-diarize\r\n--{b}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{format}\r\n--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    Request::post("/v1/audio/transcriptions")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap()
}

/// The segment checks every diarized transcript must pass: shape, order, two speakers, text equal to the plain one.
fn check_diarized(got: &Value, plain: &Value) {
    let segments = got["segments"].as_array().expect("segments");
    assert!(!segments.is_empty(), "no segments");
    let mut speakers = BTreeSet::new();
    let mut last_start = f64::MIN;
    for s in segments {
        for key in ["type", "id", "start", "end", "text", "speaker"] {
            assert!(!s[key].is_null(), "segment without {key}: {s}");
        }
        speakers.insert(s["speaker"].as_str().unwrap().to_string());
        let start = s["start"].as_f64().unwrap();
        assert!(start >= last_start, "segments out of order at {s}");
        last_start = start;
    }
    eprintln!("speakers: {speakers:?}, {} segments", segments.len());
    assert!(speakers.len() >= 2, "speakers: {speakers:?}");
    assert_eq!(got["text"], plain["text"], "top-level text equals json's");
    let norm = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
    let joined = segments
        .iter()
        .map(|s| s["text"].as_str().unwrap())
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(norm(&joined), norm(got["text"].as_str().unwrap()));
    for s in segments {
        let mut run = 0;
        for c in s["text"].as_str().unwrap().chars() {
            run = if c.is_alphabetic() { run + 1 } else { 0 };
            assert!(run < 25, "words run together in {s}");
        }
    }
    for s in segments.iter().take(3) {
        eprintln!("segment: {s}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn transcriptions_diarized_json_has_speakers_on_a_real_meeting() {
    if !std::env::var("HARK_DIAR_TESTS").is_ok_and(|v| v == "1") {
        eprintln!("skipped: set HARK_DIAR_TESTS=1 to run the diarization model test");
        return;
    }
    let _gate = GATE.lock().await;
    let (app, dir, engine) = build_app_with_whisper("transcribe");
    let all = hark::audio::decode_wav(&std::fs::read(env("HARK_DIAR_WAV")).unwrap()).unwrap();
    let wav = float_wav(&all[..all.len().min(120 * 16_000)]);

    let started = std::time::Instant::now();
    let (st, got) = call(&app, transcription_request(&wav, "diarized_json")).await;
    eprintln!(
        "POST /v1/audio/transcriptions diarized_json on 120 s: {:.2} s wall",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(st, StatusCode::OK, "{got}");
    let (st, plain) = call(&app, transcription_request(&wav, "json")).await;
    assert_eq!(st, StatusCode::OK, "{plain}");

    check_diarized(&got, &plain);
    // Free the whisper context before the process exits; teardown at exit can crash.
    engine.unload_model("large-v3-turbo").unwrap();
    drop(app);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_job_with_x_diarize_comes_back_with_speakers_and_stores_its_turns() {
    if !std::env::var("HARK_DIAR_TESTS").is_ok_and(|v| v == "1") {
        eprintln!("skipped: set HARK_DIAR_TESTS=1 to run the diarization model test");
        return;
    }
    let _gate = GATE.lock().await;
    let (app, dir, engine) = build_app_with_whisper("job");
    let all = hark::audio::decode_wav(&std::fs::read(env("HARK_DIAR_WAV")).unwrap()).unwrap();
    let wav = float_wav(&all[..all.len().min(120 * 16_000)]);

    let b = "live-job-boundary";
    let mut body = format!(
        "--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ngpt-4o-transcribe-diarize\r\n--{b}\r\nContent-Disposition: form-data; name=\"x_diarize\"\r\n\r\ntrue\r\n--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(&wav);
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    let req = Request::post("/hark/v1/jobs")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap();
    let started = std::time::Instant::now();
    let (st, sub) = call(&app, req).await;
    assert_eq!(st, StatusCode::ACCEPTED, "{sub}");
    let id = sub["id"].as_str().unwrap().to_string();
    let get = |uri: String| Request::get(uri).body(Body::empty()).unwrap();
    let mut view = Value::Null;
    while started.elapsed() < std::time::Duration::from_secs(900) {
        let (_, v) = call(&app, get(format!("/hark/v1/jobs/{id}"))).await;
        assert_ne!(v["status"], "failed", "{v}");
        if v["status"] == "succeeded" {
            view = v;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
    eprintln!(
        "job with x_diarize on 120 s: {:.2} s wall, diarization {}",
        started.elapsed().as_secs_f64(),
        view["diarization"]
    );
    assert_eq!(view["status"], "succeeded", "{view}");
    assert_eq!(view["diarization"]["status"], "succeeded", "{view}");
    assert!(dir.join("jobs").join(&id).join("diarization.json").exists());

    let (st, got) = call(
        &app,
        get(format!(
            "/hark/v1/jobs/{id}/result?response_format=diarized_json"
        )),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{got}");
    let (st, plain) = call(
        &app,
        get(format!(
            "/hark/v1/jobs/{id}/result?response_format=json&x_diarize=false"
        )),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{plain}");
    check_diarized(&got, &plain);
    engine.unload_model("large-v3-turbo").unwrap();
    drop(app);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
