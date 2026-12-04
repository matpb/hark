//! Model-backed: the real `speaker-helper` on a meeting recording. Runs only with `HARK_DIAR_TESTS=1`;
//! needs HARK_SPEAKER_HELPER, HARK_DIAR_MODEL, HARK_EMBED_MODEL and HARK_DIAR_WAV.

#![cfg(unix)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use hark::config::Config;
use hark::engine::WhisperEngine;
use hark::jobs::JobManager;
use hark::models::Registry;
use hark::server::{AppState, router};
use hark::vocabulary::VocabularyStore;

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

#[tokio::test(flavor = "multi_thread")]
async fn real_helper_finds_two_speakers_and_unit_vectors() {
    if !std::env::var("HARK_DIAR_TESTS").is_ok_and(|v| v == "1") {
        eprintln!("skipped: set HARK_DIAR_TESTS=1 to run the diarization model test");
        return;
    }
    let dir = std::env::temp_dir().join(format!("hark-diar-live-{}", std::process::id()));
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
