//! An upload that cannot be written into the jobs directory answers 500 `staging_failed`.

mod support;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use hark::config::Config;
use hark::engine::{DecodeOptions, EngineError, ModelRef, Transcriber};
use hark::jobs::JobManager;
use hark::models::Registry;
use hark::pipeline::Transcription;
use hark::server::{AppState, router};
use hark::vocabulary::VocabularyStore;

/// No request gets as far as the engine.
struct Unused;

impl Transcriber for Unused {
    fn transcribe(
        &self,
        _: &ModelRef,
        _: &[f32],
        _: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        panic!("the engine was asked")
    }
}

#[tokio::test]
async fn an_upload_that_cannot_be_staged_is_a_500_staging_failed() {
    let base = std::env::temp_dir().join(format!("hark-job-staging-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let models = base.join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("ggml-base.bin"), b"fake").unwrap();
    let mut cfg = Config::default();
    cfg.jobs.dir = base.join("jobs").display().to_string();
    let cfg = Arc::new(cfg);
    let registry = Arc::new(Registry::new(vec![models], Default::default()));
    let engine = Arc::new(Unused);
    let jobs = JobManager::open(cfg.clone(), registry.clone(), engine.clone()).unwrap();
    let vocabulary = Arc::new(VocabularyStore::new(&cfg.vocabulary));
    let app = router(AppState::new(
        cfg.clone(),
        registry,
        engine,
        vocabulary,
        jobs.clone(),
    ));
    // A file where the jobs directory was: nothing can be created under it, not even by root.
    std::fs::remove_dir_all(base.join("jobs")).unwrap();
    std::fs::write(base.join("jobs"), b"").unwrap();

    let (ctype, body) = support::multipart(&[("model", "base")], b"some audio");
    let request = Request::post("/hark/v1/jobs")
        .header("content-type", ctype)
        .body(Body::from(body))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let answer: Value = serde_json::from_slice(&bytes).unwrap();

    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{answer}");
    assert_eq!(
        answer["error"],
        json!({"message": "could not stage the upload", "type": "server_error",
            "param": null, "code": "staging_failed"})
    );
    assert!(jobs.list(None, 10).is_empty());
    let _ = std::fs::remove_dir_all(&base);
}
