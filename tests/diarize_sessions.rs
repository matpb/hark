//! Live diarization sessions and voiceprints over HTTP, against a fake `speaker-helper` (no GPU).

#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use hark::config::Config;
use hark::engine::{DecodeOptions, EngineError, ModelRef, Transcriber};
use hark::jobs::JobManager;
use hark::models::Registry;
use hark::pipeline::Transcription;
use hark::scheduler::{DeviceStatus, ModelStatus, StatusReport};
use hark::server::{AppState, router};
use hark::vocabulary::VocabularyStore;

mod support;

const DIAR_FILE: &str = "Nemotron-3-Diarization.q8_0.gguf";
const EMBED_FILE: &str = "nemo_en_titanet_large.onnx";

/// The `--device` value for the fake engine's GPU; on macOS the helper picks the GPU itself.
const GPU_ARG: &str = if cfg!(target_os = "macos") {
    "auto"
} else {
    "Test GPU"
};

struct Eng {
    degraded: bool,
    vram: Option<u64>,
}

impl Transcriber for Eng {
    fn transcribe(
        &self,
        _: &ModelRef,
        _: &[f32],
        _: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        Ok(Transcription::default())
    }

    fn status(&self) -> StatusReport {
        StatusReport {
            device: DeviceStatus {
                name: "Test GPU".into(),
                index: Some(0),
                fell_back_from: None,
            },
            degraded: self.degraded,
            models: self
                .vram
                .map(|v| ModelStatus {
                    id: "base".into(),
                    load_ms: 1,
                    states: 2,
                    vram_per_state_mib: Some(v),
                    realtime_factor: None,
                    file_mib: None,
                    active: true,
                    last_load_reason: "preload",
                    chunks_since_recycle: None,
                    recycles: None,
                })
                .into_iter()
                .collect(),
            ..Default::default()
        }
    }
}

type Env = (&'static str, &'static str);

struct Opts {
    enabled: bool,
    helper: bool,
    diar: bool,
    embed: bool,
    degraded: bool,
    vram: Option<u64>,
    device: &'static str,
    env: Vec<(&'static str, &'static str)>,
    max_audio_secs: Option<u64>,
    max_concurrent: Option<usize>,
    max_upload_mb: Option<u64>,
    max_concurrent_uploads: Option<usize>,
    floor: Option<std::time::Duration>,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            enabled: true,
            helper: true,
            diar: true,
            embed: true,
            degraded: false,
            vram: Some(1234),
            device: "auto",
            env: Vec::new(),
            max_audio_secs: None,
            max_concurrent: None,
            max_upload_mb: None,
            max_concurrent_uploads: None,
            floor: None,
        }
    }
}

struct Rig {
    app: Router,
    dir: PathBuf,
}

impl Rig {
    fn argv(&self) -> Value {
        let text = std::fs::read_to_string(self.dir.join("argv.json")).expect("argv recorded");
        serde_json::from_str(&text).unwrap()
    }

    fn frames(&self) -> Vec<String> {
        std::fs::read_to_string(self.dir.join("frames.txt"))
            .unwrap_or_default()
            .lines()
            .map(String::from)
            .collect()
    }

    fn models(&self) -> String {
        self.dir.join("models").display().to_string()
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn rig(tag: &str, o: Opts) -> Rig {
    support::require_python3();
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "hark-diar-test-{}-{tag}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    if o.diar {
        std::fs::write(models.join(DIAR_FILE), b"x").unwrap();
    }
    if o.embed {
        std::fs::write(models.join(EMBED_FILE), b"x").unwrap();
    }
    let helper = dir.join("helper.sh");
    if o.helper {
        let mut env = vec![
            (
                "FAKE_ARGV_FILE",
                dir.join("argv.json").display().to_string(),
            ),
            (
                "FAKE_FRAMES_FILE",
                dir.join("frames.txt").display().to_string(),
            ),
            ("FAKE_RUNS_FILE", dir.join("runs.txt").display().to_string()),
        ];
        env.extend(o.env.iter().map(|(k, v)| (*k, v.to_string())));
        support::link_speaker_helper(&helper, &env);
    }
    let mut cfg = Config::default();
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.diarization.enabled = o.enabled;
    cfg.diarization.helper = helper.display().to_string();
    cfg.diarization.device = o.device.into();
    cfg.jobs.path_roots = vec![dir.join("audio").display().to_string()];
    std::fs::create_dir_all(dir.join("audio")).unwrap();
    if let Some(v) = o.max_audio_secs {
        cfg.diarization.max_audio_secs = v;
    }
    if let Some(v) = o.max_concurrent {
        cfg.diarization.max_concurrent = v;
    }
    if let Some(v) = o.max_upload_mb {
        cfg.server.max_upload_mb = v;
    }
    if let Some(v) = o.max_concurrent_uploads {
        cfg.server.max_concurrent_uploads = v;
    }
    let registry = Arc::new(Registry::new(vec![models], BTreeMap::new()));
    let engine = Arc::new(Eng {
        degraded: o.degraded,
        vram: o.vram,
    });
    let cfg = Arc::new(cfg);
    let jobs = JobManager::open(cfg.clone(), registry.clone(), engine.clone()).unwrap();
    let mut state = AppState::new(
        cfg.clone(),
        registry.clone(),
        engine,
        Arc::new(VocabularyStore::new(&cfg.vocabulary)),
        jobs,
    );
    if let Some(floor) = o.floor {
        state.diarizer =
            Arc::new(hark::diarize::Diarizer::new(cfg.clone(), registry).with_timeout_floor(floor));
    }
    Rig {
        app: router(state),
        dir,
    }
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn json_req(
    app: &Router,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (StatusCode, Value) {
    let mut b = Request::builder().method(method).uri(path);
    if body.is_some() {
        b = b.header("content-type", "application/json");
    }
    send(
        app,
        b.body(Body::from(body.unwrap_or("").to_string())).unwrap(),
    )
    .await
}

async fn audio(app: &Router, id: &str, bytes: Vec<u8>) -> (StatusCode, Value) {
    let req = Request::post(format!("/hark/v1/diarize/sessions/{id}/audio"))
        .header("content-type", "application/octet-stream")
        .body(Body::from(bytes))
        .unwrap();
    send(app, req).await
}

fn secs(n: usize) -> Vec<u8> {
    vec![0u8; n * 16_000 * 2]
}

async fn open(app: &Router, body: &str) -> (StatusCode, Value) {
    json_req(app, "POST", "/hark/v1/diarize/sessions", Some(body)).await
}

fn assert_400(r: &(StatusCode, Value), param: &str, code: &str) {
    assert_eq!(r.0, StatusCode::BAD_REQUEST, "{}", r.1);
    assert_eq!(r.1["error"]["param"], param, "{}", r.1);
    assert_eq!(r.1["error"]["code"], code, "{}", r.1);
    assert_eq!(r.1["error"]["type"], "invalid_request_error", "{}", r.1);
}

const S: &str = "x_diarize_session";
const E: &str = "x_embeddings";

fn embed_request(turns: &str, file: &[u8]) -> Request<Body> {
    let b = "diar-boundary";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!("--{b}\r\nContent-Disposition: form-data; name=\"turns\"\r\n\r\n{turns}\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(
        format!("--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
    );
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    Request::post("/hark/v1/embed")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap()
}

fn wav_16k(seconds: u32) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cur = std::io::Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
        for i in 0..16_000 * seconds {
            w.write_sample(((i % 100) as i16) * 10).unwrap();
        }
        w.finalize().unwrap();
    }
    cur.into_inner()
}

#[tokio::test]
async fn disabled_by_default_answers_diarization_disabled_on_all_five_routes() {
    let r = rig(
        "off",
        Opts {
            enabled: false,
            ..Opts::default()
        },
    );
    let results = [
        open(&r.app, "{}").await,
        audio(&r.app, "abc", secs(1)).await,
        json_req(&r.app, "PATCH", "/hark/v1/diarize/sessions/abc", Some("{}")).await,
        json_req(&r.app, "DELETE", "/hark/v1/diarize/sessions/abc", None).await,
        send(&r.app, embed_request("[]", b"x")).await,
    ];
    for res in &results {
        assert_400(res, S, "diarization_disabled");
        let msg = res.1["error"]["message"].as_str().unwrap();
        assert!(
            msg.contains("[diarization]") && msg.contains("--diarization"),
            "{msg}"
        );
    }
    assert!(!r.dir.join("argv.json").exists(), "helper never started");
    assert!(!Config::default().diarization.enabled);
}

#[tokio::test]
async fn missing_helper_or_model_is_diarizer_not_installed() {
    let r = rig(
        "nohelper",
        Opts {
            helper: false,
            ..Opts::default()
        },
    );
    assert_400(&open(&r.app, "{}").await, S, "diarizer_not_installed");
    let r = rig(
        "nomodel",
        Opts {
            diar: false,
            ..Opts::default()
        },
    );
    assert_400(&open(&r.app, "{}").await, S, "diarizer_not_installed");
}

#[tokio::test]
async fn embeddings_without_the_voiceprint_model_are_refused() {
    let r = rig(
        "notitanet",
        Opts {
            embed: false,
            ..Opts::default()
        },
    );
    assert_400(
        &open(&r.app, r#"{"x_embeddings":true}"#).await,
        S,
        "voiceprint_model_not_installed",
    );
    assert!(!r.dir.join("argv.json").exists());
    assert_400(
        &send(
            &r.app,
            embed_request(r#"[{"slot":0,"start":0,"end":1}]"#, &wav_16k(1)),
        )
        .await,
        E,
        "voiceprint_model_not_installed",
    );
    let (st, _) = open(&r.app, "{}").await;
    assert_eq!(
        st,
        StatusCode::OK,
        "no embeddings asked, so no titanet needed"
    );
    assert!(
        !r.argv()["argv"].to_string().contains("--embed-model"),
        "{}",
        r.argv()
    );
}

#[tokio::test]
async fn helper_exit_codes_map_to_contract_codes() {
    let cases: [(&str, &str, &str, &str); 4] = [
        ("3", "no_capacity", "no_capacity", "no_capacity"),
        (
            "4",
            "embed_model_unavailable",
            "voiceprint_model_unavailable",
            S,
        ),
        ("4", "model_unavailable", "diarizer_not_installed", S),
        ("2", "not_supported", "no_capacity", S),
    ];
    for (exit, err, code, _) in cases {
        let r = rig(
            "exit",
            Opts {
                env: vec![
                    ("FAKE_OPEN_EXIT", exit),
                    ("FAKE_ERR_CODE", err),
                    ("FAKE_ERR_MSG", "helper said so"),
                ],
                ..Opts::default()
            },
        );
        let res = open(&r.app, "{}").await;
        assert_400(&res, S, code);
        if exit == "2" || exit == "3" {
            assert!(
                res.1["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("helper said so"),
                "{}",
                res.1
            );
        }
        let again = open(&r.app, "{}").await;
        assert_eq!(
            again.1["error"]["code"], code,
            "a failed open frees the slot"
        );
    }
}

#[tokio::test]
async fn helper_messages_reach_the_client_without_paths() {
    const MSG: &str = "cannot load /srv/My Models/x.gguf: bad magic";
    const WANT: &str = "cannot load <path> bad magic";
    let failing = |env: Vec<(&'static str, &'static str)>| {
        let mut env = env;
        env.push(("FAKE_ERR_MSG", MSG));
        rig(
            "paths",
            Opts {
                env,
                device: "cpu",
                ..Opts::default()
            },
        )
    };
    for (exit, code) in [
        ("3", "no_capacity"),
        ("4", "embed_model_unavailable"),
        ("4", "model_unavailable"),
    ] {
        let env = vec![("FAKE_OPEN_EXIT", exit), ("FAKE_ERR_CODE", code)];
        let session = open(&failing(env.clone()).app, "{}").await;
        assert_eq!(session.1["error"]["message"], WANT, "{}", session.1);
        let request = embed_request(r#"[{"slot":0,"start":0.0,"end":1.0}]"#, &wav_16k(1));
        let embed = send(&failing(env).app, request).await;
        assert_eq!(embed.1["error"]["message"], WANT, "{}", embed.1);
    }
    let other = vec![("FAKE_OPEN_EXIT", "1"), ("FAKE_ERR_CODE", "boom")];
    let request = embed_request(r#"[{"slot":0,"start":0.0,"end":1.0}]"#, &wav_16k(1));
    let embed = send(&failing(other).app, request).await;
    assert_eq!(embed.1["error"]["message"], WANT, "{}", embed.1);
    for code in ["embed_model_unavailable", "model_unavailable"] {
        let env = vec![("FAKE_EXIT_CPU", "4"), ("FAKE_ERR_CPU", code)];
        let file = send(&failing(env).app, file_request(&wav_16k(1), Some("true"))).await;
        assert_eq!(file.1["error"]["message"], WANT, "{}", file.1);
    }
}

#[tokio::test]
async fn degraded_hark_refuses_without_starting_the_helper() {
    let r = rig(
        "degraded",
        Opts {
            degraded: true,
            ..Opts::default()
        },
    );
    assert_400(&open(&r.app, "{}").await, S, "no_capacity");
    assert!(!r.dir.join("argv.json").exists());
}

#[tokio::test]
async fn one_session_at_a_time_and_delete_frees_the_slot() {
    let r = rig("limit", Opts::default());
    let (st, v) = open(&r.app, r#"{"x_embeddings":true}"#).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("session did not open: {v}"))
        .to_string();
    assert_eq!(id.len(), 64);
    assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(v["device"], format!("gpu:{GPU_ARG}"));
    assert_eq!(v["slots_max"], 8);
    assert_eq!(v["voiceprint_model"], "titanet-large-192");
    assert_400(&open(&r.app, "{}").await, S, "session_limit");

    let (st, fin) = json_req(
        &r.app,
        "DELETE",
        &format!("/hark/v1/diarize/sessions/{id}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{fin}");
    assert!(fin.get("type").is_none());
    assert_eq!(fin["turns"].as_array().unwrap().len(), 1);
    assert_eq!(
        fin["voiceprints"]["1"]["vector"].as_array().unwrap().len(),
        192
    );

    let (st, v2) = open(&r.app, "{}").await;
    assert_eq!(st, StatusCode::OK, "{v2}");
    assert_ne!(v2["id"], json!(id));
    assert_eq!(v2["voiceprint_model"], Value::Null);
    assert_400(&audio(&r.app, &id, secs(1)).await, S, "session_expired");
}

#[tokio::test]
async fn unknown_session_is_session_expired_never_404() {
    let r = rig("unknown", Opts::default());
    assert_400(&audio(&r.app, "nope", secs(1)).await, S, "session_expired");
    assert_400(
        &json_req(
            &r.app,
            "PATCH",
            "/hark/v1/diarize/sessions/nope",
            Some("{}"),
        )
        .await,
        S,
        "session_expired",
    );
    assert_400(
        &json_req(&r.app, "DELETE", "/hark/v1/diarize/sessions/nope", None).await,
        S,
        "session_expired",
    );
}

#[tokio::test]
async fn bad_audio_never_reaches_the_helper() {
    let r = rig("bad", Opts::default());
    let (_, v) = open(&r.app, "{}").await;
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("session did not open: {v}"));
    assert_400(&audio(&r.app, id, Vec::new()).await, S, "bad_audio");
    assert_400(&audio(&r.app, id, vec![0u8; 3]).await, S, "bad_audio");
    assert!(r.frames().is_empty());
    let (st, _) = audio(&r.app, id, secs(1)).await;
    assert_eq!(st, StatusCode::OK, "the session survives bad bodies");
}

#[tokio::test]
async fn audio_returns_the_step_line_without_its_type() {
    let r = rig("audio", Opts::default());
    let (_, v) = open(&r.app, "{}").await;
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("session did not open: {v}"));
    let (st, step) = audio(&r.app, id, secs(1)).await;
    assert_eq!(st, StatusCode::OK, "{step}");
    assert!(step.get("type").is_none());
    assert_eq!(step["received_secs"], 1.0);
    assert_eq!(
        step["turns"],
        json!([{"slot": 0, "start": 0.0, "end": 1.0}])
    );
    assert!(step.get("voiceprints").is_none(), "{step}");
    assert_eq!(r.frames(), ["frame 16000"]);
}

#[tokio::test]
async fn embeddings_on_return_192_float_vectors() {
    let r = rig("vectors", Opts::default());
    let (_, v) = open(&r.app, r#"{"x_embeddings":true}"#).await;
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("session did not open: {v}"));
    let (_, step) = audio(&r.app, id, secs(1)).await;
    let vector = step["voiceprints"]["0"]["vector"].as_array().unwrap();
    assert_eq!(vector.len(), 192);
    assert_eq!(step["voiceprints"]["0"]["speech_secs"], 1.0);
}

#[tokio::test]
async fn a_25_second_body_is_three_frames_and_one_merged_answer() {
    let r = rig("merge", Opts::default());
    let (_, v) = open(&r.app, r#"{"x_embeddings":true}"#).await;
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("session did not open: {v}"));
    let (st, step) = audio(&r.app, id, secs(25)).await;
    assert_eq!(st, StatusCode::OK, "{step}");
    assert_eq!(r.frames(), ["frame 160000", "frame 160000", "frame 80000"]);
    let turns = step["turns"].as_array().unwrap();
    assert_eq!(turns.len(), 3);
    assert_eq!(turns[0]["slot"], 0);
    assert_eq!(turns[1]["slot"], 1);
    assert_eq!(turns[2]["end"], 25.0);
    assert_eq!(step["received_secs"], 25.0);
    assert_eq!(step["voiceprints"].as_object().unwrap().len(), 1);
}

#[tokio::test]
async fn patch_switches_voiceprints_on() {
    let r = rig("patch", Opts::default());
    let (_, v) = open(&r.app, "{}").await;
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("session did not open: {v}"));
    let (_, step) = audio(&r.app, id, secs(1)).await;
    assert!(step.get("voiceprints").is_none());
    let (st, ctl) = json_req(
        &r.app,
        "PATCH",
        &format!("/hark/v1/diarize/sessions/{id}"),
        Some(r#"{"x_embeddings":true}"#),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{ctl}");
    assert_eq!(ctl["embeddings"], true);
    assert!(ctl.get("type").is_none());
    let (_, step) = audio(&r.app, id, secs(1)).await;
    assert!(step["voiceprints"]["0"]["vector"].is_array());
    assert!(r.frames().contains(&"control".to_string()));
}

#[tokio::test]
async fn patch_warnings_are_400_and_the_session_keeps_running() {
    for warning in [
        "voiceprint_model_unavailable",
        "voiceprint_model_not_installed",
    ] {
        let r = rig(
            "warn",
            Opts {
                env: vec![("FAKE_CONTROL_WARNING", warning)],
                ..Opts::default()
            },
        );
        let (_, v) = open(&r.app, "{}").await;
        let id = v["id"]
            .as_str()
            .unwrap_or_else(|| panic!("session did not open: {v}"));
        let patch = json_req(
            &r.app,
            "PATCH",
            &format!("/hark/v1/diarize/sessions/{id}"),
            Some(r#"{"x_embeddings":true}"#),
        )
        .await;
        assert_400(&patch, E, warning);
        let (st, _) = audio(&r.app, id, secs(1)).await;
        assert_eq!(st, StatusCode::OK, "session keeps running after {warning}");
    }
}

#[tokio::test]
async fn a_crashed_helper_expires_the_session_and_frees_the_slot() {
    let r = rig(
        "crash",
        Opts {
            env: vec![("FAKE_CRASH_AFTER", "1")],
            ..Opts::default()
        },
    );
    let (_, v) = open(&r.app, "{}").await;
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("session did not open: {v}"));
    assert_eq!(audio(&r.app, id, secs(1)).await.0, StatusCode::OK);
    assert_400(&audio(&r.app, id, secs(1)).await, S, "session_expired");
    let (st, _) = open(&r.app, "{}").await;
    assert_eq!(st, StatusCode::OK, "a dead session is removed");
}

#[tokio::test]
async fn the_helper_gets_the_exact_argv() {
    let r = rig("argv", Opts::default());
    let (st, _) = open(&r.app, r#"{"x_embeddings":false}"#).await;
    assert_eq!(st, StatusCode::OK);
    let m = r.models();
    assert_eq!(
        r.argv()["argv"],
        json!([
            "--protocol",
            "1",
            "--preset",
            "streaming",
            "--diar-model",
            format!("{m}/{DIAR_FILE}"),
            "--device",
            GPU_ARG,
            "--reserve-mib",
            "1234",
            "--lease-secs",
            "30",
            "--embeddings",
            "false",
            "--embed-model",
            format!("{m}/{EMBED_FILE}"),
        ])
    );
}

#[tokio::test]
async fn device_and_reserve_follow_config_and_whisper() {
    let r = rig(
        "devcpu",
        Opts {
            device: "cpu",
            vram: None,
            ..Opts::default()
        },
    );
    open(&r.app, r#"{"x_embeddings":true}"#).await;
    let a = r.argv()["argv"].clone();
    assert!(a.to_string().contains(r#""--device","cpu""#), "{a}");
    assert!(a.to_string().contains(r#""--reserve-mib","0""#), "{a}");
    assert!(a.to_string().contains(r#""--embeddings","true""#), "{a}");
    let r = rig(
        "devname",
        Opts {
            device: "Exact Card Name",
            ..Opts::default()
        },
    );
    open(&r.app, "{}").await;
    assert!(
        r.argv()["argv"]
            .to_string()
            .contains(r#""--device","Exact Card Name""#)
    );
}

#[tokio::test]
async fn embed_returns_voiceprints_and_cleans_its_turns_file() {
    let r = rig("embed", Opts::default());
    let turns = r#"[{"slot":0,"start":0.5,"end":1.5},{"slot":3,"start":1.5,"end":2.0}]"#;
    let (st, v) = send(&r.app, embed_request(turns, &wav_16k(2))).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let prints = v["voiceprints"].as_object().unwrap();
    assert_eq!(prints.len(), 2);
    assert_eq!(prints["3"]["vector"].as_array().unwrap().len(), 192);
    assert_eq!(prints["0"]["speech_secs"], 1.0);
    let rec = r.argv();
    assert_eq!(rec["samples"], 32_000);
    assert_eq!(rec["turns"][1]["slot"], 3);
    let a = rec["argv"].as_array().unwrap();
    assert_eq!(a[0], "embed");
    assert!(a.iter().any(|x| x == "--embed-model"));
    let path = rec["turns_path"].as_str().unwrap();
    assert!(!std::path::Path::new(path).exists(), "turns file removed");
    assert!(
        !std::path::Path::new(path).parent().unwrap().exists(),
        "temp dir removed"
    );
    assert_400(
        &send(&r.app, embed_request("not json", &wav_16k(1))).await,
        "turns",
        "invalid_value",
    );
}

#[tokio::test]
async fn concurrent_embed_uploads_are_capped_with_429_and_retry_after() {
    let r = rig(
        "embedcap",
        Opts {
            max_concurrent_uploads: Some(1),
            ..Opts::default()
        },
    );
    let turns = r#"[{"slot":0,"start":0,"end":1}]"#;
    let w = wav_16k(1);
    let probe = || embed_request(turns, &w);
    let whole = probe().into_body().collect().await.unwrap().to_bytes();
    // Ends inside the file part, so the first request holds its permit until the rest arrives.
    let cut = whole.len() - w.len() / 2;
    let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(4);
    tx.send(whole.slice(..cut)).await.unwrap();
    let body = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|c| (Ok::<_, std::io::Error>(c), rx))
    });
    let mut slow = probe();
    *slow.body_mut() = Body::from_stream(body);
    let first = tokio::spawn(r.app.clone().oneshot(slow));
    let end = Instant::now() + Duration::from_secs(30);
    let refused = loop {
        let resp = r.app.clone().oneshot(probe()).await.unwrap();
        if resp.status() == StatusCode::TOO_MANY_REQUESTS {
            break resp;
        }
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(Instant::now() < end, "no upload was ever refused");
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(refused.headers()["retry-after"], "1");
    let answer = refused.into_body().collect().await.unwrap().to_bytes();
    let answer: Value = serde_json::from_slice(&answer).unwrap();
    assert_eq!(answer["error"]["code"], "too_many_uploads", "{answer}");
    tx.send(whole.slice(cut..)).await.unwrap();
    drop(tx);
    assert_eq!(first.await.unwrap().unwrap().status(), StatusCode::OK);
    let (s, v) = send(&r.app, probe()).await;
    assert_eq!(s, StatusCode::OK, "the permit is released: {v}");
}

#[tokio::test]
async fn status_shows_the_session_without_id_or_vectors() {
    let r = rig("status", Opts::default());
    let (_, s) = json_req(&r.app, "GET", "/hark/v1/status", None).await;
    assert_eq!(
        s["diarization"],
        json!({"enabled": true, "installed": true, "voiceprint_model_installed": true, "session": null,
            "model": "nemotron3-diar", "device": null, "device_reason": null, "running": 0, "queued": 0,
            "last_error": null, "load_secs": null, "realtime_factor": null})
    );
    let (_, v) = open(&r.app, r#"{"x_embeddings":true}"#).await;
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("session did not open: {v}"));
    audio(&r.app, id, secs(1)).await;
    audio(&r.app, id, secs(1)).await;
    let (_, s) = json_req(&r.app, "GET", "/hark/v1/status", None).await;
    let session = &s["diarization"]["session"];
    assert_eq!(session["device"], format!("gpu:{GPU_ARG}"));
    assert_eq!(session["slots"], 2);
    assert_eq!(session["vram_mib"], 959);
    assert!(session["age_secs"].is_u64());
    let text = s.to_string();
    assert!(!text.contains(id) && !text.contains("vector"), "{text}");
    let off = rig(
        "statusoff",
        Opts {
            enabled: false,
            helper: false,
            diar: false,
            embed: false,
            ..Opts::default()
        },
    );
    let (_, s) = json_req(&off.app, "GET", "/hark/v1/status", None).await;
    assert_eq!(
        s["diarization"],
        json!({"enabled": false, "installed": false, "voiceprint_model_installed": false, "session": null,
            "model": "nemotron3-diar", "device": null, "device_reason": null, "running": 0, "queued": 0,
            "last_error": null, "load_secs": null, "realtime_factor": null})
    );
}

const X: &str = "x_diarize";

fn file_request(wav: &[u8], embeddings: Option<&str>) -> Request<Body> {
    let b = "diar-file-boundary";
    let mut body = Vec::new();
    if let Some(e) = embeddings {
        body.extend_from_slice(
            format!(
                "--{b}\r\nContent-Disposition: form-data; name=\"x_embeddings\"\r\n\r\n{e}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!("--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    Request::post("/hark/v1/diarize")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap()
}

async fn diarize(r: &Rig, wav: &[u8], embeddings: Option<&str>) -> (StatusCode, Value) {
    send(&r.app, file_request(wav, embeddings)).await
}

async fn diarize_path(r: &Rig, body: &str) -> (StatusCode, Value) {
    json_req(&r.app, "POST", "/hark/v1/diarize", Some(body)).await
}

fn runs(r: &Rig) -> Vec<Value> {
    std::fs::read_to_string(r.dir.join("runs.txt"))
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn run_devices(r: &Rig) -> Vec<String> {
    runs(r)
        .iter()
        .map(|v| v["device"].as_str().unwrap().to_string())
        .collect()
}

async fn diar_status(r: &Rig) -> Value {
    json_req(&r.app, "GET", "/hark/v1/status", None).await.1["diarization"].clone()
}

#[tokio::test]
async fn file_route_is_off_while_diarization_is_disabled() {
    let r = rig(
        "fileoff",
        Opts {
            enabled: false,
            ..Opts::default()
        },
    );
    let res = diarize(&r, &wav_16k(1), None).await;
    assert_400(&res, X, "diarization_disabled");
    assert!(
        res.1["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--diarization"),
        "{}",
        res.1
    );
    assert_400(
        &diarize_path(&r, r#"{"path":"/x.wav"}"#).await,
        X,
        "diarization_disabled",
    );
    assert!(!r.dir.join("argv.json").exists());
}

#[tokio::test]
async fn file_route_missing_helper_or_models_are_named_errors() {
    for (tag, o) in [
        (
            "fnohelper",
            Opts {
                helper: false,
                ..Opts::default()
            },
        ),
        (
            "fnomodel",
            Opts {
                diar: false,
                ..Opts::default()
            },
        ),
    ] {
        let r = rig(tag, o);
        let res = diarize(&r, &wav_16k(1), None).await;
        assert_400(&res, X, "diarizer_not_installed");
        assert!(
            res.1["error"]["message"]
                .as_str()
                .unwrap()
                .contains("hark models pull nemotron3-diar"),
            "{}",
            res.1
        );
    }
    let r = rig(
        "fnotitanet",
        Opts {
            embed: false,
            ..Opts::default()
        },
    );
    assert_400(
        &diarize(&r, &wav_16k(1), Some("true")).await,
        E,
        "voiceprint_model_not_installed",
    );
    assert!(!r.dir.join("argv.json").exists());
    let (st, _) = diarize(&r, &wav_16k(1), Some("false")).await;
    assert_eq!(
        st,
        StatusCode::OK,
        "no embeddings asked, so no titanet needed"
    );
}

#[tokio::test]
async fn an_upload_returns_lettered_turns_and_the_exact_offline_argv() {
    let r = rig("fup", Opts::default());
    let (st, v) = diarize(&r, &wav_16k(4), None).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(
        v,
        json!({"duration": 4.0, "speakers": ["A", "B"], "turns": [
            {"speaker": "A", "start": 0.0, "end": 2.0},
            {"speaker": "B", "start": 2.0, "end": 4.0}]})
    );
    let m = r.models();
    assert_eq!(
        r.argv()["argv"],
        json!([
            "--protocol",
            "1",
            "--preset",
            "offline",
            "--diar-model",
            format!("{m}/{DIAR_FILE}"),
            "--device",
            GPU_ARG,
            "--reserve-mib",
            "1234",
            "--embeddings",
            "false",
        ])
    );
    let runs = runs(&r);
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0]["samples"], 64_000);
    let s = diar_status(&r).await;
    assert_eq!(s["device"], format!("gpu:{GPU_ARG}"));
    assert!(s["device_reason"].is_null(), "{s}");
    assert!(s["last_error"].is_null(), "{s}");
}

#[tokio::test]
async fn embeddings_are_keyed_by_letter_and_small_prints_drop() {
    let r = rig("femb", Opts::default());
    let (st, v) = diarize(&r, &wav_16k(2), Some("true")).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["speakers"], json!(["A", "B"]));
    let p = &v["voiceprints"];
    assert_eq!(p["model"], "titanet-large-192");
    assert_eq!(p["dims"], 192);
    let sp = p["speakers"].as_object().unwrap();
    assert_eq!(
        sp.keys().collect::<Vec<_>>(),
        ["B"],
        "A (slot 1) has 4 s, slot 5 has no turn"
    );
    assert_eq!(sp["B"]["speech_secs"], 60.0);
    assert_eq!(sp["B"]["vector"].as_array().unwrap().len(), 192);
    let a = r.argv()["argv"].to_string();
    let m = r.models();
    assert!(a.contains(r#""--embeddings","true""#), "{a}");
    assert!(
        a.contains(&format!(r#""--embed-model","{m}/{EMBED_FILE}""#)),
        "{a}"
    );
    let (_, plain) = diarize(&r, &wav_16k(2), Some("false")).await;
    assert!(plain.get("voiceprints").is_none(), "{plain}");
}

#[tokio::test]
async fn a_json_path_under_the_roots_works_and_others_are_403() {
    let r = rig("fpath", Opts::default());
    let inside = r.dir.join("audio/a.wav");
    std::fs::write(&inside, wav_16k(3)).unwrap();
    let body = json!({"path": inside.display().to_string(), "x_embeddings": true}).to_string();
    let (st, v) = diarize_path(&r, &body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["duration"], 3.0);
    assert!(v["voiceprints"]["speakers"].is_object(), "{v}");
    let outside = r.dir.join("outside.wav");
    std::fs::write(&outside, wav_16k(1)).unwrap();
    for bad in [
        outside.display().to_string(),
        "relative.wav".into(),
        r.dir.join("audio/missing.wav").display().to_string(),
        r.dir.join("audio").display().to_string(),
    ] {
        let (st, v) = diarize_path(&r, &json!({"path": bad}).to_string()).await;
        assert_eq!(st, StatusCode::FORBIDDEN, "{v}");
        assert_eq!(v["error"]["code"], "path_not_allowed", "{v}");
    }
    assert_eq!(runs(&r).len(), 1, "refused paths never reach the helper");
}

#[tokio::test]
async fn requests_without_usable_input_are_400_on_file() {
    let r = rig("fnoinput", Opts::default());
    assert_400(&diarize_path(&r, "{}").await, "file", "invalid_request");
    assert_400(
        &diarize_path(&r, r#"{"path":"/x.wav","x_embeddings":"yes"}"#).await,
        E,
        "invalid_value",
    );
    let empty_form = Request::post("/hark/v1/diarize")
        .header("content-type", "multipart/form-data; boundary=zz")
        .body(Body::from("--zz--\r\n"))
        .unwrap();
    assert_400(&send(&r.app, empty_form).await, "file", "invalid_request");
    let plain = Request::post("/hark/v1/diarize")
        .header("content-type", "text/plain")
        .body(Body::from("hello"))
        .unwrap();
    assert_400(&send(&r.app, plain).await, "file", "invalid_request");
    assert_400(
        &diarize(&r, &wav_16k(1), Some("maybe")).await,
        E,
        "invalid_value",
    );
    assert!(runs(&r).is_empty());
}

#[tokio::test]
async fn no_speech_is_empty_lists() {
    let r = rig(
        "fnospeech",
        Opts {
            env: vec![("FAKE_NO_SPEECH", "1")],
            ..Opts::default()
        },
    );
    let (st, v) = diarize(&r, &wav_16k(2), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(v, json!({"duration": 2.0, "speakers": [], "turns": []}));
    let (_, v) = diarize(&r, &wav_16k(2), Some("true")).await;
    assert_eq!(v["turns"], json!([]));
    assert_eq!(v["voiceprints"]["speakers"], json!({}));
}

#[tokio::test]
async fn cpu_is_chosen_when_configured_or_when_hark_is_degraded() {
    let r = rig(
        "fcfg",
        Opts {
            device: "cpu",
            ..Opts::default()
        },
    );
    assert_eq!(diarize(&r, &wav_16k(1), None).await.0, StatusCode::OK);
    assert_eq!(run_devices(&r), ["cpu"]);
    let s = diar_status(&r).await;
    assert_eq!(
        (s["device"].as_str(), s["device_reason"].as_str()),
        (Some("cpu"), Some("configured"))
    );
    let r = rig(
        "fdeg",
        Opts {
            degraded: true,
            ..Opts::default()
        },
    );
    assert_eq!(diarize(&r, &wav_16k(1), None).await.0, StatusCode::OK);
    assert_eq!(run_devices(&r), ["cpu"]);
    assert_eq!(diar_status(&r).await["device_reason"], "hark_degraded");
}

/// Only a hanging helper is meant to hit the time floor. 20 s leaves a busy machine time to start python;
/// every other case keeps the 60 s default.
fn hang_floor(tag: &str) -> Option<std::time::Duration> {
    tag.ends_with("hang")
        .then_some(std::time::Duration::from_secs(20))
}

#[tokio::test]
async fn a_failed_gpu_pass_reruns_once_on_cpu_with_its_reason() {
    let cases: [(&str, Vec<Env>, &str); 5] = [
        (
            "exit3",
            vec![("FAKE_EXIT_GPU", "3"), ("FAKE_ERR_GPU", "no_capacity")],
            "low_vram",
        ),
        (
            "nodev",
            vec![("FAKE_EXIT_GPU", "2"), ("FAKE_ERR_GPU", "device_not_found")],
            "device_not_found",
        ),
        (
            "crash",
            vec![("FAKE_EXIT_GPU", "1"), ("FAKE_ERR_GPU", "boom")],
            "vulkan_failed",
        ),
        ("garbage", vec![("FAKE_GARBAGE_GPU", "1")], "vulkan_failed"),
        ("hang", vec![("FAKE_HANG_GPU", "1")], "vulkan_failed"),
    ];
    for (tag, env, reason) in cases {
        let r = rig(
            tag,
            Opts {
                env,
                floor: hang_floor(tag),
                ..Opts::default()
            },
        );
        let (st, v) = diarize(&r, &wav_16k(2), None).await;
        assert_eq!(st, StatusCode::OK, "{tag}: {v}");
        assert_eq!(v["speakers"], json!(["A", "B"]), "{tag}");
        assert_eq!(run_devices(&r), [GPU_ARG, "cpu"], "{tag}");
        let s = diar_status(&r).await;
        assert_eq!(s["device"], "cpu", "{tag}");
        assert_eq!(s["device_reason"], reason, "{tag}");
        assert!(s["last_error"].is_null(), "{tag}: {s}");
        let (st, _) = json_req(&r.app, "GET", "/health", None).await;
        assert_eq!(st, StatusCode::OK, "{tag}: health stays ok");
    }
}

#[tokio::test]
async fn model_problems_are_not_retried_on_cpu() {
    let r = rig(
        "fexit4a",
        Opts {
            env: vec![
                ("FAKE_EXIT_GPU", "4"),
                ("FAKE_ERR_GPU", "embed_model_unavailable"),
            ],
            ..Opts::default()
        },
    );
    assert_400(
        &diarize(&r, &wav_16k(1), Some("true")).await,
        E,
        "voiceprint_model_unavailable",
    );
    assert_eq!(run_devices(&r), [GPU_ARG]);
    let r = rig(
        "fexit4b",
        Opts {
            env: vec![
                ("FAKE_EXIT_GPU", "4"),
                ("FAKE_ERR_GPU", "model_unavailable"),
            ],
            ..Opts::default()
        },
    );
    assert_400(
        &diarize(&r, &wav_16k(1), None).await,
        X,
        "diarizer_not_installed",
    );
    assert_eq!(run_devices(&r), [GPU_ARG]);
}

#[tokio::test]
async fn a_failing_cpu_pass_is_diarization_failed_and_the_next_request_works() {
    let r = rig(
        "ffail",
        Opts {
            env: vec![("FAKE_FAIL_FIRST", "2")],
            ..Opts::default()
        },
    );
    let res = diarize(&r, &wav_16k(1), None).await;
    assert_400(&res, X, "diarization_failed");
    assert_eq!(run_devices(&r), [GPU_ARG, "cpu"]);
    assert_eq!(diar_status(&r).await["last_error"], "diarization_failed");
    let (st, _) = json_req(&r.app, "GET", "/health", None).await;
    assert_eq!(st, StatusCode::OK);
    let (st, v) = diarize(&r, &wav_16k(1), None).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert!(diar_status(&r).await["last_error"].is_null());
    for (tag, env) in [
        ("cpuexit3", vec![("FAKE_EXIT_CPU", "3")]),
        ("cpuexit2", vec![("FAKE_EXIT_CPU", "2")]),
        ("cpugarbage", vec![("FAKE_GARBAGE_CPU", "1")]),
        ("cpuhang", vec![("FAKE_HANG_CPU", "1")]),
    ] {
        let r = rig(
            tag,
            Opts {
                device: "cpu",
                env,
                floor: hang_floor(tag),
                ..Opts::default()
            },
        );
        assert_400(
            &diarize(&r, &wav_16k(1), None).await,
            X,
            "diarization_failed",
        );
        assert_eq!(run_devices(&r), ["cpu"], "{tag}: no second rerun");
    }
}

#[tokio::test]
async fn audio_over_the_limit_and_undecodable_audio_are_400_on_file() {
    let r = rig(
        "flong",
        Opts {
            max_audio_secs: Some(3),
            ..Opts::default()
        },
    );
    assert_400(
        &diarize(&r, &wav_16k(4), None).await,
        "file",
        "audio_too_long",
    );
    let inside = r.dir.join("audio/long.wav");
    std::fs::write(&inside, wav_16k(4)).unwrap();
    let body = json!({"path": inside.display().to_string()}).to_string();
    assert_400(&diarize_path(&r, &body).await, "file", "audio_too_long");
    assert_eq!(diarize(&r, &wav_16k(3), None).await.0, StatusCode::OK);
    let res = diarize(&r, b"this is not audio at all", None).await;
    assert_400(&res, "file", "invalid_audio");
    assert_eq!(runs(&r).len(), 1, "only the 3 s file reached the helper");
}

#[tokio::test]
async fn uploads_over_max_upload_mb_are_413() {
    let r = rig(
        "fbig",
        Opts {
            max_upload_mb: Some(1),
            ..Opts::default()
        },
    );
    let big = vec![0u8; 2 * 1024 * 1024];
    let (st, v) = diarize(&r, &big, None).await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
    assert_eq!(v["error"]["code"], "file_too_large");
}

#[tokio::test]
async fn passes_queue_in_a_fifo_and_status_counts_them() {
    for (max, want) in [(1usize, (1u64, 1u64)), (2, (2, 0))] {
        let r = rig(
            "fqueue",
            Opts {
                max_concurrent: Some(max),
                env: vec![("FAKE_SLEEP", "1.5")],
                ..Opts::default()
            },
        );
        let wav = wav_16k(1);
        let mut tasks = Vec::new();
        for _ in 0..2 {
            let app = r.app.clone();
            let req = file_request(&wav, None);
            tasks.push(tokio::spawn(async move { send(&app, req).await }));
        }
        let mut seen = false;
        for _ in 0..40 {
            let s = diar_status(&r).await;
            if (s["running"].as_u64(), s["queued"].as_u64()) == (Some(want.0), Some(want.1)) {
                seen = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        assert!(
            seen,
            "max_concurrent {max}: never saw running {} queued {}",
            want.0, want.1
        );
        for t in tasks {
            assert_eq!(t.await.unwrap().0, StatusCode::OK);
        }
        let s = diar_status(&r).await;
        assert_eq!(
            (s["running"].as_u64(), s["queued"].as_u64()),
            (Some(0), Some(0))
        );
    }
}

#[tokio::test]
async fn status_carries_numbers_and_codes_only() {
    let r = rig("fstatus", Opts::default());
    diarize(&r, &wav_16k(2), Some("true")).await;
    let s = diar_status(&r).await;
    assert_eq!(s["model"], "nemotron3-diar");
    assert_eq!(s["load_secs"], 0.25);
    assert!(s["realtime_factor"].as_f64().unwrap() > 0.0, "{s}");
    assert_eq!(
        (s["running"].as_u64(), s["queued"].as_u64()),
        (Some(0), Some(0))
    );
    let text = s.to_string();
    assert!(
        !text.contains("vector") && !text.contains("turns") && !text.contains(".wav"),
        "{text}"
    );
}
