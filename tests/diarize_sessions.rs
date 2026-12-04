//! Live diarization sessions and voiceprints over HTTP, against a fake `speaker-helper` (no GPU).

#![cfg(unix)]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Router;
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
use hark::scheduler::{DeviceStatus, ModelStatus, StatusReport};
use hark::server::{AppState, router};
use hark::vocabulary::VocabularyStore;

const FAKE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/fake-speaker-helper.py"
);
const DIAR_FILE: &str = "Nemotron-3-Diarization.q8_0.gguf";
const EMBED_FILE: &str = "nemo_en_titanet_large.onnx";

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

struct Opts {
    enabled: bool,
    helper: bool,
    diar: bool,
    embed: bool,
    degraded: bool,
    vram: Option<u64>,
    device: &'static str,
    env: Vec<(&'static str, &'static str)>,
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
        let mut script = String::from("#!/bin/sh\n");
        let mut env = vec![
            (
                "FAKE_ARGV_FILE",
                dir.join("argv.json").display().to_string(),
            ),
            (
                "FAKE_FRAMES_FILE",
                dir.join("frames.txt").display().to_string(),
            ),
        ];
        env.extend(o.env.iter().map(|(k, v)| (*k, v.to_string())));
        for (k, v) in env {
            script.push_str(&format!("export {k}='{v}'\n"));
        }
        script.push_str(&format!("exec python3 '{FAKE}' \"$@\"\n"));
        std::fs::write(&helper, script).unwrap();
        std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let mut cfg = Config::default();
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.diarization.enabled = o.enabled;
    cfg.diarization.helper = helper.display().to_string();
    cfg.diarization.device = o.device.into();
    let registry = Arc::new(Registry::new(vec![models], BTreeMap::new()));
    let engine = Arc::new(Eng {
        degraded: o.degraded,
        vram: o.vram,
    });
    let cfg = Arc::new(cfg);
    let jobs = JobManager::open(cfg.clone(), registry.clone(), engine.clone()).unwrap();
    let state = AppState::new(
        cfg.clone(),
        registry,
        engine,
        Arc::new(VocabularyStore::new(&cfg.vocabulary)),
        jobs,
    );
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
    let id = v["id"].as_str().unwrap().to_string();
    assert_eq!(id.len(), 64);
    assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(v["device"], "gpu:Test GPU");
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
    let id = v["id"].as_str().unwrap();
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
    let id = v["id"].as_str().unwrap();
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
    let id = v["id"].as_str().unwrap();
    let (_, step) = audio(&r.app, id, secs(1)).await;
    let vector = step["voiceprints"]["0"]["vector"].as_array().unwrap();
    assert_eq!(vector.len(), 192);
    assert_eq!(step["voiceprints"]["0"]["speech_secs"], 1.0);
}

#[tokio::test]
async fn a_25_second_body_is_three_frames_and_one_merged_answer() {
    let r = rig("merge", Opts::default());
    let (_, v) = open(&r.app, r#"{"x_embeddings":true}"#).await;
    let id = v["id"].as_str().unwrap();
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
    let id = v["id"].as_str().unwrap();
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
        let id = v["id"].as_str().unwrap();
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
    let id = v["id"].as_str().unwrap();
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
            "Test GPU",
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
async fn status_shows_the_session_without_id_or_vectors() {
    let r = rig("status", Opts::default());
    let (_, s) = json_req(&r.app, "GET", "/hark/v1/status", None).await;
    assert_eq!(
        s["diarization"],
        json!({"enabled": true, "installed": true, "voiceprint_model_installed": true, "session": null})
    );
    let (_, v) = open(&r.app, r#"{"x_embeddings":true}"#).await;
    let id = v["id"].as_str().unwrap();
    audio(&r.app, id, secs(1)).await;
    audio(&r.app, id, secs(1)).await;
    let (_, s) = json_req(&r.app, "GET", "/hark/v1/status", None).await;
    let session = &s["diarization"]["session"];
    assert_eq!(session["device"], "gpu:Test GPU");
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
        json!({"enabled": false, "installed": false, "voiceprint_model_installed": false, "session": null})
    );
}
