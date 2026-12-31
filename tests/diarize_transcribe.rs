//! Speakers on `POST /v1/audio/transcriptions` against a fake whisper engine and the fake `speaker-helper` (no GPU).

#![cfg(unix)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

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
use hark::pipeline::{Segment, Transcription, Word, correct_segments};
use hark::scheduler::{DeviceStatus, StatusReport};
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

/// Segment 0 holds "Hello there" (A) and "friend." (B); segment 1 is all B.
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

struct Eng {
    result: Result<Transcription, String>,
    samples: Arc<AtomicUsize>,
}

impl Transcriber for Eng {
    fn transcribe(
        &self,
        _: &ModelRef,
        audio: &[f32],
        opts: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        self.samples.store(audio.len(), Ordering::SeqCst);
        let mut out = self.result.clone().map_err(EngineError::Run)?;
        // What WhisperEngine::run does after finalizing.
        correct_segments(&mut out.segments, &opts.corrections);
        Ok(out)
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
    diar: bool,
    env: Vec<(&'static str, &'static str)>,
    engine: Result<Transcription, String>,
    aliases: Vec<(&'static str, &'static str)>,
    corrections: Vec<(&'static str, &'static str)>,
    device: &'static str,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            enabled: true,
            helper: true,
            diar: true,
            env: vec![("FAKE_TURNS", TURNS)],
            engine: Ok(canned()),
            aliases: Vec::new(),
            corrections: Vec::new(),
            device: "cpu",
        }
    }
}

struct Rig {
    app: Router,
    dir: PathBuf,
    engine_samples: Arc<AtomicUsize>,
}

impl Rig {
    fn runs(&self) -> Vec<Value> {
        std::fs::read_to_string(self.dir.join("runs.txt"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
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
        "hark-diar-tx-{}-{tag}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("ggml-base.bin"), b"x").unwrap();
    if o.diar {
        std::fs::write(models.join(DIAR_FILE), b"x").unwrap();
    }
    let helper = dir.join("helper.sh");
    if o.helper {
        let mut env = vec![("FAKE_RUNS_FILE", dir.join("runs.txt").display().to_string())];
        env.extend(o.env.iter().map(|(k, v)| (*k, v.to_string())));
        support::link_speaker_helper(&helper, &env);
    }
    let mut cfg = Config::default();
    cfg.jobs.dir = dir.join("jobs").display().to_string();
    cfg.models.dir = models.display().to_string();
    cfg.models.extra_dirs = Vec::new();
    cfg.engine.default_model = "base".into();
    cfg.diarization.enabled = o.enabled;
    cfg.diarization.helper = helper.display().to_string();
    cfg.diarization.device = o.device.into();
    for (k, v) in &o.aliases {
        cfg.aliases.insert(k.to_string(), v.to_string());
    }
    for (k, v) in &o.corrections {
        cfg.corrections.insert(k.to_string(), v.to_string());
    }
    let registry = Arc::new(Registry::from_config(&cfg));
    let engine_samples = Arc::new(AtomicUsize::new(0));
    let engine = Arc::new(Eng {
        result: o.engine,
        samples: engine_samples.clone(),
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
        engine_samples,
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

fn request(fields: &[(&str, &str)], audio: &[u8]) -> Request<Body> {
    let b = "tx-boundary";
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
    body.extend_from_slice(audio);
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    Request::post("/v1/audio/transcriptions")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap()
}

/// Status and raw body.
async fn raw(app: &Router, req: Request<Body>) -> (StatusCode, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post(r: &Rig, fields: &[(&str, &str)]) -> (StatusCode, String) {
    raw(&r.app, request(fields, &wav(4.0))).await
}

async fn post_json(r: &Rig, fields: &[(&str, &str)]) -> (StatusCode, Value) {
    let (s, b) = post(r, fields).await;
    (s, serde_json::from_str(&b).unwrap_or(Value::Null))
}

fn assert_400(r: &(StatusCode, Value), param: &str, code: &str) {
    assert_eq!(r.0, StatusCode::BAD_REQUEST, "{}", r.1);
    assert_eq!(r.1["error"]["param"], param, "{}", r.1);
    assert_eq!(r.1["error"]["code"], code, "{}", r.1);
    assert_eq!(r.1["error"]["type"], "invalid_request_error", "{}", r.1);
}

const M: (&str, &str) = ("model", "whisper-1");

#[tokio::test]
async fn diarized_json_has_openai_shape_in_key_order() {
    let r = rig("dj", Opts::default());
    let (st, body) = post(
        &r,
        &[
            ("model", "gpt-4o-transcribe-diarize"),
            ("response_format", "diarized_json"),
        ],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let expected = concat!(
        r#"{"task":"transcribe","duration":4.0,"text":"Hello there friend. How are you.","segments":["#,
        r#"{"type":"transcript.text.segment","id":"seg_001","start":0.0,"end":1.0,"text":"Hello there","speaker":"A"},"#,
        r#"{"type":"transcript.text.segment","id":"seg_002","start":1.0,"end":1.5,"text":"friend.","speaker":"B"},"#,
        r#"{"type":"transcript.text.segment","id":"seg_003","start":2.0,"end":3.5,"text":"How are you.","speaker":"B"}],"#,
        r#""usage":{"type":"duration","seconds":4.0}}"#
    );
    assert_eq!(body, expected);
    let v: Value = serde_json::from_str(&body).unwrap();
    let (_, plain) = post_json(&r, &[("model", "whisper-1"), ("response_format", "json")]).await;
    assert_eq!(v["text"], plain["text"]);
    // The helper and the engine saw the same decoded samples.
    let runs = r.runs();
    assert_eq!(runs.len(), 1, "{runs:?}");
    assert_eq!(runs[0]["samples"], 64_000);
    assert_eq!(r.engine_samples.load(Ordering::SeqCst), 64_000);
}

#[tokio::test]
async fn diarized_json_shows_the_corrected_word() {
    let r = rig(
        "fix",
        Opts {
            corrections: vec![("there", "OKAPI")],
            ..Opts::default()
        },
    );
    let (st, v) = post_json(
        &r,
        &[
            M,
            ("response_format", "diarized_json"),
            ("x_vocabulary", "none"),
        ],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["text"], "Hello OKAPI friend. How are you.");
    let said: Vec<(&str, &str)> = v["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| (s["speaker"].as_str().unwrap(), s["text"].as_str().unwrap()))
        .collect();
    assert_eq!(
        said,
        [
            ("A", "Hello OKAPI"),
            ("B", "friend."),
            ("B", "How are you.")
        ]
    );
}

#[tokio::test]
async fn diarized_json_works_with_x_diarize_false_and_with_true() {
    let r = rig("djx", Opts::default());
    for x in ["false", "true"] {
        let (st, v) = post_json(
            &r,
            &[M, ("response_format", "diarized_json"), ("x_diarize", x)],
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["segments"].as_array().unwrap().len(), 3, "{v}");
    }
}

#[tokio::test]
async fn verbose_json_with_x_diarize_adds_speaker_to_words_and_segments() {
    let r = rig("vj", Opts::default());
    let (st, v) = post_json(
        &r,
        &[
            M,
            ("response_format", "verbose_json"),
            ("x_diarize", "TRUE"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "segment"),
        ],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let words: Vec<&str> = v["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w["speaker"].as_str().unwrap())
        .collect();
    assert_eq!(words, ["A", "A", "B", "B", "B", "B"]);
    // Segment 0 holds two A words and one B word: A has the most.
    assert_eq!(v["segments"][0]["speaker"], "A");
    assert_eq!(v["segments"][1]["speaker"], "B");
    assert_eq!(v["text"], "Hello there friend. How are you.");
}

#[tokio::test]
async fn a_segment_tie_goes_to_the_letter_that_appears_first_in_it() {
    let mut t = canned();
    t.segments.truncate(1);
    t.segments[0].words.pop();
    t.segments[0].text = " Hello there".into();
    // Words 0.0-0.5 (A) and 0.5-1.0 -> make the second one B with a turn split at 0.5.
    let r = rig(
        "tie",
        Opts {
            engine: Ok(t),
            env: vec![(
                "FAKE_TURNS",
                r#"[{"slot":3,"start":0.0,"end":0.5},{"slot":2,"start":0.5,"end":4.0}]"#,
            )],
            ..Opts::default()
        },
    );
    let (_, v) = post_json(
        &r,
        &[
            M,
            ("response_format", "verbose_json"),
            ("x_diarize", "true"),
        ],
    )
    .await;
    assert_eq!(v["segments"][0]["speaker"], "A", "{v}");
    assert!(
        v.get("words").is_none(),
        "words only with the word granularity"
    );
}

#[tokio::test]
async fn srt_and_vtt_cut_cues_at_speaker_runs_inside_segments() {
    let r = rig("cues", Opts::default());
    let (st, srt) = post(&r, &[M, ("response_format", "srt"), ("x_diarize", "true")]).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        srt,
        "1\n00:00:00,000 --> 00:00:01,000\nA: Hello there\n\n2\n00:00:01,000 --> 00:00:01,500\nB: friend.\n\n3\n00:00:02,000 --> 00:00:03,500\nB: How are you.\n\n"
    );
    let (_, vtt) = post(
        &r,
        &[M, ("response_format", "vtt"), ("x_diarize", " true ")],
    )
    .await;
    assert_eq!(
        vtt,
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v A>Hello there\n\n00:00:01.000 --> 00:00:01.500\n<v B>friend.\n\n00:00:02.000 --> 00:00:03.500\n<v B>How are you.\n\n"
    );
}

#[tokio::test]
async fn text_and_json_merge_runs_across_segments() {
    let r = rig("text", Opts::default());
    let (st, text) = post(&r, &[M, ("response_format", "text"), ("x_diarize", "true")]).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(text, "A: Hello there\nB: friend. How are you.");
    let (_, v) = post_json(&r, &[M, ("response_format", "json"), ("x_diarize", "true")]).await;
    assert_eq!(v["text"], "A: Hello there\nB: friend. How are you.");
    assert_eq!(v["usage"]["type"], "duration");
    assert_eq!(v["usage"]["seconds"], 4.0);
    let (_, v) = post_json(&r, &[M, ("x_diarize", "true")]).await;
    assert_eq!(
        v["text"], "A: Hello there\nB: friend. How are you.",
        "json is the default format"
    );
}

#[tokio::test]
async fn letters_follow_first_appearance_not_slot_numbers() {
    let r = rig(
        "letters",
        Opts {
            env: vec![(
                "FAKE_TURNS",
                r#"[{"slot":7,"start":0.0,"end":1.0},{"slot":0,"start":1.0,"end":2.5},{"slot":7,"start":2.5,"end":4.0}]"#,
            )],
            ..Opts::default()
        },
    );
    let (_, text) = post(&r, &[M, ("response_format", "text"), ("x_diarize", "true")]).await;
    assert_eq!(text, "A: Hello there\nB: friend. How\nA: are you.");
}

#[tokio::test]
async fn no_speech_renders_as_without_speakers() {
    let none = rig(
        "nospeech",
        Opts {
            env: vec![("FAKE_NO_SPEECH", "1")],
            ..Opts::default()
        },
    );
    let (st, v) = post_json(&none, &[M, ("response_format", "diarized_json")]).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["segments"], json!([]));
    assert_eq!(v["text"], "Hello there friend. How are you.");
    let (_, v) = post_json(
        &none,
        &[
            M,
            ("response_format", "verbose_json"),
            ("x_diarize", "true"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "segment"),
        ],
    )
    .await;
    assert!(v["segments"][0]["speaker"].is_null() && v["segments"][0].get("speaker").is_some());
    assert!(
        v["words"]
            .as_array()
            .unwrap()
            .iter()
            .all(|w| w["speaker"].is_null())
    );
    for fmt in ["srt", "vtt", "text", "json"] {
        let plain = rig("plain", Opts::default());
        let (_, with) = post(&none, &[M, ("response_format", fmt), ("x_diarize", "true")]).await;
        let (_, without) = post(&plain, &[M, ("response_format", fmt)]).await;
        assert_eq!(with, without, "{fmt}");
    }
}

#[tokio::test]
async fn no_words_and_short_audio_render_as_no_speech_without_starting_the_helper() {
    let empty = rig(
        "nowords",
        Opts {
            engine: Ok(Transcription::default()),
            ..Opts::default()
        },
    );
    let (st, v) = post_json(&empty, &[M, ("response_format", "diarized_json")]).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["segments"], json!([]));
    assert_eq!(v["text"], "");
    let short = rig("short", Opts::default());
    let (st, body) = raw(
        &short.app,
        request(&[M, ("response_format", "diarized_json")], &wav(0.05)),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["segments"], json!([]));
    assert_eq!(v["text"], "");
    assert!(short.runs().is_empty(), "the helper never ran");
    assert_eq!(short.engine_samples.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_segment_without_words_joins_as_one_word_spanning_it() {
    let mut t = canned();
    t.segments[1].words.clear();
    let r = rig(
        "nowordseg",
        Opts {
            engine: Ok(t),
            ..Opts::default()
        },
    );
    let (_, v) = post_json(&r, &[M, ("response_format", "diarized_json")]).await;
    let segs = v["segments"].as_array().unwrap();
    assert_eq!(segs.len(), 3, "{v}");
    assert_eq!(segs[2]["text"], "How are you.");
    assert_eq!(segs[2]["start"], 2.0);
    assert_eq!(segs[2]["end"], 3.5);
    assert_eq!(segs[2]["speaker"], "B");
}

#[tokio::test]
async fn x_diarize_must_be_true_or_false() {
    let r = rig("badx", Opts::default());
    for bad in ["maybe", "1", "yes"] {
        let res = post_json(&r, &[M, ("x_diarize", bad)]).await;
        assert_400(&res, "x_diarize", "invalid_value");
    }
    let (st, _) = post_json(&r, &[M, ("x_diarize", "")]).await;
    assert_eq!(st, StatusCode::OK, "empty means false");
    assert!(r.runs().is_empty(), "nothing started");
}

#[tokio::test]
async fn x_embeddings_is_refused_whatever_its_value_and_the_helper_never_starts() {
    let r = rig("emb", Opts::default());
    let message = "voiceprints are not available on transcriptions or jobs; use POST /hark/v1/diarize or the session routes";
    for v in ["true", "false", ""] {
        for diarize in [None, Some(("x_diarize", "true"))] {
            let mut fields = vec![M, ("x_embeddings", v)];
            fields.extend(diarize);
            let res = post_json(&r, &fields).await;
            assert_400(&res, "x_embeddings", "invalid_value");
            assert_eq!(res.1["error"]["message"], message);
        }
    }
    assert!(r.runs().is_empty(), "the helper never started");
}

#[tokio::test]
async fn disabled_is_refused_before_decoding_with_the_asking_param() {
    let r = rig(
        "off",
        Opts {
            enabled: false,
            ..Opts::default()
        },
    );
    let bad_audio = request(&[M, ("x_diarize", "true")], b"not audio");
    let (st, body) = raw(&r.app, bad_audio).await;
    let res = (st, serde_json::from_str::<Value>(&body).unwrap());
    assert_400(&res, "x_diarize", "diarization_disabled");
    assert!(
        res.1["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--diarization")
    );
    let res = post_json(&r, &[M, ("response_format", "diarized_json")]).await;
    assert_400(&res, "response_format", "diarization_disabled");
    let (st, _) = post_json(&r, &[M, ("response_format", "verbose_json")]).await;
    assert_eq!(st, StatusCode::OK, "no speakers asked, no refusal");
}

#[tokio::test]
async fn missing_helper_or_model_is_diarizer_not_installed() {
    for (tag, o) in [
        (
            "nohelper",
            Opts {
                helper: false,
                ..Opts::default()
            },
        ),
        (
            "nomodel",
            Opts {
                diar: false,
                ..Opts::default()
            },
        ),
    ] {
        let r = rig(tag, o);
        assert_400(
            &post_json(&r, &[M, ("x_diarize", "true")]).await,
            "x_diarize",
            "diarizer_not_installed",
        );
        assert_400(
            &post_json(&r, &[M, ("response_format", "diarized_json")]).await,
            "response_format",
            "diarizer_not_installed",
        );
    }
}

#[tokio::test]
async fn helper_exit_4_is_diarizer_not_installed_with_the_asking_param() {
    let r = rig(
        "exit4",
        Opts {
            env: vec![("FAKE_EXIT_CPU", "4"), ("FAKE_ERR_CPU", "model_unusable")],
            ..Opts::default()
        },
    );
    assert_400(
        &post_json(&r, &[M, ("x_diarize", "true")]).await,
        "x_diarize",
        "diarizer_not_installed",
    );
    assert_400(
        &post_json(&r, &[M, ("response_format", "diarized_json")]).await,
        "response_format",
        "diarizer_not_installed",
    );
}

#[tokio::test]
async fn a_crashing_helper_is_diarization_failed_and_the_next_request_works() {
    let r = rig(
        "crash",
        Opts {
            env: vec![("FAKE_FAIL_FIRST", "2")],
            device: "auto",
            ..Opts::default()
        },
    );
    let res = post_json(&r, &[M, ("response_format", "diarized_json")]).await;
    assert_400(&res, "response_format", "diarization_failed");
    assert_eq!(r.runs().len(), 2, "the GPU run and its CPU retry both ran");
    let health = raw(&r.app, Request::get("/health").body(Body::empty()).unwrap()).await;
    assert_eq!(health.0, StatusCode::OK);
    assert!(health.1.contains("\"ok\""), "{}", health.1);
    let status = raw(
        &r.app,
        Request::get("/hark/v1/status").body(Body::empty()).unwrap(),
    )
    .await;
    let d = serde_json::from_str::<Value>(&status.1).unwrap()["diarization"].clone();
    assert_eq!(d["last_error"], "diarization_failed", "{d}");
    assert_eq!(d["running"], 0);
    assert_eq!(d["queued"], 0);
    let (st, v) = post_json(
        &r,
        &[
            M,
            ("x_diarize", "true"),
            ("response_format", "verbose_json"),
        ],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let status = raw(
        &r.app,
        Request::get("/hark/v1/status").body(Body::empty()).unwrap(),
    )
    .await;
    let d = serde_json::from_str::<Value>(&status.1).unwrap()["diarization"].clone();
    assert!(d["last_error"].is_null(), "{d}");
}

#[tokio::test]
async fn garbage_from_the_helper_is_diarization_failed_with_x_diarize() {
    let r = rig(
        "garbage",
        Opts {
            env: vec![("FAKE_GARBAGE_CPU", "1")],
            ..Opts::default()
        },
    );
    assert_400(
        &post_json(&r, &[M, ("x_diarize", "true")]).await,
        "x_diarize",
        "diarization_failed",
    );
}

#[tokio::test]
async fn an_engine_failure_is_its_own_error_even_when_the_helper_would_succeed() {
    let r = rig(
        "engfail",
        Opts {
            engine: Err("boom".into()),
            ..Opts::default()
        },
    );
    let (st, body) = post(&r, &[M, ("response_format", "diarized_json")]).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(
        body.contains("transcription_failed") || body.contains("boom"),
        "{body}"
    );
}

#[tokio::test]
async fn openai_diarize_fields_are_ignored_and_the_alias_resolves() {
    let r = rig("ignored", Opts::default());
    let (st, v) = post_json(
        &r,
        &[
            ("model", "gpt-4o-transcribe-diarize"),
            ("response_format", "diarized_json"),
            ("chunking_strategy", "auto"),
            ("known_speaker_names[]", "agent"),
            ("known_speaker_references[]", "data:audio/wav;base64,AAAA"),
        ],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["segments"][0]["speaker"], "A");
}

#[tokio::test]
async fn a_user_alias_overrides_the_diarize_alias() {
    let r = rig(
        "alias",
        Opts {
            aliases: vec![("gpt-4o-transcribe-diarize", "no-such-model")],
            ..Opts::default()
        },
    );
    let (st, _) = post_json(
        &r,
        &[
            ("model", "gpt-4o-transcribe-diarize"),
            ("response_format", "diarized_json"),
        ],
    )
    .await;
    assert_ne!(st, StatusCode::OK);
}

#[tokio::test]
async fn without_speakers_every_format_is_unchanged_and_never_mentions_a_speaker() {
    // The helper is absent: any attempt to use it would fail the request.
    let r = rig(
        "d22",
        Opts {
            helper: false,
            ..Opts::default()
        },
    );
    let t = canned();
    let mut seen = Vec::new();
    for fmt in ["json", "text", "srt", "vtt", "verbose_json"] {
        for extra in [None, Some(("x_diarize", "false")), Some(("x_diarize", ""))] {
            let mut fields = vec![M, ("response_format", fmt)];
            fields.extend(extra);
            if fmt == "verbose_json" {
                fields.push(("timestamp_granularities[]", "word"));
                fields.push(("timestamp_granularities[]", "segment"));
            }
            let (st, body) = post(&r, &fields).await;
            assert_eq!(st, StatusCode::OK, "{fmt}: {body}");
            assert!(!body.contains("\"speaker\""), "{fmt}: {body}");
            assert!(
                !body.contains("A: ") && !body.contains("<v "),
                "{fmt}: {body}"
            );
            seen.push((fmt, body));
        }
    }
    let by = |f: &str| seen.iter().find(|(k, _)| *k == f).unwrap().1.clone();
    assert_eq!(by("text"), t.text());
    assert_eq!(
        by("srt"),
        "1\n00:00:00,000 --> 00:00:01,500\nHello there friend.\n\n2\n00:00:02,000 --> 00:00:03,500\nHow are you.\n\n"
    );
    assert!(
        by("vtt").starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello there friend.\n\n")
    );
    let json: Value = serde_json::from_str(&by("json")).unwrap();
    assert_eq!(
        json,
        json!({"text": t.text(), "usage": {"type": "duration", "seconds": 4.0}})
    );
    let verbose: Value = serde_json::from_str(&by("verbose_json")).unwrap();
    assert_eq!(verbose["words"].as_array().unwrap().len(), 6);
    assert!(
        verbose["words"][0]
            .as_object()
            .unwrap()
            .keys()
            .eq(["end", "start", "word"])
    );
    // Same body whatever the x_diarize spelling of "off".
    for fmt in ["json", "text", "srt", "vtt", "verbose_json"] {
        let bodies: Vec<&String> = seen
            .iter()
            .filter(|(k, _)| *k == fmt)
            .map(|(_, b)| b)
            .collect();
        assert!(bodies.windows(2).all(|w| w[0] == w[1]), "{fmt}");
    }
}

#[tokio::test]
async fn jobs_accept_diarized_json_but_this_rig_hands_the_manager_no_diarizer() {
    let r = rig("jobs", Opts::default());
    let b = "jb";
    let mut body = Vec::new();
    for (k, v) in [("model", "whisper-1"), ("response_format", "diarized_json")] {
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!("--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
    );
    body.extend_from_slice(&wav(1.0));
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    let req = Request::post("/hark/v1/jobs")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap();
    let (st, text) = raw(&r.app, req).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["param"], "response_format");
    assert_eq!(v["error"]["code"], "diarizer_not_installed");
}

/// Status, content type, model header and raw body.
async fn full(r: &Rig, fields: &[(&str, &str)]) -> (StatusCode, String, String, String) {
    let resp = r
        .app
        .clone()
        .oneshot(request(fields, &wav(4.0)))
        .await
        .unwrap();
    let status = resp.status();
    let header = |name: &str| resp.headers()[name].to_str().unwrap().to_string();
    let (kind, model) = (header("content-type"), header("x-hark-model"));
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        kind,
        model,
        String::from_utf8(bytes.to_vec()).unwrap(),
    )
}

#[tokio::test]
async fn every_rendering_is_pinned_byte_for_byte_with_and_without_speakers() {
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

    let speech = rig("pin", Opts::default());
    let none = rig(
        "pin-none",
        Opts {
            env: vec![("FAKE_NO_SPEECH", "1")],
            ..Opts::default()
        },
    );
    let cases: [(&Rig, &str, &str, String); 17] = [
        (&speech, "json", "false", plain_json.into()),
        (&speech, "text", "false", plain_text.into()),
        (&speech, "srt", "false", plain_srt.into()),
        (&speech, "vtt", "false", plain_vtt.into()),
        (
            &speech,
            "verbose_json",
            "false",
            verbose(hark::format::verbose_json(&canned(), 4.0, 0.0, &both)),
        ),
        (
            &speech,
            "json",
            "true",
            r#"{"text":"A: Hello there\nB: friend. How are you.","usage":{"seconds":4.0,"type":"duration"}}"#.into(),
        ),
        (&speech, "text", "true", "A: Hello there\nB: friend. How are you.".into()),
        (
            &speech,
            "srt",
            "true",
            "1\n00:00:00,000 --> 00:00:01,000\nA: Hello there\n\n2\n00:00:01,000 --> 00:00:01,500\nB: friend.\n\n3\n00:00:02,000 --> 00:00:03,500\nB: How are you.\n\n".into(),
        ),
        (
            &speech,
            "vtt",
            "true",
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v A>Hello there\n\n00:00:01.000 --> 00:00:01.500\n<v B>friend.\n\n00:00:02.000 --> 00:00:03.500\n<v B>How are you.\n\n".into(),
        ),
        (
            &speech,
            "verbose_json",
            "true",
            verbose(hark::format::verbose_json_speakers(
                &canned(),
                4.0,
                0.0,
                &both,
                spoken.as_ref(),
            )),
        ),
        (&speech, "diarized_json", "false", DIARIZED.into()),
        (&none, "json", "true", plain_json.into()),
        (&none, "text", "true", plain_text.into()),
        (&none, "srt", "true", plain_srt.into()),
        (&none, "vtt", "true", plain_vtt.into()),
        (
            &none,
            "verbose_json",
            "true",
            verbose(hark::format::verbose_json_speakers(
                &canned(),
                4.0,
                0.0,
                &both,
                None,
            )),
        ),
        (
            &none,
            "diarized_json",
            "false",
            r#"{"task":"transcribe","duration":4.0,"text":"Hello there friend. How are you.","segments":[],"usage":{"type":"duration","seconds":4.0}}"#.into(),
        ),
    ];
    for (r, format, x_diarize, expected) in cases {
        let mut fields = vec![M, ("response_format", format), ("x_diarize", x_diarize)];
        if format == "verbose_json" {
            fields.push(("timestamp_granularities[]", "word"));
            fields.push(("timestamp_granularities[]", "segment"));
        }
        let kind = if format.ends_with("json") {
            "application/json"
        } else {
            "text/plain; charset=utf-8"
        };
        let (st, got_kind, model, body) = full(r, &fields).await;
        let case = format!("{format} x_diarize={x_diarize}");
        assert_eq!(st, StatusCode::OK, "{case}: {body}");
        assert_eq!(
            (got_kind.as_str(), model.as_str()),
            (kind, "base"),
            "{case}"
        );
        assert_eq!(body, expected, "{case}");
    }
}

const DIARIZED: &str = concat!(
    r#"{"task":"transcribe","duration":4.0,"text":"Hello there friend. How are you.","segments":["#,
    r#"{"type":"transcript.text.segment","id":"seg_001","start":0.0,"end":1.0,"text":"Hello there","speaker":"A"},"#,
    r#"{"type":"transcript.text.segment","id":"seg_002","start":1.0,"end":1.5,"text":"friend.","speaker":"B"},"#,
    r#"{"type":"transcript.text.segment","id":"seg_003","start":2.0,"end":3.5,"text":"How are you.","speaker":"B"}],"#,
    r#""usage":{"type":"duration","seconds":4.0}}"#
);
