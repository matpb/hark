use super::*;
use crate::pipeline::{Segment, Word};
use crate::scheduler::{
    DeviceStatus, LastError, ModelStatus, QueueDepths, RunningStatus, StatusReport,
};
use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use tower::ServiceExt;

struct Fake;
impl Transcriber for Fake {
    fn status(&self) -> StatusReport {
        StatusReport {
            device: DeviceStatus {
                name: "Test GPU".into(),
                index: Some(1),
                fell_back_from: None,
            },
            models: vec![ModelStatus {
                id: "base".into(),
                load_ms: 1200,
                states: 2,
                vram_per_state_mib: Some(310),
                realtime_factor: Some(0.04),
                file_mib: Some(142),
                active: true,
                last_load_reason: "preload",
                chunks_since_recycle: Some(7),
                recycles: Some(1),
            }],
            queues: QueueDepths {
                interactive: 1,
                batch: 2,
                live: 0,
            },
            running: vec![
                RunningStatus {
                    state: 0,
                    status: "running",
                    lane: Some("batch"),
                    request_id: Some("req_1".into()),
                    model: Some("base".into()),
                    chunk: Some(3),
                },
                RunningStatus {
                    state: 1,
                    status: "idle",
                    lane: None,
                    request_id: None,
                    model: None,
                    chunk: None,
                },
            ],
            aborted_chunks: 4,
            last_error: Some(LastError {
                message: "boom".into(),
                time: "2026-10-27T12:00:00Z".into(),
            }),
            ..StatusReport::default()
        }
    }

    fn transcribe(
        &self,
        _m: &ModelRef,
        audio: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        assert!(audio.len() >= MIN_SAMPLES, "engine called for short audio");
        Ok(Transcription {
            language: Some("en".into()),
            segments: vec![Segment {
                id: 0,
                seek_cs: 0,
                start: 0.0,
                end: 1.5,
                text: " hello world".into(),
                tokens: vec![1, 2],
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                words: vec![
                    Word {
                        word: "hello".into(),
                        start: 0.0,
                        end: 0.5,
                    },
                    Word {
                        word: "world".into(),
                        start: 0.6,
                        end: 1.5,
                    },
                ],
            }],
            ..Default::default()
        })
    }
}

/// State over fresh temp dirs: models dir with a fake `base`, jobs dir per tag.
fn test_state(
    tag: &str,
    mut cfg: Config,
    engine: Arc<dyn Transcriber>,
    vocabulary: VocabularyStore,
) -> AppState {
    let base = std::env::temp_dir().join(format!("hark-server-test-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("ggml-base.bin"), b"fake").unwrap();
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    cfg.jobs.dir = base.join(format!("jobs-{n}")).display().to_string();
    let registry = Arc::new(Registry::new(
        vec![base],
        [("whisper-1".to_string(), "base".to_string())].into(),
    ));
    let cfg = Arc::new(cfg);
    let jobs = JobManager::open(cfg.clone(), registry.clone(), engine.clone()).unwrap();
    AppState::new(cfg, registry, engine, Arc::new(vocabulary), jobs)
}

fn app(tag: &str) -> Router {
    app_with(tag, Config::default())
}

fn app_with(tag: &str, cfg: Config) -> Router {
    router(test_state(
        tag,
        cfg,
        Arc::new(Fake),
        VocabularyStore::new(&Default::default()),
    ))
}

fn wav(rate: u32, samples: usize) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut buf = std::io::Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
    for _ in 0..samples {
        w.write_sample(0i16).unwrap();
    }
    w.finalize().unwrap();
    buf.into_inner()
}

fn multipart(fields: &[(&str, &[u8])]) -> Request<Body> {
    let mut body = Vec::new();
    for (name, data) in fields {
        body.extend_from_slice(
            format!("--XB\r\nContent-Disposition: form-data; name=\"{name}\"").as_bytes(),
        );
        if *name == "file" {
            body.extend_from_slice(b"; filename=\"a.wav\"\r\nContent-Type: audio/wav");
        }
        body.extend_from_slice(b"\r\n\r\n");
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--XB--\r\n");
    Request::post("/v1/audio/transcriptions")
        .header("content-type", "multipart/form-data; boundary=XB")
        .body(Body::from(body))
        .unwrap()
}

async fn call(app: Router, req: Request<Body>) -> (StatusCode, serde_json::Value, String) {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let text = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let json = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
    (status, json, text)
}

fn assert_envelope(v: &serde_json::Value, code: &str) {
    let e = &v["error"];
    assert!(e["message"].is_string(), "{v}");
    assert!(e["type"].is_string(), "{v}");
    assert!(e.get("param").is_some(), "{v}");
    assert_eq!(e["code"], code, "{v}");
}

#[tokio::test]
async fn origin_header_is_forbidden() {
    let req = Request::get("/v1/models")
        .header("origin", "http://evil.example")
        .body(Body::empty())
        .unwrap();
    let resp = app("origin").oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    assert!(
        resp.headers()
            .keys()
            .all(|k| !k.as_str().starts_with("access-control"))
    );
    let req = Request::get("/health")
        .header("origin", "null")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app("origin2").oneshot(req).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );
}

#[tokio::test]
async fn unknown_model_is_404_envelope() {
    let (s, v, _) = call(
        app("m404"),
        multipart(&[("file", &wav(16000, 16000)), ("model", b"nope")]),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_envelope(&v, "model_not_found");
    let (s, v, _) = call(
        app("m404b"),
        multipart(&[("file", &wav(16000, 16000)), ("model", b"../ggml-base.bin")]),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_envelope(&v, "model_not_found");
}

#[tokio::test]
async fn missing_file_and_model_are_400() {
    let (s, v, _) = call(app("nofile"), multipart(&[("model", b"whisper-1")])).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "missing_required_parameter");
    assert_eq!(v["error"]["param"], "file");
    let (s, v, _) = call(app("nomodel"), multipart(&[("file", &wav(16000, 16000))])).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["param"], "model");
}

#[tokio::test]
async fn live_priority_and_bad_fields_are_400() {
    let f = wav(16000, 16000);
    for (name, val, code) in [
        ("x_priority", &b"live"[..], "unsupported_value"),
        ("x_priority", b"urgent", "invalid_value"),
        ("timestamp_granularities[]", b"word", "invalid_value"),
        ("response_format", b"xml", "invalid_value"),
        ("temperature", b"1.5", "invalid_value"),
        ("temperature", b"abc", "invalid_value"),
        ("language", b"klingon", "invalid_value"),
        ("x_vad", b"maybe", "invalid_value"),
        ("timestamp_granularities[]", b"char", "invalid_value"),
    ] {
        let (s, v, _) = call(
            app("bad"),
            multipart(&[("file", &f), ("model", b"whisper-1"), (name, val)]),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{name}={val:?}");
        assert_envelope(&v, code);
    }
}

struct Recorder(std::sync::Mutex<Vec<Vec<String>>>);
impl Transcriber for Recorder {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        self.0.lock().unwrap().push(o.vocabulary.clone());
        Ok(Transcription::default())
    }
}

fn vocab_app(tag: &str) -> (Router, Arc<Recorder>) {
    let cfg = Config::from_toml(
        "[vocabulary.default]\nterms = [\"Kubernetes\", \"Grafana\"]\n[vocabulary.legal]\nterms = [\"estoppel\"]\n",
    )
    .unwrap();
    let rec = Arc::new(Recorder(Default::default()));
    let vocab = VocabularyStore::new(&cfg.vocabulary);
    let app = router(test_state(tag, cfg, rec.clone(), vocab));
    (app, rec)
}

#[tokio::test]
async fn x_vocabulary_selects_the_profile_the_engine_sees() {
    let (app, rec) = vocab_app("vocab");
    let f = wav(16000, 32000);
    for val in [None, Some(&b"default"[..]), Some(b"legal"), Some(b"none")] {
        let mut fields: Vec<(&str, &[u8])> = vec![("file", &f), ("model", b"whisper-1")];
        if let Some(v) = val {
            fields.push(("x_vocabulary", v));
        }
        let (s, v, _) = call(app.clone(), multipart(&fields)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
    }
    let seen = rec.0.lock().unwrap().clone();
    let want: Vec<Vec<String>> = vec![
        vec!["Kubernetes".into(), "Grafana".into()],
        vec!["Kubernetes".into(), "Grafana".into()],
        vec!["estoppel".into()],
        vec![],
    ];
    assert_eq!(seen, want);
}

struct RuleRecorder(std::sync::Mutex<Vec<Vec<(String, String)>>>);
impl Transcriber for RuleRecorder {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        self.0.lock().unwrap().push(o.corrections.clone());
        Ok(Transcription::default())
    }
}

#[tokio::test]
async fn corrections_reach_the_engine_whatever_x_vocabulary_says() {
    let table = "[corrections]\n\"OKPI\" = \"OKAPI\"\n\"Datagrid\" = \"DataGrid\"\n";
    let want: Vec<(String, String)> = [("Datagrid", "DataGrid"), ("OKPI", "OKAPI")]
        .map(|(f, t)| (f.to_string(), t.to_string()))
        .into();
    for (tag, toml, want) in [("rules", table, want), ("norules", "", Vec::new())] {
        let cfg = Config::from_toml(toml).unwrap();
        let rec = Arc::new(RuleRecorder(Default::default()));
        let vocab = VocabularyStore::new(&cfg.vocabulary);
        let app = router(test_state(tag, cfg, rec.clone(), vocab));
        let f = wav(16000, 32000);
        for val in [Some(&b"none"[..]), None] {
            let mut fields: Vec<(&str, &[u8])> = vec![("file", &f), ("model", b"whisper-1")];
            if let Some(v) = val {
                fields.push(("x_vocabulary", v));
            }
            let (s, v, _) = call(app.clone(), multipart(&fields)).await;
            assert_eq!(s, StatusCode::OK, "{v}");
        }
        assert_eq!(*rec.0.lock().unwrap(), [want.clone(), want], "{tag}");
    }
}

/// Records (profile terms, keywords) per decode; fails with `KeywordsTooLong` when `refuse` is set.
struct KeywordRecorder {
    seen: std::sync::Mutex<Vec<(Vec<String>, Vec<String>)>>,
    refuse: bool,
}

impl Transcriber for KeywordRecorder {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        self.seen
            .lock()
            .unwrap()
            .push((o.vocabulary.clone(), o.keywords.clone()));
        if self.refuse {
            return Err(EngineError::KeywordsTooLong {
                needed: 300,
                limit: 223,
            });
        }
        Ok(Transcription::default())
    }
}

fn keyword_app(tag: &str, refuse: bool) -> (Router, Arc<KeywordRecorder>) {
    let cfg = Config::from_toml(
        "[vocabulary.default]\nterms = [\"Kubernetes\", \"Grafana\"]\n[vocabulary.legal]\nterms = [\"estoppel\"]\n",
    )
    .unwrap();
    let rec = Arc::new(KeywordRecorder {
        seen: Default::default(),
        refuse,
    });
    let vocab = VocabularyStore::new(&cfg.vocabulary);
    (router(test_state(tag, cfg, rec.clone(), vocab)), rec)
}

fn refs(owned: &[(String, Vec<u8>)]) -> Vec<(&str, &[u8])> {
    owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect()
}

#[tokio::test]
async fn keywords_in_both_field_spellings_reach_the_engine_trimmed_and_deduped() {
    let (app, rec) = keyword_app("kw-spell", false);
    let f = wav(16000, 32000);
    let (s, v, _) = call(
        app,
        multipart(&[
            ("file", &f),
            ("model", b"whisper-1"),
            ("keywords[]", b"  Ghidra "),
            ("keywords", b"Zstandard"),
            ("keywords[]", b"ghidra"),
            ("keywords[]", b"Yggdrasil"),
        ]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let seen = rec.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].1, ["Ghidra", "Zstandard", "Yggdrasil"]);
}

#[tokio::test]
async fn keywords_leave_the_profile_resolution_unchanged() {
    let (app, rec) = keyword_app("kw-profile", false);
    let f = wav(16000, 32000);
    for val in [None, Some(&b"none"[..]), Some(b"legal")] {
        let mut fields: Vec<(&str, &[u8])> = vec![
            ("file", &f),
            ("model", b"whisper-1"),
            ("keywords[]", b"Ghidra"),
        ];
        if let Some(v) = val {
            fields.push(("x_vocabulary", v));
        }
        let (s, v, _) = call(app.clone(), multipart(&fields)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
    }
    let kw = vec!["Ghidra".to_string()];
    let want: Vec<(Vec<String>, Vec<String>)> = vec![
        (vec!["Kubernetes".into(), "Grafana".into()], kw.clone()),
        (vec![], kw.clone()),
        (vec!["estoppel".into()], kw),
    ];
    assert_eq!(*rec.seen.lock().unwrap(), want);
}

#[tokio::test]
async fn requests_without_keywords_carry_none() {
    let (app, rec) = keyword_app("kw-none", false);
    let f = wav(16000, 32000);
    let (s, _, _) = call(app, multipart(&[("file", &f), ("model", b"whisper-1")])).await;
    assert_eq!(s, StatusCode::OK);
    assert!(rec.seen.lock().unwrap()[0].1.is_empty());
}

#[tokio::test]
async fn a_hundred_keywords_with_every_normal_field_is_accepted() {
    let (app, rec) = keyword_app("kw-100", false);
    let f = wav(16000, 32000);
    let mut owned: Vec<(String, Vec<u8>)> = vec![
        ("file".into(), f),
        ("model".into(), b"whisper-1".to_vec()),
        ("language".into(), b"en".to_vec()),
        ("prompt".into(), b"hello".to_vec()),
        ("response_format".into(), b"verbose_json".to_vec()),
        ("temperature".into(), b"0.2".to_vec()),
        ("timestamp_granularities[]".into(), b"word".to_vec()),
        ("timestamp_granularities[]".into(), b"segment".to_vec()),
        ("x_priority".into(), b"batch".to_vec()),
        ("x_vad".into(), b"false".to_vec()),
        ("x_vocabulary".into(), b"none".to_vec()),
    ];
    for i in 0..100 {
        owned.push(("keywords[]".into(), format!("term{i}").into_bytes()));
    }
    let (s, v, _) = call(app, multipart(&refs(&owned))).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(rec.seen.lock().unwrap()[0].1.len(), 100);
}

#[tokio::test]
async fn a_hundred_and_first_keyword_is_400_too_many_keywords() {
    let (app, rec) = keyword_app("kw-101", false);
    let f = wav(16000, 32000);
    for name in ["keywords[]", "keywords"] {
        let mut owned: Vec<(String, Vec<u8>)> = vec![
            ("model".into(), b"whisper-1".to_vec()),
            ("file".into(), f.clone()),
        ];
        for i in 0..101 {
            owned.push((name.into(), format!("term{i}").into_bytes()));
        }
        let (s, v, _) = call(app.clone(), multipart(&refs(&owned))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{name}");
        assert_envelope(&v, "too_many_keywords");
        assert_eq!(v["error"]["param"], "keywords");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(
            v["error"]["message"],
            "a request may carry at most 100 keywords"
        );
    }
    assert!(rec.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn invalid_keywords_are_400_invalid_value_with_param_keywords() {
    let (app, rec) = keyword_app("kw-bad", false);
    let f = wav(16000, 32000);
    let long = "x".repeat(51);
    for (bad, message) in [
        (&b""[..], "keywords[1] is empty"),
        (b"  ", "keywords[1] is empty"),
        (
            b"a<b",
            "keywords[1] must not contain '<', '>', line breaks or other control characters",
        ),
        (
            b"two\nlines",
            "keywords[1] must not contain '<', '>', line breaks or other control characters",
        ),
        (long.as_bytes(), "keywords[1] is longer than 50 characters"),
    ] {
        let (s, v, _) = call(
            app.clone(),
            multipart(&[
                ("file", &f),
                ("model", b"whisper-1"),
                ("keywords[]", b"ok"),
                ("keywords[]", bad),
            ]),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad:?}");
        assert_envelope(&v, "invalid_value");
        assert_eq!(v["error"]["param"], "keywords");
        assert_eq!(v["error"]["message"], message);
    }
    assert!(rec.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn keywords_the_engine_cannot_fit_are_400_keywords_too_long() {
    let (app, rec) = keyword_app("kw-long", true);
    let f = wav(16000, 32000);
    let (s, v, text) = call(
        app,
        multipart(&[
            ("file", &f),
            ("model", b"whisper-1"),
            ("keywords[]", b"Ghidra"),
        ]),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{text}");
    assert_envelope(&v, "keywords_too_long");
    assert_eq!(v["error"]["param"], "keywords");
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(
        v["error"]["message"],
        "keywords and prompt need 300 prompt tokens; the model keeps at most 223"
    );
    assert!(!text.contains("Ghidra"));
    assert_eq!(rec.seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn unknown_or_malformed_x_vocabulary_is_400() {
    let (app, rec) = vocab_app("vocab400");
    let f = wav(16000, 32000);
    for bad in [&b"nope"[..], b"Bad Name", b"../x", b"NONE"] {
        let (s, v, _) = call(
            app.clone(),
            multipart(&[("file", &f), ("model", b"whisper-1"), ("x_vocabulary", bad)]),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad:?}");
        assert_envelope(&v, "invalid_value");
        assert_eq!(v["error"]["param"], "x_vocabulary");
    }
    assert!(
        rec.0.lock().unwrap().is_empty(),
        "engine ran for a bad profile"
    );
}

/// The request of `multipart`, sent in 4 KiB frames that arrive one at a time.
async fn in_frames(req: Request<Body>) -> Request<Body> {
    let (parts, body) = req.into_parts();
    let bytes = body.collect().await.unwrap().to_bytes();
    let body = Body::from_stream(futures_util::stream::unfold(bytes, |mut rest| async {
        tokio::task::yield_now().await;
        let frame = rest.split_to(rest.len().min(4096));
        (!frame.is_empty()).then_some((Ok::<_, std::io::Error>(frame), rest))
    }));
    Request::from_parts(parts, body)
}

#[tokio::test]
async fn a_text_field_over_64_kib_is_refused_and_one_at_the_cap_is_not() {
    let a = app("textcap");
    let w = wav(16000, 32000);
    let at_cap = vec![b'a'; 65536];
    let (s, v, _) = call(
        a.clone(),
        multipart(&[("file", &w), ("model", b"whisper-1"), ("prompt", &at_cap)]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let over = vec![b'a'; 65537];
    for name in ["prompt", "language", "x_vocabulary", "keywords[]"] {
        let req = multipart(&[("file", &w), ("model", b"whisper-1"), (name, &over)]);
        let (s, v, _) = call(a.clone(), in_frames(req).await).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{name}: {v}");
        assert_envelope(&v, "field_too_large");
        assert_eq!(
            v["error"]["message"],
            format!("field `{name}` is too large")
        );
    }
}

#[test]
fn decoder_messages_lose_their_paths_and_are_otherwise_untouched() {
    let head = "could not decode audio: ffmpeg could not decode the file: ";
    for (line, want) in [
        (
            "cannot open /srv/My Models/x.gguf: bad magic",
            "cannot open <path> bad magic",
        ),
        (r"C:\Users\A B\clip.wav: denied", "<path> denied"),
        (
            "the upload:  Invalid data\tfound when processing input",
            "the upload:  Invalid data\tfound when processing input",
        ),
        ("", ""),
    ] {
        let e = audio_error(AudioError::Decode(format!(
            "ffmpeg could not decode the file: {line}"
        )));
        assert_eq!(e.message, format!("{head}{want}"), "{line}");
        assert_eq!(e.code, "invalid_audio");
    }
    let e = audio_error(AudioError::FfmpegMissing("cannot run /opt/x/ffmpeg".into()));
    assert_eq!(e.message, "ffmpeg is not available: cannot run <path>");
    assert_eq!(
        audio_error(AudioError::TooLong(5)).message,
        "audio is longer than the 5 s limit; submit long audio through the jobs API (/hark/v1/jobs)"
    );
}

#[tokio::test]
async fn garbage_audio_is_400_and_server_survives() {
    crate::require::ffmpeg();
    let a = app("garbage");
    let (s, v, _) = call(
        a.clone(),
        multipart(&[("file", b"definitely not audio"), ("model", b"whisper-1")]),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "invalid_audio");
    let (s, v, _) = call(
        a.clone(),
        multipart(&[("file", b""), ("model", b"whisper-1")]),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "invalid_audio");
    let (s, _, _) = call(a, Request::get("/health").body(Body::empty()).unwrap()).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn playlist_uploads_are_400_invalid_audio() {
    crate::require::ffmpeg();
    let d = std::env::temp_dir().join(format!("hark-playlist-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let wav_path = d.join("local.wav");
    std::fs::write(&wav_path, wav(44100, 44100)).unwrap();
    let m3u8 = b"#EXTM3U\n#EXTINF:1,\nfile:///etc/hostname\n".to_vec();
    let concat = format!("ffconcat version 1.0\nfile {}\n", wav_path.display()).into_bytes();
    for (name, body) in [("m3u8", m3u8), ("ffconcat", concat)] {
        let (s, v, text) = call(
            app("playlist"),
            multipart(&[("file", &body), ("model", b"whisper-1")]),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{name}: {text}");
        assert_envelope(&v, "invalid_audio");
        assert!(!text.contains("hark-playlist"), "{name}: {text}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[tokio::test]
async fn non_16k_wav_goes_through_ffmpeg() {
    crate::require::ffmpeg();
    let (s, v, _) = call(
        app("ffmpeg"),
        multipart(&[("file", &wav(44100, 44100 * 2)), ("model", b"whisper-1")]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["text"], "hello world");
    assert!((v["usage"]["seconds"].as_f64().unwrap() - 2.0).abs() < 0.05);
}

#[tokio::test]
async fn audio_over_sync_limit_is_413_pointing_to_jobs() {
    let mut cfg = Config::default();
    cfg.server.sync_max_audio_secs = 1;
    let a = app_with("toolong", cfg);
    let (s, v, _) = call(
        a,
        multipart(&[("file", &wav(16000, 48000)), ("model", b"whisper-1")]),
    )
    .await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_envelope(&v, "audio_too_long");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/hark/v1/jobs")
    );
}

#[tokio::test]
async fn srt_vtt_and_verbose_json_responses() {
    let f = wav(16000, 32000);
    let get = |fmt: &'static [u8], extra: Option<(&'static str, &'static [u8])>| {
        let mut fields: Vec<(&str, &[u8])> = vec![
            ("file", &f),
            ("model", b"whisper-1"),
            ("response_format", fmt),
        ];
        if let Some(e) = extra {
            fields.push(e);
        }
        call(app("fmt"), multipart(&fields))
    };
    let (s, _, body) = get(b"srt", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(body, "1\n00:00:00,000 --> 00:00:01,500\nhello world\n\n");
    let (_, _, body) = get(b"vtt", None).await;
    assert_eq!(
        body,
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nhello world\n\n"
    );
    let (s, v, _) = get(b"verbose_json", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["task"], "transcribe");
    assert_eq!(v["language"], "english");
    assert!(v.get("words").is_none());
    assert_eq!(v["segments"][0]["text"], " hello world");
    let (_, v, _) = get(
        b"verbose_json",
        Some(("timestamp_granularities[]", b"word")),
    )
    .await;
    assert!(v.get("segments").is_none());
    assert_eq!(v["words"][1]["word"], "world");
}

#[tokio::test]
async fn json_and_text_responses() {
    let f = wav(16000, 32000);
    let (s, v, _) = call(
        app("ok"),
        multipart(&[("file", &f), ("model", b"whisper-1")]),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["text"], "hello world");
    assert_eq!(v["usage"]["type"], "duration");
    assert_eq!(v["usage"]["seconds"].as_f64().unwrap(), 2.0);
    assert_eq!(v.as_object().unwrap().len(), 2);
    let resp = app("ok2")
        .oneshot(multipart(&[
            ("file", &f),
            ("model", b"whisper-1"),
            ("response_format", b"text"),
        ]))
        .await
        .unwrap();
    assert_eq!(
        resp.headers()[header::CONTENT_TYPE],
        "text/plain; charset=utf-8"
    );
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&body[..], b"hello world");
}

#[tokio::test]
async fn short_audio_returns_empty_without_engine() {
    let (s, v, _) = call(
        app("short"),
        multipart(&[("file", &wav(16000, 8000)), ("model", b"whisper-1")]),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["text"], "");
}

#[tokio::test]
async fn upload_over_limit_is_413() {
    let mut cfg = Config::default();
    cfg.server.max_upload_mb = 1;
    let a = router(test_state(
        "413",
        cfg,
        Arc::new(Fake),
        VocabularyStore::new(&Default::default()),
    ));
    let big = vec![0u8; 2 * 1024 * 1024];
    let (s, v, _) = call(a, multipart(&[("file", &big), ("model", b"whisper-1")])).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_envelope(&v, "file_too_large");
}

#[tokio::test]
async fn models_list_and_get() {
    let (s, v, _) = call(
        app("models"),
        Request::get("/v1/models").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["object"], "list");
    let ids: Vec<_> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["base", "whisper-1"]);
    for m in v["data"].as_array().unwrap() {
        assert_eq!(m["object"], "model");
        assert_eq!(m["owned_by"], "hark");
        assert!(m["created"].as_u64().unwrap() > 0);
    }
    let (s, v, _) = call(
        app("models2"),
        Request::get("/v1/models/whisper-1")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["id"], "whisper-1");
    let (s, v, _) = call(
        app("models3"),
        Request::get("/v1/models/small")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_envelope(&v, "model_not_found");
}

#[tokio::test]
async fn health_shape() {
    let (s, v, _) = call(
        app("health"),
        Request::get("/health").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["status"], "ok");
    assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
}

#[tokio::test]
async fn status_shape() {
    let (s, v, _) = call(
        app("status"),
        Request::get("/hark/v1/status").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["device"]["name"], "Test GPU");
    assert_eq!(v["device"]["index"], 1);
    assert_eq!(v["degraded"], false);
    let m = &v["models"][0];
    assert_eq!(m["id"], "base");
    assert_eq!(m["load_ms"], 1200);
    assert_eq!(m["states"], 2);
    assert_eq!(m["vram_per_state_mib"], 310);
    assert_eq!(m["realtime_factor"], 0.04);
    assert_eq!(v["queues"]["interactive"], 1);
    assert_eq!(v["queues"]["batch"], 2);
    assert_eq!(v["queues"]["live"], 0);
    assert_eq!(v["running"][0]["lane"], "batch");
    assert_eq!(v["running"][0]["request_id"], "req_1");
    assert_eq!(v["running"][0]["model"], "base");
    assert_eq!(v["running"][0]["chunk"], 3);
    assert!(v["running"][1]["lane"].is_null());
    assert_eq!(v["aborted_chunks"], 4);
    assert_eq!(v["models"][0]["chunks_since_recycle"], 7);
    assert_eq!(v["models"][0]["recycles"], 1);
    assert_eq!(v["recycle_failures"], 0);
    assert_eq!(v["last_error"]["message"], "boom");
    assert!(v["last_error"]["time"].is_string());
    assert_eq!(v["default_model"], "base");
}

/// Status from a server whose registry is built from `cfg`, as the daemon builds it.
async fn status_with_registry(tag: &str, cfg: Config) -> serde_json::Value {
    let vocab = VocabularyStore::new(&Default::default());
    let mut state = test_state(tag, cfg.clone(), Arc::new(Fake), vocab);
    state.registry = Arc::new(Registry::from_config(&cfg));
    let req = Request::get("/hark/v1/status").body(Body::empty()).unwrap();
    let (s, v, _) = call(router(state), req).await;
    assert_eq!(s, StatusCode::OK);
    v
}

#[tokio::test]
async fn status_default_model_follows_the_whisper_1_alias() {
    let v = status_with_registry("dm-default", Config::default()).await;
    assert_eq!(v["default_model"], "large-v3-turbo");
    let cfg = Config::from_toml("[aliases]\n\"whisper-1\" = \"small\"\n").unwrap();
    let v = status_with_registry("dm-alias", cfg).await;
    assert_eq!(v["default_model"], "small");
    let cfg = Config::from_toml("[aliases]\n\"whisper-1\" = \"silero-v5.1.2\"\n").unwrap();
    let v = status_with_registry("dm-vad", cfg).await;
    assert_eq!(v["default_model"], "large-v3-turbo");
    let cfg = Config::from_toml("[engine]\ndefault_model = \"no-such-model\"\n").unwrap();
    let v = status_with_registry("dm-unknown", cfg).await;
    assert_eq!(v["default_model"], "no-such-model");
}

#[tokio::test]
async fn status_defaults_are_well_formed_and_origin_is_refused() {
    let (_, v, _) = call(
        vocab_app("status2").0,
        Request::get("/hark/v1/status").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(v["device"]["name"], "cpu");
    assert!(v["device"]["index"].is_null());
    assert!(v["models"].as_array().unwrap().is_empty());
    assert!(v["last_error"].is_null());
    let req = Request::get("/hark/v1/status")
        .header("origin", "http://evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app("status3").oneshot(req).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );
}

struct Saturated;
impl Transcriber for Saturated {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        Err(EngineError::Busy {
            retry_after_secs: 7,
        })
    }
}

#[tokio::test]
async fn full_queue_is_429_with_retry_after() {
    let a = router(test_state(
        "429",
        Config::default(),
        Arc::new(Saturated),
        VocabularyStore::new(&Default::default()),
    ));
    let resp = a
        .oneshot(multipart(&[
            ("file", &wav(16000, 32000)),
            ("model", b"whisper-1"),
        ]))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(resp.headers()[header::RETRY_AFTER], "7");
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_envelope(&v, "rate_limit_exceeded");
}

/// Holds a fake call open: it reports on `started`, then blocks until the test drops the release sender.
struct Hold {
    started: tokio::sync::mpsc::UnboundedSender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

impl Hold {
    fn new() -> (
        Hold,
        tokio::sync::mpsc::UnboundedReceiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (started, started_rx) = tokio::sync::mpsc::unbounded_channel();
        let (release_tx, release) = std::sync::mpsc::channel();
        (Hold { started, release }, started_rx, release_tx)
    }

    fn wait(&self) {
        let _ = self.started.send(());
        let _ = self.release.recv_timeout(Duration::from_secs(20));
    }
}

struct CountBackend {
    runs: Arc<std::sync::atomic::AtomicUsize>,
    hold: Arc<std::sync::Mutex<Option<Hold>>>,
}

impl crate::scheduler::Backend for CountBackend {
    fn load(
        &self,
        _m: &ModelRef,
        states: usize,
    ) -> Result<crate::scheduler::LoadReport, EngineError> {
        Ok(crate::scheduler::LoadReport {
            load_ms: 1,
            states,
            vram_per_state_mib: None,
            fell_back: None,
        })
    }
    fn unload(&self) {}
    fn run(
        &self,
        _state: usize,
        _task: &crate::scheduler::ChunkTask,
        abort: &AtomicBool,
    ) -> Result<crate::scheduler::ChunkOut, crate::scheduler::ChunkFailure> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        if let Some(hold) = &*self.hold.lock().unwrap() {
            hold.wait();
        }
        if abort.load(Ordering::SeqCst) {
            return Err(crate::scheduler::ChunkFailure::Aborted);
        }
        Ok(crate::scheduler::ChunkOut::default())
    }
}

#[tokio::test]
async fn a_dropped_connection_stops_the_remaining_chunks() {
    use crate::engine::WhisperEngine;
    use crate::scheduler::SchedulerConfig;
    let runs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hold = Arc::new(std::sync::Mutex::new(None));
    let engine = Arc::new(WhisperEngine::with_backend(
        CountBackend {
            runs: runs.clone(),
            hold: hold.clone(),
        },
        SchedulerConfig {
            states: 1,
            max_interactive_waiting: 4,
        },
    ));
    let app = router(test_state(
        "cancel",
        Config::default(),
        engine.clone(),
        VocabularyStore::new(&Default::default()),
    ));
    let body = wav(16000, 16000 * 400);
    let make = || multipart(&[("file", &body), ("model", b"whisper-1")]);

    let resp = app.clone().oneshot(make()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let full = runs.swap(0, Ordering::SeqCst);
    assert!(full >= 3, "the clip must take several chunks, got {full}");

    let (held, mut started, release) = Hold::new();
    *hold.lock().unwrap() = Some(held);
    let mut request = Box::pin(app.oneshot(make()));
    tokio::select! {
        r = &mut request => panic!("answered during the first chunk: {:?}", r.map(|r| r.status())),
        s = tokio::time::timeout(Duration::from_secs(20), started.recv()) => {
            s.expect("the first chunk started").unwrap();
        }
    }
    drop(request);
    drop(release);
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        let s = engine.status();
        if (s.queues.interactive, s.queues.batch) == (0, 0)
            && s.running.iter().all(|r| r.status == "idle")
        {
            break;
        }
        assert!(Instant::now() < end, "still busy: {:?}", s.running);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        runs.load(Ordering::SeqCst),
        1,
        "chunks kept running after the disconnect, {full} make a full run"
    );
}

struct JobsApp {
    app: Router,
    state: AppState,
    root: std::path::PathBuf,
}

/// App with the job runner started; the path root is a fresh temp dir holding `a.wav` (3 s).
fn jobs_app(tag: &str, run: bool) -> JobsApp {
    jobs_app_with(tag, Config::default(), run)
}

fn jobs_app_with(tag: &str, mut cfg: Config, run: bool) -> JobsApp {
    let root = std::env::temp_dir().join(format!("hark-jobs-http-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a.wav"), wav(16000, 48000)).unwrap();
    cfg.jobs.path_roots = vec![root.display().to_string()];
    let state = test_state(
        &format!("jobs-{tag}"),
        cfg,
        Arc::new(Fake),
        VocabularyStore::new(&Default::default()),
    );
    if run {
        state.jobs.start();
    }
    JobsApp {
        app: router(state.clone()),
        state,
        root,
    }
}

fn json_post(uri: &str, body: serde_json::Value) -> Request<Body> {
    Request::post(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn get(uri: &str) -> Request<Body> {
    Request::get(uri).body(Body::empty()).unwrap()
}

async fn wait_job(app: &Router, id: &str, want: &str) -> serde_json::Value {
    for _ in 0..1000 {
        let (_, v, _) = call(app.clone(), get(&format!("/hark/v1/jobs/{id}"))).await;
        if v["status"] == want {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("job {id} never reached {want}");
}

#[tokio::test]
async fn json_submit_returns_202_and_the_job_finishes_with_every_format() {
    let j = jobs_app("formats", true);
    let path = j.root.join("a.wav").display().to_string();
    let (s, v, _) = call(
        j.app.clone(),
        json_post(
            "/hark/v1/jobs",
            json!({"path": path, "model": "whisper-1", "x_vocabulary": "none"}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    let id = v["id"].as_str().unwrap().to_string();
    assert!(crate::jobs::valid_job_id(&id), "{id}");
    assert_eq!(v["model"], "base");
    assert!(v["created_at"].as_str().unwrap().ends_with('Z'));
    assert!(v["finished_at"].is_null());
    let done = wait_job(&j.app, &id, "succeeded").await;
    assert_eq!(done["progress"], 1.0);
    assert_eq!(done["audio_seconds"], 3.0);
    assert!(done["finished_at"].is_string());
    assert!(done["error"].is_null());

    let r = |q: &str| get(&format!("/hark/v1/jobs/{id}/result{q}"));
    let (s, v, _) = call(j.app.clone(), r("")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["text"], "hello world");
    assert_eq!(v["usage"]["seconds"], 3.0);
    let (_, _, body) = call(j.app.clone(), r("?response_format=text")).await;
    assert_eq!(body, "hello world");
    let (_, _, body) = call(j.app.clone(), r("?response_format=srt")).await;
    assert_eq!(body, "1\n00:00:00,000 --> 00:00:01,500\nhello world\n\n");
    let (_, _, body) = call(j.app.clone(), r("?response_format=vtt")).await;
    assert_eq!(
        body,
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nhello world\n\n"
    );
    let (_, v, _) = call(j.app.clone(), r("?response_format=verbose_json")).await;
    assert_eq!(v["task"], "transcribe");
    assert_eq!(v["language"], "english");
    assert_eq!(v["duration"], 3.0);
    assert_eq!(v["segments"][0]["text"], " hello world");
    assert!(v.get("words").is_none());
    let (_, v, _) = call(
        j.app.clone(),
        r("?response_format=verbose_json&timestamp_granularities%5B%5D=word"),
    )
    .await;
    assert_eq!(v["words"][1]["word"], "world");
    assert!(v.get("segments").is_none());
    let (s, v, _) = call(
        j.app.clone(),
        r("?response_format=json&timestamp_granularities[]=word"),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "invalid_value");
    let (s, v, _) = call(j.app.clone(), r("?response_format=xml")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "invalid_value");
    j.state.jobs.stop();
}

#[tokio::test]
async fn corrections_are_snapshotted_at_submit_and_shown_in_every_job_format() {
    let cfg = Config::from_toml("[corrections]\n\"World\" = \"OKAPI\"\n").unwrap();
    let j = jobs_app_with("fixes", cfg, true);
    let path = j.root.join("a.wav").display().to_string();
    let (s, v, _) = call(
        j.app.clone(),
        json_post(
            "/hark/v1/jobs",
            json!({"path": path, "model": "whisper-1", "x_vocabulary": "none"}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    let id = v["id"].as_str().unwrap().to_string();
    assert_eq!(
        j.state.jobs.get(&id).unwrap().options.corrections,
        [("World".to_string(), "OKAPI".to_string())]
    );
    wait_job(&j.app, &id, "succeeded").await;
    let r = |q: &str| get(&format!("/hark/v1/jobs/{id}/result{q}"));
    let (_, v, _) = call(j.app.clone(), r("")).await;
    assert_eq!(v["text"], "hello OKAPI");
    let (_, _, body) = call(j.app.clone(), r("?response_format=text")).await;
    assert_eq!(body, "hello OKAPI");
    let (_, _, body) = call(j.app.clone(), r("?response_format=srt")).await;
    assert_eq!(body, "1\n00:00:00,000 --> 00:00:01,500\nhello OKAPI\n\n");
    let (_, _, body) = call(j.app.clone(), r("?response_format=vtt")).await;
    assert_eq!(
        body,
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nhello OKAPI\n\n"
    );
    let q = "?response_format=verbose_json&timestamp_granularities[]=word&timestamp_granularities[]=segment";
    let (_, v, _) = call(j.app.clone(), r(q)).await;
    assert_eq!(v["segments"][0]["text"], " hello OKAPI");
    assert_eq!(v["words"][1]["word"], "OKAPI");
    j.state.jobs.stop();
}

#[tokio::test]
async fn multipart_submit_stages_an_upload_and_validates_like_transcriptions() {
    let j = jobs_app("upload", true);
    let mut req = multipart(&[("file", &wav(16000, 32000)), ("model", b"whisper-1")]);
    *req.uri_mut() = "/hark/v1/jobs".parse().unwrap();
    let (s, v, _) = call(j.app.clone(), req).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    let id = v["id"].as_str().unwrap().to_string();
    wait_job(&j.app, &id, "succeeded").await;

    for (fields, code) in [
        (
            vec![("model", &b"whisper-1"[..])],
            "missing_required_parameter",
        ),
        (vec![("file", &b"x"[..])], "missing_required_parameter"),
        (vec![("file", b"x"), ("model", b"nope")], "model_not_found"),
        (
            vec![
                ("file", b"x"),
                ("model", b"whisper-1"),
                ("language", b"klingon"),
            ],
            "invalid_value",
        ),
        (
            vec![
                ("file", b"x"),
                ("model", b"whisper-1"),
                ("x_vocabulary", b"nope"),
            ],
            "invalid_value",
        ),
    ] {
        let mut req = multipart(&fields);
        *req.uri_mut() = "/hark/v1/jobs".parse().unwrap();
        let (s, v, _) = call(j.app.clone(), req).await;
        assert!(s.is_client_error(), "{code}: {s}");
        assert_envelope(&v, code);
    }
    let (s, v, _) = call(
        j.app.clone(),
        Request::post("/hark/v1/jobs")
            .header("content-type", "text/plain")
            .body(Body::from("x"))
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_envelope(&v, "unsupported_media_type");
    let (s, _, _) = call(
        j.app.clone(),
        json_post("/hark/v1/jobs", json!({"model": "whisper-1"})),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    j.state.jobs.stop();
}

#[tokio::test]
async fn multipart_job_keywords_are_validated_and_stored_in_the_job_options() {
    let j = jobs_app("kw-upload", false);
    let f = wav(16000, 32000);
    let submit = |fields: Vec<(&str, &[u8])>| {
        let mut req = multipart(&fields);
        *req.uri_mut() = "/hark/v1/jobs".parse().unwrap();
        call(j.app.clone(), req)
    };
    let (s, v, _) = submit(vec![
        ("file", &f),
        ("model", b"whisper-1"),
        ("keywords[]", b" Ghidra "),
        ("keywords[]", b"ghidra"),
        ("keywords[]", b"Zstandard"),
    ])
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    let rec = j.state.jobs.get(v["id"].as_str().unwrap()).unwrap();
    assert_eq!(rec.options.keywords, ["Ghidra", "Zstandard"]);
    assert!(!v.to_string().contains("Ghidra"), "{v}");

    let (s, v, _) = submit(vec![
        ("file", &f),
        ("model", b"whisper-1"),
        ("keywords[]", b"a>b"),
    ])
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "invalid_value");
    assert_eq!(v["error"]["param"], "keywords");
}

#[tokio::test]
async fn json_job_keywords_are_validated_and_stored_in_the_job_options() {
    let j = jobs_app("kw-json", false);
    let path = j.root.join("a.wav").display().to_string();
    let (s, v, _) = call(
        j.app.clone(),
        json_post(
            "/hark/v1/jobs",
            json!({"path": path, "model": "whisper-1", "keywords": ["Ghidra", "Zstandard"]}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    let rec = j.state.jobs.get(v["id"].as_str().unwrap()).unwrap();
    assert_eq!(rec.options.keywords, ["Ghidra", "Zstandard"]);

    let many: Vec<String> = (0..101).map(|i| format!("term{i}")).collect();
    let (s, v, _) = call(
        j.app.clone(),
        json_post(
            "/hark/v1/jobs",
            json!({"path": path, "model": "whisper-1", "keywords": many}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "too_many_keywords");
    assert_eq!(v["error"]["param"], "keywords");

    let (s, v, _) = call(
        j.app.clone(),
        json_post(
            "/hark/v1/jobs",
            json!({"path": path, "model": "whisper-1", "keywords": ["ok", "a<b"]}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "invalid_value");
    assert_eq!(v["error"]["param"], "keywords");
}

#[cfg(unix)]
#[tokio::test]
async fn paths_outside_the_roots_and_symlinks_out_are_403() {
    let j = jobs_app("paths", false);
    let outside =
        std::env::temp_dir().join(format!("hark-jobs-outside-{}.wav", std::process::id()));
    std::fs::write(&outside, wav(16000, 16000)).unwrap();
    let link = j.root.join("link.wav");
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&outside, &link).unwrap();
    for p in [
        outside.display().to_string(),
        link.display().to_string(),
        format!(
            "{}/../{}",
            j.root.display(),
            outside.file_name().unwrap().to_string_lossy()
        ),
        j.root.display().to_string(),
        j.root.join("missing.wav").display().to_string(),
        "a.wav".into(),
    ] {
        let (s, v, _) = call(
            j.app.clone(),
            json_post("/hark/v1/jobs", json!({"path": p, "model": "whisper-1"})),
        )
        .await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{p}");
        assert_envelope(&v, "path_not_allowed");
    }
    let (_, v, _) = call(j.app.clone(), get("/hark/v1/jobs")).await;
    assert!(
        v["data"].as_array().unwrap().is_empty(),
        "a refused path created a job"
    );
    let _ = std::fs::remove_file(&outside);
}

#[tokio::test]
async fn list_filters_by_status_newest_first_and_validates() {
    let j = jobs_app("list", false);
    let path = j.root.join("a.wav").display().to_string();
    let mut ids = Vec::new();
    for _ in 0..3 {
        let (s, v, _) = call(
            j.app.clone(),
            json_post("/hark/v1/jobs", json!({"path": path, "model": "whisper-1"})),
        )
        .await;
        assert_eq!(s, StatusCode::ACCEPTED);
        ids.push(v["id"].as_str().unwrap().to_string());
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let list = |q: &'static str| {
        let app = j.app.clone();
        async move { call(app, get(&format!("/hark/v1/jobs{q}"))).await }
    };
    let (s, v, _) = list("").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["object"], "list");
    let got: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["id"].as_str().unwrap())
        .collect();
    let want: Vec<&str> = ids.iter().rev().map(String::as_str).collect();
    assert_eq!(got, want, "newest first");
    let (_, v, _) = list("?status=queued&limit=2").await;
    assert_eq!(v["data"].as_array().unwrap().len(), 2);
    assert_eq!(v["data"][0]["id"], ids[2].as_str());
    let (_, v, _) = list("?status=succeeded").await;
    assert!(v["data"].as_array().unwrap().is_empty());
    for bad in [
        "?status=done",
        "?status=",
        "?limit=0",
        "?limit=1001",
        "?limit=x",
    ] {
        let (s, v, _) = list(bad).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}");
        assert_envelope(&v, "invalid_value");
    }
    let (_, v, _) = call(j.app.clone(), get("/hark/v1/status")).await;
    assert_eq!(v["jobs"]["queued"], 3);
    assert_eq!(v["jobs"]["running"], 0);
}

#[tokio::test]
async fn unknown_ids_unfinished_results_and_delete_behave() {
    let j = jobs_app("misc", false);
    for uri in [
        "/hark/v1/jobs/job_aaaaaaaaaaaaaaaa",
        "/hark/v1/jobs/job_aaaaaaaaaaaaaaaa/result",
        "/hark/v1/jobs/..%2F..%2Fetc",
        "/hark/v1/jobs/nope/result",
    ] {
        let (s, v, _) = call(j.app.clone(), get(uri)).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{uri}");
        assert_envelope(&v, "job_not_found");
    }
    let (s, v, _) = call(
        j.app.clone(),
        Request::delete("/hark/v1/jobs/job_aaaaaaaaaaaaaaaa")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_envelope(&v, "job_not_found");

    let path = j.root.join("a.wav").display().to_string();
    let (_, v, _) = call(
        j.app.clone(),
        json_post("/hark/v1/jobs", json!({"path": path, "model": "whisper-1"})),
    )
    .await;
    let id = v["id"].as_str().unwrap().to_string();
    let (s, v, _) = call(j.app.clone(), get(&format!("/hark/v1/jobs/{id}/result"))).await;
    assert_eq!(s, StatusCode::CONFLICT);
    assert_envelope(&v, "job_not_finished");
    let del = || {
        Request::delete(format!("/hark/v1/jobs/{id}"))
            .body(Body::empty())
            .unwrap()
    };
    let (s, v, _) = call(j.app.clone(), del()).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["status"], "cancelled");
    let (s, v, _) = call(j.app.clone(), get(&format!("/hark/v1/jobs/{id}/result"))).await;
    assert_eq!(s, StatusCode::CONFLICT);
    assert_envelope(&v, "job_cancelled");
    let (s, v, _) = call(j.app.clone(), del()).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v, json!({"id": id, "deleted": true}));
    let (s, _, _) = call(j.app.clone(), get(&format!("/hark/v1/jobs/{id}"))).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_failed_job_reports_job_failed_and_origin_is_refused() {
    crate::require::ffmpeg();
    let j = jobs_app("failed", true);
    std::fs::write(j.root.join("junk.bin"), b"not audio at all").unwrap();
    let path = j.root.join("junk.bin").display().to_string();
    let (_, v, _) = call(
        j.app.clone(),
        json_post("/hark/v1/jobs", json!({"path": path, "model": "whisper-1"})),
    )
    .await;
    let id = v["id"].as_str().unwrap().to_string();
    let done = wait_job(&j.app, &id, "failed").await;
    assert!(done["error"].as_str().unwrap().contains("could not decode"));
    let (s, v, _) = call(j.app.clone(), get(&format!("/hark/v1/jobs/{id}/result"))).await;
    assert_eq!(s, StatusCode::CONFLICT);
    assert_envelope(&v, "job_failed");
    let req = Request::get("/hark/v1/jobs")
        .header("origin", "http://evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        j.app.clone().oneshot(req).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );
    j.state.jobs.stop();
}

fn key_file(tag: &str, mode: u32) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("hark-server-key-{}-{tag}", std::process::id()));
    std::fs::write(&p, "test-key-0123456789\n").unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
    #[cfg(not(unix))]
    let _ = mode;
    p
}

fn keyed_app(tag: &str) -> Router {
    let mut cfg = Config::default();
    cfg.server.api_key_file = key_file(tag, 0o600).display().to_string();
    app_with(tag, cfg)
}

const ROUTES: &[(&str, &str)] = &[
    ("GET", "/v1/models"),
    ("GET", "/v1/models/base"),
    ("POST", "/v1/audio/transcriptions"),
    ("GET", "/hark/v1/status"),
    ("GET", "/hark/v1/models"),
    ("POST", "/hark/v1/models/pull"),
    ("POST", "/hark/v1/models/base/load"),
    ("POST", "/hark/v1/models/base/unload"),
    ("DELETE", "/hark/v1/models/base"),
    ("GET", "/hark/v1/jobs"),
    ("POST", "/hark/v1/jobs"),
    ("GET", "/hark/v1/jobs/job_x"),
    ("DELETE", "/hark/v1/jobs/job_x"),
    ("GET", "/hark/v1/jobs/job_x/result"),
    ("GET", "/no/such/route"),
];

fn request(method: &str, path: &str, auth: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(path);
    if let Some(a) = auth {
        b = b.header("authorization", a);
    }
    b.body(Body::empty()).unwrap()
}

#[tokio::test]
async fn with_a_key_every_route_but_health_needs_the_bearer_token() {
    let app = keyed_app("auth");
    for (method, path) in ROUTES {
        for bad in [
            None,
            Some("Bearer wrong-key"),
            Some("Basic test-key-0123456789"),
            Some("test-key-0123456789"),
        ] {
            let (status, v, _) = call(app.clone(), request(method, path, bad)).await;
            assert_eq!(
                status,
                StatusCode::UNAUTHORIZED,
                "{method} {path} with {bad:?}"
            );
            assert_envelope(&v, "invalid_api_key");
        }
        let (status, _, _) = call(
            app.clone(),
            request(method, path, Some("Bearer test-key-0123456789")),
        )
        .await;
        assert_ne!(
            status,
            StatusCode::UNAUTHORIZED,
            "{method} {path} with the key"
        );
        assert_ne!(status, StatusCode::FORBIDDEN, "{method} {path}");
    }
    let (status, v, _) = call(app.clone(), request("GET", "/health", None)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["status"], "ok");
    let req = Request::get("/health")
        .header("origin", "http://evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        call(app, req).await.0,
        StatusCode::FORBIDDEN,
        "Origin beats /health"
    );
}

#[tokio::test]
async fn the_401_carries_a_challenge_and_no_cors_headers() {
    let resp = keyed_app("challenge")
        .oneshot(request("GET", "/v1/models", None))
        .await
        .unwrap();
    assert_eq!(resp.headers()[header::WWW_AUTHENTICATE], "Bearer");
    assert!(
        resp.headers()
            .keys()
            .all(|k| !k.as_str().starts_with("access-control"))
    );
}

#[tokio::test]
async fn an_unreadable_key_file_fails_closed() {
    let mut cfg = Config::default();
    cfg.server.api_key_file = key_file("loose", 0o644).display().to_string();
    let app = app_with("loose", cfg);
    let (status, _, _) = call(
        app.clone(),
        request("GET", "/v1/models", Some("Bearer test-key-0123456789")),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        call(app, request("GET", "/health", None)).await.0,
        StatusCode::OK
    );
}

#[tokio::test]
async fn without_a_key_routes_are_open() {
    let (status, _, _) = call(app("nokey"), request("GET", "/v1/models", None)).await;
    assert_eq!(status, StatusCode::OK);
}

struct DegradedEngine;
impl Transcriber for DegradedEngine {
    fn status(&self) -> StatusReport {
        StatusReport {
            degraded: true,
            device: DeviceStatus {
                name: "cpu".into(),
                index: None,
                fell_back_from: Some("Test GPU".into()),
            },
            ..StatusReport::default()
        }
    }
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        Ok(Transcription::default())
    }
}

#[tokio::test]
async fn health_says_degraded_once_the_engine_is() {
    let app = router(test_state(
        "degraded",
        Config::default(),
        Arc::new(DegradedEngine),
        VocabularyStore::new(&Default::default()),
    ));
    let (status, v, _) = call(app.clone(), request("GET", "/health", None)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["status"], "degraded");
    assert!(v["version"].is_string());
    let (_, s, _) = call(app, request("GET", "/hark/v1/status", None)).await;
    assert_eq!(s["degraded"], true);
    assert_eq!(s["device"]["name"], "cpu");
    assert_eq!(s["device"]["fell_back_from"], "Test GPU");
}

#[derive(Default)]
struct Recording {
    calls: std::sync::Mutex<Vec<String>>,
    /// While set, an unload is held open, and with it the delete that asked for it.
    unload_hold: std::sync::Mutex<Option<Hold>>,
}
impl Transcriber for Recording {
    fn load_model(&self, m: &ModelRef) -> Result<(), EngineError> {
        self.calls.lock().unwrap().push(format!("load {}", m.id));
        Ok(())
    }
    fn unload_model(&self, id: &str) -> Result<bool, EngineError> {
        self.calls.lock().unwrap().push(format!("unload {id}"));
        if let Some(hold) = &*self.unload_hold.lock().unwrap() {
            hold.wait();
        }
        Ok(true)
    }
    fn set_deleting(&self, id: &str, on: bool) {
        self.calls
            .lock()
            .unwrap()
            .push(format!("deleting {id} {on}"));
    }
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        Ok(Transcription::default())
    }
}

/// Own models dir holding `base`; extra dir holding `small`.
fn admin_app(
    tag: &str,
) -> (
    Router,
    Arc<Recording>,
    std::path::PathBuf,
    std::path::PathBuf,
) {
    let root = std::env::temp_dir().join(format!("hark-admin-test-{}-{tag}", std::process::id()));
    let own = root.join("own");
    let extra = root.join("extra");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::create_dir_all(&extra).unwrap();
    std::fs::write(own.join("ggml-base.bin"), b"fake").unwrap();
    std::fs::write(extra.join("ggml-small.bin"), b"fake").unwrap();
    let mut cfg = Config::default();
    cfg.jobs.dir = root.join("jobs").display().to_string();
    let registry = Arc::new(Registry::new(
        vec![own.clone(), extra.clone()],
        [("whisper-1".to_string(), "base".to_string())].into(),
    ));
    let engine = Arc::new(Recording::default());
    let cfg = Arc::new(cfg);
    let state = AppState::new(
        cfg.clone(),
        registry.clone(),
        engine.clone(),
        Arc::new(VocabularyStore::new(&Default::default())),
        JobManager::open(cfg, registry, engine.clone()).unwrap(),
    );
    (router(state), engine, own, extra)
}

fn raw_json_post(path: &str, body: &str) -> Request<Body> {
    Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

#[tokio::test]
async fn load_and_unload_go_to_the_engine_and_check_the_model_id() {
    let (app, engine, _, _) = admin_app("loadunload");
    let (st, v, _) = call(
        app.clone(),
        request("POST", "/hark/v1/models/base/load", None),
    )
    .await;
    assert_eq!((st, &v["loaded"]), (StatusCode::OK, &json!(true)));
    let (st, v, _) = call(
        app.clone(),
        request("POST", "/hark/v1/models/whisper-1/unload", None),
    )
    .await;
    assert_eq!((st, &v["unloaded"]), (StatusCode::OK, &json!(true)));
    assert_eq!(
        *engine.calls.lock().unwrap(),
        vec!["load base", "unload base"]
    );
    let (st, v, _) = call(
        app.clone(),
        request("POST", "/hark/v1/models/tiny/load", None),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND, "not installed: {v}");
    assert_envelope(&v, "model_not_found");
    for bad in ["..%2Fetc%2Fpasswd", "nope", "%2Fetc%2Fpasswd", "base%00"] {
        let (st, v, _) = call(
            app.clone(),
            request("POST", &format!("/hark/v1/models/{bad}/load"), None),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{bad}");
        assert_envelope(&v, "model_not_found");
    }
    assert_eq!(
        engine.calls.lock().unwrap().len(),
        2,
        "bad ids never reach the engine"
    );
}

#[tokio::test]
async fn delete_unloads_first_and_removes_only_from_models_dir() {
    let (app, engine, own, extra) = admin_app("delete");
    let (st, v, _) = call(app.clone(), request("DELETE", "/hark/v1/models/base", None)).await;
    assert_eq!((st, &v["deleted"]), (StatusCode::OK, &json!(true)));
    assert!(!own.join("ggml-base.bin").exists());
    assert_eq!(
        *engine.calls.lock().unwrap(),
        vec!["deleting base true", "unload base", "deleting base false"],
        "marked as deleting, unloaded, then removed"
    );
    let (st, v, _) = call(
        app.clone(),
        request("DELETE", "/hark/v1/models/small", None),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT, "{v}");
    assert_envelope(&v, "model_read_only");
    assert!(extra.join("ggml-small.bin").exists());
    assert_eq!(
        engine.calls.lock().unwrap().len(),
        3,
        "an extra-dir model is not unloaded"
    );
    let (st, v, _) = call(app.clone(), request("DELETE", "/hark/v1/models/base", None)).await;
    assert_eq!(st, StatusCode::NOT_FOUND, "{v}");
    for bad in ["nope", "..%2F..%2Fx", "whisper-1"] {
        let (st, _, _) = call(
            app.clone(),
            request("DELETE", &format!("/hark/v1/models/{bad}"), None),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{bad}");
    }
}

#[tokio::test]
async fn a_load_during_a_delete_waits_and_then_finds_the_model_gone() {
    let (app, engine, own, _) = admin_app("delete-race");
    let (held, mut started, release) = Hold::new();
    *engine.unload_hold.lock().unwrap() = Some(held);
    let deleting = tokio::spawn({
        let app = app.clone();
        async move { call(app, request("DELETE", "/hark/v1/models/base", None)).await }
    });
    tokio::time::timeout(Duration::from_secs(20), started.recv())
        .await
        .expect("the delete reached the unload")
        .unwrap();
    let mut load = std::pin::pin!(call(
        app.clone(),
        request("POST", "/hark/v1/models/base/load", None),
    ));
    // One poll takes the load as far as it can get while the delete is held.
    let early = std::future::poll_fn(|cx| std::task::Poll::Ready(load.as_mut().poll(cx))).await;
    assert!(early.is_pending(), "the load answered during the delete");
    drop(release);
    assert_eq!(deleting.await.unwrap().0, StatusCode::OK);
    let (st, v, _) = load.await;
    assert_eq!(st, StatusCode::NOT_FOUND, "{v}");
    assert!(!own.join("ggml-base.bin").exists());
    assert_eq!(
        *engine.calls.lock().unwrap(),
        vec!["deleting base true", "unload base", "deleting base false"],
        "the model was never loaded again"
    );
}

#[tokio::test]
async fn pull_validates_the_body_and_skips_installed_models() {
    let (app, _, _, _) = admin_app("pull");
    for body in [
        "",
        "not json",
        "{}",
        "{\"id\": 5}",
        "{\"id\": \"x\"}",
        "{\"id\": \"../base\"}",
        "[]",
    ] {
        let (st, v, _) = call(app.clone(), raw_json_post("/hark/v1/models/pull", body)).await;
        assert!(
            st == StatusCode::BAD_REQUEST || st == StatusCode::NOT_FOUND,
            "{body}: {st}"
        );
        assert!(v["error"]["message"].is_string(), "{body}: {v}");
    }
    let (st, v, _) = call(
        app.clone(),
        raw_json_post("/hark/v1/models/pull", "{\"id\": \"base\"}"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "already_installed");
    assert_eq!(v["downloaded"], false);
    let (st, v, _) = call(
        app.clone(),
        raw_json_post("/hark/v1/models/pull", "{\"id\": \"small\"}"),
    )
    .await;
    assert_eq!(
        (st, &v["status"]),
        (StatusCode::OK, &json!("already_installed")),
        "extra dir counts"
    );
    let (st, v, _) = call(
        app.clone(),
        raw_json_post("/hark/v1/models/pull", "{\"id\": \"whisper-1\"}"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(
        (&v["id"], &v["status"]),
        (&json!("base"), &json!("already_installed")),
        "alias resolves"
    );
    let big = format!("{{\"id\": \"{}\"}}", "a".repeat(100_000));
    let (st, _, _) = call(app.clone(), raw_json_post("/hark/v1/models/pull", &big)).await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn the_catalog_lists_install_location_and_state() {
    let (app, _, _, _) = admin_app("catalog");
    let (st, v, _) = call(app, request("GET", "/hark/v1/models", None)).await;
    assert_eq!(st, StatusCode::OK);
    let data = v["data"].as_array().unwrap();
    let find = |id: &str| data.iter().find(|m| m["id"] == id).unwrap();
    assert_eq!(find("base")["location"], "models_dir");
    assert_eq!(find("small")["location"], "extra_dir");
    assert!(find("tiny")["location"].is_null());
    assert_eq!(find("tiny")["installed"], false);
    assert!(data.len() >= 29);
}

#[tokio::test]
async fn too_many_form_fields_and_long_model_ids_are_refused() {
    let mut owned: Vec<(String, Vec<u8>)> = vec![("model".into(), b"base".to_vec())];
    for i in 0..70 {
        owned.push((format!("extra{i}"), b"x".to_vec()));
    }
    let fields: Vec<(&str, &[u8])> = owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    let (st, v, _) = call(app("fields"), multipart(&fields)).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "too_many_fields");
    let w = wav(16_000, 16_000);
    let long = "m".repeat(200);
    let (st, v, _) = call(
        app("longmodel"),
        multipart(&[("file", &w), ("model", long.as_bytes())]),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_envelope(&v, "model_not_found");
    let (st, v, _) = call(
        app("manygran"),
        multipart(&[
            ("file", &w),
            ("model", b"base"),
            ("response_format", b"verbose_json"),
            ("timestamp_granularities[]", b"word"),
            ("timestamp_granularities[]", b"word"),
            ("timestamp_granularities[]", b"word"),
            ("timestamp_granularities[]", b"word"),
            ("timestamp_granularities[]", b"word"),
            ("timestamp_granularities[]", b"word"),
            ("timestamp_granularities[]", b"word"),
            ("timestamp_granularities[]", b"word"),
            ("timestamp_granularities[]", b"word"),
        ]),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_envelope(&v, "invalid_value");
}

fn with_host(host: &str, path: &str) -> Request<Body> {
    Request::get(path)
        .header("host", host)
        .body(Body::empty())
        .unwrap()
}

#[tokio::test]
async fn the_host_header_must_be_a_loopback_name_on_the_listen_port() {
    let app = app("hosts");
    for host in [
        "127.0.0.1:8797",
        "localhost:8797",
        "[::1]:8797",
        "LocalHost:8797",
    ] {
        for path in ["/health", "/hark/v1/jobs", "/hark/v1/status", "/v1/models"] {
            let (s, v, _) = call(app.clone(), with_host(host, path)).await;
            assert_eq!(s, StatusCode::OK, "{host} {path}: {v}");
        }
    }
    for host in [
        "evil.example:8797",
        "evil.example",
        "127.0.0.1",
        "localhost",
        "127.0.0.1:9999",
        "127.0.0.1.evil.example:8797",
        "localhost:8797.evil.example",
        "",
    ] {
        for path in [
            "/health",
            "/hark/v1/jobs",
            "/hark/v1/jobs/job_aaaaaaaaaaaaaaaa/result",
        ] {
            let (s, v, _) = call(app.clone(), with_host(host, path)).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{host:?} {path}");
            assert_envelope(&v, "host_forbidden");
        }
    }
}

#[tokio::test]
async fn allowed_hosts_extend_the_list_and_the_host_check_runs_before_auth() {
    let mut cfg = Config::default();
    cfg.server.allowed_hosts = vec!["Hark.Lan:8797".into()];
    let app = app_with("hosts-extra", cfg);
    let (s, _, _) = call(app.clone(), with_host("hark.lan:8797", "/health")).await;
    assert_eq!(s, StatusCode::OK);
    let (s, v, _) = call(app, with_host("other.lan:8797", "/health")).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert_envelope(&v, "host_forbidden");
    let keyed = keyed_app("hosts-auth");
    let (s, v, _) = call(keyed, with_host("evil.example:8797", "/hark/v1/status")).await;
    assert_eq!(s, StatusCode::FORBIDDEN, "403 before 401");
    assert_envelope(&v, "host_forbidden");
}

#[tokio::test]
async fn a_missing_host_is_allowed_only_from_a_loopback_peer() {
    let app = app("hosts-missing");
    let from = |ip: &str| {
        let mut req = request("GET", "/hark/v1/jobs", None);
        let addr: std::net::SocketAddr = format!("{ip}:50000").parse().unwrap();
        req.extensions_mut().insert(ConnectInfo(addr));
        req
    };
    for ip in ["127.0.0.1", "[::1]"] {
        let (s, _, _) = call(app.clone(), from(ip)).await;
        assert_eq!(s, StatusCode::OK, "{ip}");
    }
    for ip in ["192.168.1.5", "10.0.0.2"] {
        let (s, v, _) = call(app.clone(), from(ip)).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{ip}");
        assert_envelope(&v, "host_forbidden");
    }
}

#[tokio::test]
async fn job_uploads_are_staged_inside_the_job_directory_and_capped() {
    let mut cfg = Config::default();
    cfg.jobs.max_queued = 2;
    let j = jobs_app_with("caps", cfg, false);
    let jobs_dir = std::path::PathBuf::from(&j.state.config.jobs.dir);
    let upload = || {
        let mut req = multipart(&[("file", &wav(16000, 32000)), ("model", b"whisper-1")]);
        *req.uri_mut() = "/hark/v1/jobs".parse().unwrap();
        req
    };
    let (s, v, _) = call(j.app.clone(), upload()).await;
    assert_eq!(s, StatusCode::ACCEPTED, "{v}");
    let id = v["id"].as_str().unwrap();
    assert!(
        jobs_dir.join(id).join("upload.bin").is_file(),
        "staged in the job directory on disk"
    );
    let (s, _, _) = call(
        j.app.clone(),
        json_post(
            "/hark/v1/jobs",
            json!({"model": "whisper-1", "path": j.root.join("a.wav")}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED);
    let before = j.state.jobs.list(None, 100).len();
    let resp = j.app.clone().oneshot(upload()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(resp.headers().contains_key("retry-after"));
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(body.contains("queue_full"), "{body}");
    let (s, v, _) = call(
        j.app.clone(),
        json_post(
            "/hark/v1/jobs",
            json!({"model": "whisper-1", "path": j.root.join("a.wav")}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "{v}");
    assert_envelope(&v, "queue_full");
    assert_eq!(j.state.jobs.list(None, 100).len(), before);
    assert_eq!(
        std::fs::read_dir(&jobs_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("job_"))
            .count(),
        before,
        "a refused submit leaves no directory behind"
    );
}

#[tokio::test]
async fn an_upload_that_would_leave_too_little_disk_is_507() {
    let mut cfg = Config::default();
    cfg.jobs.min_free_mb = u64::MAX / (1024 * 1024);
    let j = jobs_app_with("space", cfg, false);
    let mut req = multipart(&[("file", &wav(16000, 32000)), ("model", b"whisper-1")]);
    *req.uri_mut() = "/hark/v1/jobs".parse().unwrap();
    let (s, v, _) = call(j.app.clone(), req).await;
    assert_eq!(s, StatusCode::INSUFFICIENT_STORAGE, "{v}");
    assert_envelope(&v, "insufficient_storage");
    assert!(j.state.jobs.list(None, 100).is_empty());
    let (s, _, _) = call(
        j.app.clone(),
        json_post(
            "/hark/v1/jobs",
            json!({"model": "whisper-1", "path": j.root.join("a.wav")}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "path jobs stage nothing");
}

fn slow_upload_request(rx: tokio::sync::mpsc::Receiver<Bytes>) -> Request<Body> {
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|c| (Ok::<_, std::io::Error>(c), rx))
    });
    Request::post("/v1/audio/transcriptions")
        .header("content-type", "multipart/form-data; boundary=XB")
        .body(Body::from_stream(stream))
        .unwrap()
}

#[tokio::test]
async fn concurrent_upload_bodies_are_capped_with_429_and_retry_after() {
    let mut cfg = Config::default();
    cfg.server.max_concurrent_uploads = 1;
    let state = test_state(
        "uploads",
        cfg,
        Arc::new(Fake),
        VocabularyStore::new(&Default::default()),
    );
    let app = router(state.clone());
    let w = wav(16000, 32000);
    let head = [
        &b"--XB\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n"[..],
        b"--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n",
        &w[..100],
    ]
    .concat();
    let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(4);
    tx.send(Bytes::from(head)).await.unwrap();
    let first = tokio::spawn(app.clone().oneshot(slow_upload_request(rx)));
    let end = Instant::now() + Duration::from_secs(30);
    while state.uploads.available_permits() > 0 {
        assert!(Instant::now() < end, "the first upload took no permit");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let resp = app
        .clone()
        .oneshot(multipart(&[("file", &w), ("model", b"whisper-1")]))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(resp.headers()["retry-after"], "1");
    let rest = [&w[100..], &b"\r\n--XB--\r\n"[..]].concat();
    tx.send(Bytes::from(rest)).await.unwrap();
    drop(tx);
    assert_eq!(first.await.unwrap().unwrap().status(), StatusCode::OK);
    let (s, _, _) = call(app, multipart(&[("file", &w), ("model", b"whisper-1")])).await;
    assert_eq!(s, StatusCode::OK, "the permit is released");
}

struct Breaking(&'static str);
impl Transcriber for Breaking {
    fn transcribe(
        &self,
        _m: &ModelRef,
        _a: &[f32],
        _o: &DecodeOptions,
    ) -> Result<Transcription, EngineError> {
        match self.0 {
            "load" => Err(EngineError::Load(
                "/home/user/.config/models/ggml-base.bin: bad magic".into(),
            )),
            _ => panic!("secret panic text at /home/user/src/engine.rs:42"),
        }
    }
}

#[tokio::test]
async fn engine_failures_reach_clients_without_paths_or_panic_text() {
    for mode in ["load", "panic"] {
        let app = router(test_state(
            &format!("leaks-{mode}"),
            Config::default(),
            Arc::new(Breaking(mode)),
            VocabularyStore::new(&Default::default()),
        ));
        let w = wav(16000, 32000);
        let (s, v, text) = call(app, multipart(&[("file", &w), ("model", b"whisper-1")])).await;
        assert!(s.is_server_error(), "{mode}: {s}");
        assert!(!text.contains("/home"), "{mode}: {text}");
        assert!(!text.contains("secret"), "{mode}: {text}");
        assert!(!text.contains("bad magic"), "{mode}: {text}");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("req_"), "{mode}: the request id is in {msg}");
        let want = if mode == "load" {
            "model could not be loaded"
        } else {
            "internal error"
        };
        assert!(msg.contains(want), "{mode}: {msg}");
    }
}

/// The default model loads; every other one is refused for GPU memory.
struct NoRoom;
impl crate::scheduler::Backend for NoRoom {
    fn load(
        &self,
        m: &ModelRef,
        states: usize,
    ) -> Result<crate::scheduler::LoadReport, EngineError> {
        if m.id != "base" {
            return Err(EngineError::NoGpuMemory {
                model: m.id.into(),
                need_mib: 4063,
                free_mib: 900,
            });
        }
        Ok(crate::scheduler::LoadReport {
            load_ms: 1,
            states,
            ..Default::default()
        })
    }
    fn unload(&self) {}
    fn run(
        &self,
        _state: usize,
        _task: &crate::scheduler::ChunkTask,
        _abort: &std::sync::atomic::AtomicBool,
    ) -> Result<crate::scheduler::ChunkOut, crate::scheduler::ChunkFailure> {
        Ok(crate::scheduler::ChunkOut::default())
    }
}

#[tokio::test]
async fn a_model_with_no_room_beside_the_default_is_a_503_to_retry() {
    let engine = Arc::new(crate::engine::WhisperEngine::with_backends(
        NoRoom,
        NoRoom,
        "base",
        crate::scheduler::SchedulerConfig {
            states: 1,
            max_interactive_waiting: 4,
        },
    ));
    let app = router(test_state(
        "no-room",
        Config::default(),
        engine,
        VocabularyStore::new(&Default::default()),
    ));
    let small = std::env::temp_dir().join(format!(
        "hark-server-test-{}-no-room/ggml-small.bin",
        std::process::id()
    ));
    std::fs::write(small, b"fake").unwrap();
    let w = wav(16000, 32000);
    let ask = |model: &'static [u8]| multipart(&[("file", &w), ("model", model)]);
    let load = Request::post("/hark/v1/models/small/load")
        .body(Body::empty())
        .unwrap();
    for req in [ask(b"small"), load] {
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(resp.headers()["retry-after"], "30");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            v["error"],
            serde_json::json!({
                "message": "not enough free GPU memory to load small beside the default model: needs about 4063 MiB, 900 MiB free; try again later or use the default model",
                "type": "server_error",
                "param": null,
                "code": "insufficient_gpu_memory",
            })
        );
    }
    let (status, _, text) = call(app, ask(b"base")).await;
    assert_eq!(status, StatusCode::OK, "{text}");
}

#[test]
fn path_like_words_are_stripped_from_error_text() {
    assert_eq!(
        strip_paths("failed at /home/user/x.rs:4 with oops"),
        "failed at <path> with oops"
    );
    assert_eq!(strip_paths("plain text"), "plain text");
    assert_eq!(
        strip_paths(r"failed at C:\Users\bob\x.rs:4 and (D:\tmp) or ..\up with oops"),
        "failed at <path> and <path> or <path> with oops"
    );
}

#[test]
fn a_path_with_spaces_is_stripped_whole() {
    for (text, want) in [
        ("/home/you/My Models/x.gguf: not found", "<path> not found"),
        (
            "cannot load /srv/My Models Backup/x.gguf: bad magic",
            "cannot load <path> bad magic",
        ),
        (
            "cannot load /srv/models/My Model.gguf",
            "cannot load <path>",
        ),
        (
            r"load C:\Program Files (x86)\hark\x.dll failed",
            "load <path> failed",
        ),
        (
            "cannot open \"/srv/My Models\": denied",
            "cannot open <path> denied",
        ),
        (
            "remove '/srv/the model's old files' today",
            "remove <path> today",
        ),
        (
            "copy /srv/a to /srv/My Files/b failed",
            "copy <path> to <path> failed",
        ),
        (
            "open /etc/hosts failed, see the log",
            "open <path> failed, see the log",
        ),
        (
            "/srv/x.gguf is not a model.bin",
            "<path> is not a model.bin",
        ),
    ] {
        assert_eq!(strip_paths(text), want, "{text}");
    }
}
