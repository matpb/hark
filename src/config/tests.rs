use super::*;

#[cfg(target_os = "linux")]
#[test]
fn a_cohere_entry_needs_no_dtw_preset() {
    let mut cfg = Config::default();
    cfg.models
        .word_timestamps
        .insert("cohere-transcribe-2".into(), "dtw".into());
    assert!(cfg.validate().is_ok());
}

#[test]
fn zero_interactive_waiting_is_rejected() {
    let e = Config::from_toml("[server]\nmax_interactive_waiting = 0").unwrap_err();
    assert!(e.to_string().contains("max_interactive_waiting"), "{e}");
    assert!(Config::from_toml("[server]\nmax_interactive_waiting = 1").is_ok());
}

#[cfg(target_os = "linux")]
#[test]
fn example_config_equals_the_defaults() {
    let c = Config::from_toml(include_str!("../../scripts/config.example.toml")).unwrap();
    assert_eq!(c, Config::default());
}

#[test]
fn example_config_sets_no_per_os_key_and_shows_every_diarization_key() {
    let text = include_str!("../../scripts/config.example.toml");
    assert_eq!(Config::from_toml(text).unwrap(), Config::default());
    let set: toml::Table = toml::from_str(text).unwrap();
    let per_os = [
        ("models", "dir"),
        ("models", "extra_dirs"),
        ("jobs", "dir"),
        ("diarization", "helper"),
    ];
    for (table, key) in per_os {
        let value = set.get(table).and_then(|t| t.get(key));
        assert_eq!(value, None, "{table}.{key} must stay commented out");
    }
    let shown = text
        .replace("\n# dir = ", "\ndir = ")
        .replace("\n# extra_dirs = ", "\nextra_dirs = ")
        .replace("\n# helper = ", "\nhelper = ");
    let table: toml::Table = toml::from_str(&shown).unwrap();
    for (name, key) in per_os {
        assert!(table[name].get(key).is_some(), "{name}.{key} is not shown");
    }
    let diarization: Vec<&str> = table["diarization"]
        .as_table()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        diarization,
        [
            "device",
            "enabled",
            "helper",
            "lease_secs",
            "max_audio_secs",
            "max_concurrent",
            "model",
            "voiceprint_model",
        ]
    );
    #[cfg(target_os = "linux")]
    assert_eq!(Config::from_toml(&shown).unwrap(), Config::default());
}

#[test]
fn diarization_is_off_by_default_and_keys_are_optional() {
    let d = Config::from_toml("").unwrap().diarization;
    assert!(!d.enabled);
    assert_eq!(d.model, "nemotron3-diar");
    assert_eq!(d.voiceprint_model, "titanet-large-192");
    assert_eq!((d.device.as_str(), d.lease_secs), ("auto", 30));
    assert_eq!((d.max_concurrent, d.max_audio_secs), (1, 14_400));
    let c = Config::from_toml("[diarization]\nenabled = true\nlease_secs = 5").unwrap();
    assert!(c.diarization.enabled && c.diarization.lease_secs == 5);
    assert!(Config::from_toml("[diarization]\nbogus = 1").is_err());
}

#[cfg(not(windows))]
#[test]
fn default_helper_is_the_unix_path() {
    assert_eq!(
        default_helper(),
        "~/.local/lib/speaker-helper/speaker-helper"
    );
    assert_eq!(DiarizationConfig::default().helper, default_helper());
}

#[cfg(windows)]
#[test]
fn default_helper_is_under_local_appdata_on_windows() {
    let h = default_helper();
    assert!(
        h.ends_with("hark\\speaker-helper\\speaker-helper.exe"),
        "{h}"
    );
}

#[test]
fn a_user_set_helper_is_kept() {
    let c = Config::from_toml("[diarization]\nhelper = \"/opt/h\"").unwrap();
    assert_eq!(c.diarization.helper, "/opt/h");
}

#[test]
fn empty_file_gives_documented_defaults() {
    let c = Config::from_toml("").unwrap();
    assert_eq!(c.server.listen, "127.0.0.1:8797");
    assert!(!c.server.allow_non_loopback);
    assert_eq!(c.server.api_key_file, "");
    assert_eq!(c.server.max_upload_mb, 500);
    assert_eq!(c.server.sync_max_audio_secs, 1800);
    assert_eq!(c.server.max_interactive_waiting, 16);
    assert_eq!(c.server.ffmpeg_timeout_secs, 300);
    assert!(!c.server.log_text);
    assert!(c.server.log_file.is_empty());
    assert_eq!(c.engine.device, Device::Auto);
    assert_eq!(c.engine.default_model, "large-v3-turbo");
    assert!(c.engine.preload);
    assert_eq!(c.engine.states, 2);
    assert_eq!(c.engine.max_loaded_models, 1);
    assert_eq!(c.engine.idle_unload_secs, 900);
    assert!(!c.engine.pin_default_model);
    assert_eq!(c.engine.cpu_threads, 8);
    assert_eq!(c.models.dir, default_models_dir());
    assert_eq!(c.models.extra_dirs, vec![format!("{}/models", wspr_dir())]);
    assert_eq!(c.models.word_timestamps["large-v3-turbo"], "dtw");
    assert!(c.vad.enabled);
    assert_eq!(c.vad.model, "ggml-silero-v5.1.2.bin");
    assert_eq!(c.jobs.dir, default_jobs_dir());
    assert_eq!(c.jobs.path_roots, vec!["~"]);
    assert_eq!(c.jobs.keep_results_days, 7);
    assert_eq!(c.jobs.ffmpeg_timeout_secs, 3600);
    assert_eq!(c, Config::default());
}

#[test]
fn non_loopback_refused_unless_allowed() {
    let err = Config::from_toml("[server]\nlisten = \"0.0.0.0:8797\"").unwrap_err();
    assert!(err.to_string().contains("loopback"), "{err}");
    let ok = Config::from_toml(
        "[server]\nlisten = \"0.0.0.0:8797\"\nallow_non_loopback = true\napi_key_file = \"/k\"",
    );
    assert!(ok.is_ok());
    assert!(Config::from_toml("[server]\nlisten = \"[::1]:9000\"").is_ok());
}

#[test]
fn remote_bind_without_a_key_needs_an_explicit_opt_in() {
    let base = "[server]\nlisten = \"0.0.0.0:8797\"\nallow_non_loopback = true\n";
    let e = Config::from_toml(base).unwrap_err();
    assert!(e.to_string().contains("api_key_file"), "{e}");
    assert!(
        e.to_string().contains("allow_unauthenticated_remote"),
        "{e}"
    );
    assert!(Config::from_toml(&format!("{base}allow_unauthenticated_remote = true")).is_ok());
    assert!(Config::from_toml(&format!("{base}api_key_file = \"/some/key\"")).is_ok());
    let loopback = "[server]\nallow_non_loopback = true\n";
    assert!(Config::from_toml(loopback).is_ok(), "loopback needs no key");
}

#[cfg(unix)]
#[test]
fn models_dir_may_not_be_or_sit_inside_an_extra_dir() {
    let base = std::env::temp_dir().join(format!("hark-cfg-{}", std::process::id()));
    let extra = base.join("extra");
    std::fs::create_dir_all(&extra).unwrap();
    let link = base.join("link");
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&extra, &link).unwrap();
    let cfg = |dir: &Path| {
        format!(
            "[models]\ndir = \"{}\"\nextra_dirs = [\"{}\"]",
            dir.display(),
            extra.display()
        )
    };
    for bad in [
        extra.clone(),
        extra.join("sub"),
        extra.join("a/b"),
        link.clone(),
        link.join("sub"),
        extra.join("../extra"),
    ] {
        let e = Config::from_toml(&cfg(&bad)).unwrap_err();
        assert!(
            e.to_string().contains("extra_dirs"),
            "{}: {e}",
            bad.display()
        );
    }
    assert!(Config::from_toml(&cfg(&base.join("own"))).is_ok());
    assert!(Config::from_toml(&cfg(&base.join("extra2"))).is_ok());
    std::fs::remove_dir_all(base).ok();
}

#[test]
fn new_limits_are_validated_and_defaulted() {
    let c = Config::default();
    assert_eq!(c.server.max_concurrent_uploads, 4);
    assert!(c.server.allowed_hosts.is_empty());
    assert_eq!(c.jobs.min_free_mb, 2048);
    assert_eq!(c.jobs.max_queued, 100);
    assert_eq!(c.engine.gpu_retry_secs, 600);
    assert!(Config::from_toml("[server]\nmax_concurrent_uploads = 0").is_err());
    assert!(Config::from_toml("[jobs]\nmax_queued = 0").is_err());
    assert!(Config::from_toml("[engine]\ngpu_retry_secs = 0").is_ok());
    assert_eq!(c.engine.recycle_after_chunks, 500);
    assert!(Config::from_toml("[engine]\nrecycle_after_chunks = 0").is_ok());
    assert!(Config::from_toml("[engine]\nrecycle_after_chunks = 2000000000").is_err());
}

#[test]
fn clients_dial_loopback_when_the_server_binds_a_wildcard() {
    let addr = |l: &str| {
        Config::from_toml(&format!(
            "[server]\nlisten = \"{l}\"\nallow_non_loopback = true\nallow_unauthenticated_remote = true"
        ))
        .unwrap()
        .client_addr()
    };
    assert_eq!(addr("0.0.0.0:8797"), "127.0.0.1:8797");
    assert_eq!(addr("[::]:9000"), "[::1]:9000");
    assert_eq!(addr("127.0.0.1:8797"), "127.0.0.1:8797");
    assert_eq!(addr("192.168.1.5:8797"), "192.168.1.5:8797");
}

#[test]
fn bad_device_refused() {
    for bad in ["gpu", "gpu:x", "gpu:-1", "cuda", "GPU:0", ""] {
        let toml = format!("[engine]\ndevice = \"{bad}\"");
        assert!(Config::from_toml(&toml).is_err(), "{bad:?} accepted");
    }
    let c = Config::from_toml("[engine]\ndevice = \"gpu:1\"").unwrap();
    assert_eq!(c.engine.device, Device::Gpu(1));
    let c = Config::from_toml("[engine]\ndevice = \"cpu\"").unwrap();
    assert_eq!(c.engine.device, Device::Cpu);
}

#[test]
fn unknown_keys_are_errors() {
    assert!(Config::from_toml("[server]\nlisten_on = \"x\"").is_err());
    assert!(Config::from_toml("[nope]\nx = 1").is_err());
}

#[test]
fn word_timestamp_modes_are_validated() {
    assert!(Config::from_toml("[models.word_timestamps]\n\"small\" = \"heuristic\"").is_ok());
    assert!(Config::from_toml("[models.word_timestamps]\n\"small\" = \"dtw\"").is_ok());
    assert!(Config::from_toml("[models.word_timestamps]\n\"small\" = \"fast\"").is_err());
    assert!(Config::from_toml("[models.word_timestamps]\n\"custom\" = \"dtw\"").is_err());
    assert!(Config::from_toml("[server]\nffmpeg_timeout_secs = 0").is_err());
}

#[test]
fn job_limits_are_validated() {
    assert!(Config::from_toml("[jobs]\nffmpeg_timeout_secs = 0").is_err());
    assert!(Config::from_toml("[jobs]\nkeep_results_days = 0").is_err());
    assert!(Config::from_toml("[jobs]\nkeep_results_days = 1").is_ok());
}

#[test]
fn vocabulary_prompt_defaults_to_sentence_and_rejects_unknown_values() {
    assert_eq!(
        Config::default().engine.vocabulary_prompt,
        PromptStyle::Sentence
    );
    let c = Config::from_toml("[engine]\nvocabulary_prompt = \"list\"").unwrap();
    assert_eq!(c.engine.vocabulary_prompt, PromptStyle::List);
    let c = Config::from_toml("[engine]\nvocabulary_prompt = \"sentence\"").unwrap();
    assert_eq!(c.engine.vocabulary_prompt, PromptStyle::Sentence);
    let e = Config::from_toml("[engine]\nvocabulary_prompt = \"csv\"").unwrap_err();
    let msg = e.to_string();
    assert!(msg.contains("vocabulary_prompt"), "{msg}");
    assert!(msg.contains("unknown variant `csv`"), "{msg}");
}

#[test]
fn model_residency_limits_are_validated() {
    assert!(Config::from_toml("[engine]\nmax_loaded_models = 0").is_err());
    assert!(Config::from_toml("[engine]\nmax_loaded_models = 9").is_err());
    assert!(Config::from_toml("[engine]\nmax_loaded_models = 2\nidle_unload_secs = 0").is_ok());
    assert!(Config::from_toml("[server]\nmax_upload_mb = 99999").is_err());
    let c = Config::from_toml("[engine]\npin_default_model = true").unwrap();
    assert!(c.engine.pin_default_model);
}

#[test]
fn hostname_listen_refused() {
    assert!(Config::from_toml("[server]\nlisten = \"localhost:8797\"").is_err());
}

#[test]
fn tilde_expansion() {
    let home = dirs::home_dir().unwrap();
    assert_eq!(expand_tilde("~/a/b"), PathBuf::from(&home).join("a/b"));
    assert_eq!(expand_tilde("~"), PathBuf::from(&home));
    assert_eq!(expand_tilde("/abs"), PathBuf::from("/abs"));
    assert_eq!(expand_tilde("~other/x"), PathBuf::from("~other/x"));
}

#[test]
fn vocabulary_profile_names_are_validated() {
    assert!(Config::from_toml("[vocabulary.my-prof_1]\nterms = [\"a\"]").is_ok());
    for bad in ["Upper", "has space", "none", "a.b", &"x".repeat(65)] {
        let toml = format!("[vocabulary.\"{bad}\"]\nterms = []");
        assert!(Config::from_toml(&toml).is_err(), "{bad:?} accepted");
    }
    assert!(valid_profile_name("default"));
    assert!(!valid_profile_name(""));
}

#[test]
fn corrections_are_validated() {
    let load = |body: &str| Config::from_toml(&format!("[corrections]\n{body}"));
    let refused = |body: &str, want: &str| match load(body) {
        Err(ConfigError::Invalid(m)) => assert_eq!(m, want, "{body:?}"),
        other => panic!("{body:?}: {other:?}"),
    };
    assert!(Config::default().corrections.is_empty());
    assert!(Config::from_toml("").unwrap().corrections.is_empty());
    assert!(load("").unwrap().corrections.is_empty());
    let c = load("\"OKPI\" = \"OKAPI\"\n\"Datagrid\" = \"DataGrid\"").unwrap();
    assert_eq!(
        c.corrections,
        BTreeMap::from([
            ("Datagrid".to_string(), "DataGrid".to_string()),
            ("OKPI".to_string(), "OKAPI".to_string()),
        ])
    );
    assert_eq!(
        c.correction_rules(),
        [("Datagrid", "DataGrid"), ("OKPI", "OKAPI")].map(|(f, t)| (f.to_string(), t.to_string()))
    );
    assert!(load("a = \"b\"\nb = \"c\"\nc = \"c\"").is_ok());

    refused("\"\" = \"x\"", "[corrections] \"\" must not be empty");
    refused("x = \"\"", "[corrections] \"\" must not be empty");
    refused("\"  \" = \"x\"", "[corrections] \"  \" must not be empty");
    refused("x = \" \"", "[corrections] \" \" must not be empty");
    refused(
        "\"two words\" = \"x\"",
        "[corrections] \"two words\" must be a single word",
    );
    refused(
        "x = \"two words\"",
        "[corrections] \"two words\" must be a single word",
    );
    refused(
        "\" x\" = \"y\"",
        "[corrections] \" x\" must be a single word",
    );
    refused(
        "x = \"y\\t\"",
        "[corrections] \"y\\t\" must be a single word",
    );
    refused(
        "\"a\\u0000b\" = \"x\"",
        "[corrections] \"a\\0b\" must not contain control characters",
    );
    refused(
        "x = \"a\\u0007\"",
        "[corrections] \"a\\u{7}\" must not contain control characters",
    );
    refused(
        "x = \"a\\u007f\"",
        "[corrections] \"a\\u{7f}\" must not contain control characters",
    );

    let (fits, long) = ("é".repeat(64), "é".repeat(65));
    assert!(load(&format!("\"{fits}\" = \"{fits}\"")).is_ok());
    let want = format!("[corrections] {long:?} must be at most 64 characters");
    refused(&format!("\"{long}\" = \"x\""), &want);
    refused(&format!("x = \"{long}\""), &want);

    let many = |n: usize| {
        (0..n)
            .map(|i| format!("w{i} = \"v\"\n"))
            .collect::<String>()
    };
    let c = load("okapi = \"OKAPI\"\nCQ = \"OKAPI\"").unwrap();
    assert_eq!(c.corrections["okapi"], "OKAPI");
    assert_eq!(load(&many(200)).unwrap().corrections.len(), 200);
    refused(&many(201), "[corrections] has 201 entries; at most 200");

    refused(
        "OKPI = \"a\"\nokpi = \"b\"",
        "[corrections] \"OKPI\" and \"okpi\" differ only in case",
    );
    refused(
        "\"Été\" = \"a\"\n\"été\" = \"a\"",
        "[corrections] \"Été\" and \"été\" differ only in case",
    );
}

#[test]
fn missing_file_is_defaults() {
    let c = Config::load(Path::new("/nonexistent/hark/config.toml")).unwrap();
    assert_eq!(c, Config::default());
}
