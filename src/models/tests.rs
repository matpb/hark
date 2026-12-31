use super::*;

fn registry_with(files: &[&str], aliases: &[(&str, &str)]) -> (Registry, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "hark-models-test-{}-{}",
        std::process::id(),
        files.join("_")
    ));
    std::fs::create_dir_all(&dir).unwrap();
    for f in files {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    let aliases = aliases
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    (Registry::new(vec![dir.clone()], aliases), dir)
}

#[test]
fn catalog_hashes_are_sha256_hex() {
    for e in CATALOG {
        assert_eq!(e.sha256.len(), 64, "{}", e.id);
        assert!(e.sha256.chars().all(|c| c.is_ascii_hexdigit()), "{}", e.id);
    }
    assert_eq!(
        catalog_entry("large-v3-turbo").unwrap().url(),
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"
    );
}

#[test]
fn catalog_ids_files_and_sizes_are_consistent() {
    let mut ids = std::collections::BTreeSet::new();
    for e in CATALOG {
        assert!(ids.insert(e.id), "duplicate id {}", e.id);
        if e.kind != ModelKind::Diarization && e.family == Family::Whisper {
            assert_eq!(e.file, format!("ggml-{}.bin", e.id), "{}", e.id);
        }
        assert!(e.size > 100_000, "{}", e.id);
        assert!(
            !e.id.contains(['/', '\\', '\0']) && !e.id.contains(".."),
            "{}",
            e.id
        );
    }
    for want in [
        "tiny",
        "tiny.en",
        "large-v3-turbo-q5_0",
        "large-v3-turbo-q8_0",
        "medium.en-q5_0",
        "small-q5_1",
    ] {
        assert!(catalog_entry(want).is_some(), "{want}");
    }
    assert_eq!(
        catalog_entry("silero-v5.1.2").unwrap().url(),
        "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin"
    );
}

#[test]
fn diarization_entries_are_pinned_and_kept_out_of_transcription() {
    let diar = catalog_entry("nemotron3-diar").unwrap();
    assert_eq!(diar.kind, ModelKind::Diarization);
    assert_eq!(diar.size, 107_012_128);
    assert_eq!(
        diar.url(),
        "https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/main/Nemotron-3-Diarization.q8_0.gguf"
    );
    let voice = catalog_entry("titanet-large-192").unwrap();
    assert_eq!(voice.size, 101_405_493);
    assert_eq!(
        voice.url(),
        "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/nemo_en_titanet_large.onnx"
    );
    let r = Registry::new(Vec::new(), BTreeMap::new());
    assert!(r.resolve("nemotron3-diar").is_err());
    assert!(r.resolve_pullable("titanet-large-192").is_ok());
    assert!(r.list().iter().all(|m| !m.id.contains("diar")));
    for e in [diar, voice] {
        assert!(crate::pull::url_allowed(&e.url(), false), "{}", e.id);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn the_cohere_entry_is_pinned_and_the_only_one_of_its_family() {
    let e = catalog_entry("cohere-transcribe-2").unwrap();
    assert_eq!(e.file, "cohere-transcribe-2.0-Q8_0.gguf");
    assert_eq!(e.size, 2_352_361_856);
    assert_eq!(
        e.sha256,
        "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca"
    );
    assert_eq!(e.kind, ModelKind::Transcription);
    assert_eq!(
        e.url(),
        "https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/resolve/main/cohere-transcribe-2.0-Q8_0.gguf"
    );
    assert!(crate::pull::url_allowed(&e.url(), false));
    let cohere: Vec<_> = CATALOG
        .iter()
        .filter(|e| e.family == Family::Cohere)
        .map(|e| e.id)
        .collect();
    assert_eq!(cohere, ["cohere-transcribe-2"]);
}

#[cfg(target_os = "linux")]
#[test]
fn each_family_takes_its_own_languages() {
    let cohere = catalog_entry("cohere-transcribe-2").unwrap();
    for code in [
        "en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "ko", "vi", "ar",
    ] {
        assert!(supports_language(cohere, code), "{code}");
    }
    let turbo = catalog_entry("large-v3-turbo").unwrap();
    for code in ["zh", "ja", "ru", "yue"] {
        assert!(!supports_language(cohere, code), "{code}");
        assert!(supports_language(turbo, code), "{code}");
    }
    for bad in ["", "EN", "xx", "english"] {
        assert!(!supports_language(cohere, bad), "{bad:?}");
        assert!(!supports_language(turbo, bad), "{bad:?}");
    }
}

#[test]
fn quantized_ids_map_to_their_base_model() {
    assert_eq!(base_model_id("large-v3-turbo-q5_0"), "large-v3-turbo");
    assert_eq!(base_model_id("medium.en-q8_0"), "medium.en");
    assert_eq!(base_model_id("tiny-q5_1"), "tiny");
    assert_eq!(base_model_id("large-v3"), "large-v3");
    for e in CATALOG {
        assert!(
            e.kind != ModelKind::Transcription || catalog_entry(base_model_id(e.id)).is_some(),
            "{} has no base model in the catalog",
            e.id
        );
    }
}

#[test]
fn delete_touches_models_dir_only() {
    let own = std::env::temp_dir().join(format!("hark-del-own-{}", std::process::id()));
    let extra = std::env::temp_dir().join(format!("hark-del-extra-{}", std::process::id()));
    std::fs::create_dir_all(&own).unwrap();
    std::fs::create_dir_all(&extra).unwrap();
    std::fs::write(own.join("ggml-tiny.bin"), b"x").unwrap();
    std::fs::write(extra.join("ggml-base.bin"), b"x").unwrap();
    std::fs::write(extra.join("ggml-small.bin"), b"x").unwrap();
    std::fs::write(own.join("ggml-small.bin"), b"x").unwrap();
    let r = Registry::new(vec![own.clone(), extra.clone()], BTreeMap::new());
    let tiny = catalog_entry("tiny").unwrap();
    assert_eq!(
        r.delete_from_models_dir(tiny).unwrap(),
        DeleteOutcome::Removed
    );
    assert!(!own.join("ggml-tiny.bin").exists());
    assert_eq!(
        r.delete_from_models_dir(tiny).unwrap(),
        DeleteOutcome::NotInstalled
    );
    let base = catalog_entry("base").unwrap();
    assert_eq!(
        r.delete_from_models_dir(base).unwrap(),
        DeleteOutcome::ExtraDirOnly(extra.join("ggml-base.bin"))
    );
    assert!(extra.join("ggml-base.bin").exists(), "extra dir untouched");
    let small = catalog_entry("small").unwrap();
    assert_eq!(
        r.delete_from_models_dir(small).unwrap(),
        DeleteOutcome::Removed
    );
    assert!(extra.join("ggml-small.bin").exists(), "extra copy kept");
    assert!(
        r.lookup_catalog("whisper-1").is_err(),
        "no aliases for admin ops"
    );
    assert!(r.lookup_catalog("../x").is_err());
    std::fs::remove_dir_all(own).ok();
    std::fs::remove_dir_all(extra).ok();
}

#[test]
fn alias_then_catalog() {
    let (r, _) = registry_with(&[], &[("whisper-1", "large-v3-turbo"), ("fast", "base")]);
    assert_eq!(r.resolve("whisper-1").unwrap().id, "large-v3-turbo");
    assert_eq!(r.resolve("fast").unwrap().id, "base");
    assert_eq!(
        r.resolve_pullable("whisper-1").unwrap().id,
        "large-v3-turbo"
    );
    assert_eq!(
        r.resolve_pullable("silero-v5.1.2").unwrap().file,
        "ggml-silero-v5.1.2.bin"
    );
    assert!(r.resolve_pullable("../base").is_err());
    assert_eq!(r.resolve("small").unwrap().id, "small");
}

#[test]
fn unknown_and_pathish_ids_rejected() {
    let (r, _) = registry_with(&[], &[("evil", "../../etc/passwd")]);
    for id in [
        "nope",
        "",
        "../ggml-base.bin",
        "/etc/passwd",
        "base/../base",
        "ggml-base.bin",
        "BASE",
        "base\0",
        "evil",
    ] {
        assert!(
            matches!(r.resolve(id), Err(ModelError::Unknown(_))),
            "{id:?} resolved"
        );
    }
}

#[test]
fn vad_model_is_not_a_transcription_model() {
    let (r, _) = registry_with(&[], &[]);
    assert!(r.resolve("silero-v5.1.2").is_err());
}

#[test]
fn installed_detection_and_listing() {
    let (r, dir) = registry_with(
        &["ggml-base.bin", "ggml-silero-v5.1.2.bin"],
        &[("whisper-1", "base"), ("gone", "large-v3")],
    );
    assert!(r.resolve_installed("base").is_ok());
    assert_eq!(
        r.resolve_installed("small").unwrap_err(),
        ModelError::NotInstalled("small".into())
    );
    let ids: Vec<_> = r.list().into_iter().map(|m| m.id).collect();
    assert_eq!(ids, vec!["base", "whisper-1"]);
    let base = r.model_info("base").unwrap();
    assert_eq!(r.model_info("whisper-1").unwrap().created, base.created);
    assert!(base.created > 0);
    std::fs::remove_dir_all(dir).ok();
}
