use super::backend_log::{backend_log_marker, backend_log_since, push_backend_log};
use super::decode::{prompt_token_limit, repair_start, splice_repair};
use super::whisper_backend::{
    GuestGuard, Role, decode_threads, device_fault, guest_need_mib, is_device_fault,
    is_device_fault_code, is_device_memory_failure, is_transient, is_transient_code,
    next_state_need_mib,
};
use super::*;
use crate::models::Family;
use crate::pipeline::PromptTooLong;
use crate::scheduler::ChunkFailure;
use std::time::Instant;
use whisper_rs::{WhisperContext, WhisperContextParameters, WhisperError};

#[test]
fn cpu_states_split_the_thread_budget() {
    assert_eq!(decode_threads(8, 2, false), 4);
    assert_eq!(decode_threads(8, 3, false), 2);
    assert_eq!(decode_threads(1, 2, false), 1);
    assert_eq!(decode_threads(8, 2, true), 8);
}

fn gpu(index: i32, name: &str, discrete: bool) -> GpuInfo {
    GpuInfo {
        index,
        name: name.into(),
        discrete,
    }
}

#[test]
fn auto_prefers_discrete_over_integrated() {
    let gpus = [gpu(0, "Intel iGPU", false), gpu(1, "Discrete GPU", true)];
    assert_eq!(
        pick_device(Device::Auto, &gpus),
        DevicePick::Gpu {
            index: 1,
            name: "Discrete GPU".into()
        }
    );
}

#[test]
fn auto_uses_igpu_only_when_alone_and_cpu_when_none() {
    let only = [gpu(0, "Intel iGPU", false)];
    assert!(matches!(
        pick_device(Device::Auto, &only),
        DevicePick::Gpu { index: 0, .. }
    ));
    assert_eq!(pick_device(Device::Auto, &[]), DevicePick::Cpu);
}

#[test]
fn explicit_devices() {
    assert_eq!(
        pick_device(Device::Cpu, &[gpu(0, "x", true)]),
        DevicePick::Cpu
    );
    assert_eq!(
        pick_device(Device::Gpu(1), &[gpu(0, "a", true), gpu(1, "b", false)]),
        DevicePick::Gpu {
            index: 1,
            name: "b".into()
        }
    );
}

#[test]
fn the_helper_is_told_which_of_two_gpus_of_one_name_is_meant() {
    let gpus = [
        gpu(0, "Twin", true),
        gpu(1, "Other", true),
        gpu(2, "Twin", true),
        gpu(3, "Twin", true),
    ];
    for (want, ordinal) in [
        (Device::Auto, 0),
        (Device::Gpu(0), 0),
        (Device::Gpu(1), 0),
        (Device::Gpu(2), 1),
        (Device::Gpu(3), 2),
        (Device::Gpu(9), 0),
        (Device::Cpu, 0),
    ] {
        let pick = pick_device(want, &gpus);
        let config = helper_config(&pick, &gpus, None, None);
        assert_eq!(config.device_ordinal, ordinal, "{want:?}");
    }
}

#[test]
fn vad_pool_hands_out_idle_items_and_caps_what_it_keeps() {
    let pool: VadPool<u32> = VadPool::new();
    assert_eq!(pool.take(), None, "empty pool: the caller builds its own");
    for i in 0..4 {
        assert_eq!(pool.give(i), None);
    }
    assert_eq!(pool.give(9), Some(9), "a fifth idle item is dropped");
    let held = pool.take().unwrap();
    assert!(
        pool.take().is_some(),
        "a second taker never waits for the first"
    );
    assert_eq!(pool.give(held), None);
}

#[test]
fn language_validation() {
    for ok in ["en", "fr", "de", "ja", "yue"] {
        assert!(is_valid_language(ok), "{ok}");
    }
    for bad in ["", "english", "EN", "xx", "e", "en\0", "../"] {
        assert!(!is_valid_language(bad), "{bad:?}");
    }
}

fn seg(start: f64, end: f64, text: &str) -> Segment {
    Segment {
        id: 0,
        seek_cs: 0,
        start,
        end,
        text: text.into(),
        tokens: Vec::new(),
        avg_logprob: 0.0,
        no_speech_prob: 0.0,
        words: Vec::new(),
    }
}

#[test]
fn keywords_prompt_token_limit_keeps_one_less_than_half_the_text_context() {
    assert_eq!(prompt_token_limit(448), 223);
    assert_eq!(prompt_token_limit(2), 0);
    assert_eq!(prompt_token_limit(1), 0);
    assert_eq!(prompt_token_limit(0), 0);
    assert_eq!(prompt_token_limit(-5), 0);
    assert_eq!(prompt_token_limit(i32::MAX), (i32::MAX / 2) as usize - 1);
}

fn keyword_opts(profile: &[&str], keywords: &[&str], prompt: Option<&str>) -> DecodeOptions {
    let owned = |v: &[&str]| v.iter().map(|t| t.to_string()).collect();
    DecodeOptions {
        vocabulary: owned(profile),
        keywords: owned(keywords),
        prompt: prompt.map(str::to_string),
        ..DecodeOptions::default()
    }
}

#[test]
fn keywords_sit_between_the_profile_and_the_prompt_terms_without_duplicates() {
    let opts = keyword_opts(&["A", "B"], &["K1", "B"], Some("P1, K1, P2"));
    assert_eq!(vocabulary_terms(&opts), ["A", "B", "K1", "P1", "P2"]);
    let none = keyword_opts(&["A", "B"], &[], Some("P1, A, P2"));
    assert_eq!(vocabulary_terms(&none), ["A", "B", "P1", "P2"]);
}

#[test]
fn keywords_fix_their_mixed_case_spelling_in_the_output() {
    let opts = keyword_opts(&[], &["PostgreSQL", "Kubernetes"], None);
    let terms = vocabulary_terms(&opts);
    assert_eq!(
        pipeline::canonical_case("we run postgresql and kubernetes", &terms),
        "we run PostgreSQL and kubernetes"
    );
}

#[test]
fn keywords_only_prompt_echo_is_dropped() {
    let opts = keyword_opts(&[], &["Ghidra", "Yggdrasil", "Zstandard"], None);
    let prompt = initial_prompt(&opts, PromptStyle::Sentence, usize::MAX, &|_| 0)
        .unwrap()
        .unwrap();
    assert_eq!(prompt, "We talked about Ghidra, Yggdrasil and Zstandard.");
    let segs = vec![
        seg(
            0.0,
            2.0,
            " We talked about Ghidra, Yggdrasil and Zstandard.",
        ),
        seg(2.0, 4.0, " Something else entirely."),
    ];
    let (kept, n) = guard::drop_prompt_echo(segs, &prompt, &vocabulary_terms(&opts));
    assert_eq!(n, 7);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].text, " Something else entirely.");
}

#[test]
fn keywords_over_the_window_fail_the_prompt_and_without_keywords_it_passes() {
    let count = |t: &str| t.split_whitespace().count();
    let opts = keyword_opts(&[], &["one", "two", "three"], None);
    assert_eq!(
        initial_prompt(&opts, PromptStyle::Sentence, 4, &count),
        Err(PromptTooLong {
            needed: 7,
            limit: 4
        })
    );
    let plain = keyword_opts(&[], &[], Some("one two three four five six"));
    assert_eq!(
        initial_prompt(&plain, PromptStyle::Sentence, 4, &count),
        Ok(Some("one two three four five six".to_string()))
    );
    let nul = keyword_opts(&[], &["one"], Some("a\0b"));
    assert_eq!(
        initial_prompt(&nul, PromptStyle::Sentence, usize::MAX, &count),
        Ok(None)
    );
}

#[test]
#[ignore = "needs large-v3-turbo weights"]
fn keywords_prompt_build_cost() {
    let mut cfg = Config::default();
    if let Ok(dir) = std::env::var("HARK_TEST_MODELS_DIR") {
        cfg.models.extra_dirs = vec![dir];
    }
    let (_, path) = Registry::from_config(&cfg)
        .resolve_installed("large-v3-turbo")
        .expect(
            "this test needs the large-v3-turbo weights in HARK_TEST_MODELS_DIR (default ~/.config/Wspr/models)",
        );
    let mut params = WhisperContextParameters::new();
    params.use_gpu(false);
    let ctx = WhisperContext::new_with_params(path.to_str().unwrap(), params).unwrap();
    let count = |t: &str| ctx.tokenize(t, t.len() + 8).map_or(t.len(), |v| v.len());
    let words = |prefix: &str, n: usize| -> Vec<String> {
        (0..n).map(|i| format!("{prefix}{i}")).collect()
    };
    let opts = DecodeOptions {
        vocabulary: words("Profileterm", 17),
        keywords: words("Keyword", 30),
        ..DecodeOptions::default()
    };
    let limit = prompt_token_limit(ctx.n_text_ctx());
    let builds = 200;
    let started = Instant::now();
    let mut prompt = None;
    for _ in 0..builds {
        prompt = Some(initial_prompt(&opts, PromptStyle::Sentence, limit, &count).unwrap());
    }
    let mean_ms = started.elapsed().as_secs_f64() * 1000.0 / f64::from(builds);
    let prompt = prompt.flatten().expect("a prompt was built");
    eprintln!(
        "KEYWORDS prompt build: mean {mean_ms:.3} ms over {builds} builds, {} tokens of {limit}",
        count(&prompt)
    );
    assert!(prompt.contains("Keyword29"), "keywords stay whole");
    assert!(mean_ms < 5.0, "mean {mean_ms:.3} ms");
}

#[test]
fn only_the_backend_exception_is_a_device_fault_and_graph_failures_are_transient() {
    assert!(is_device_fault_code(-100));
    assert!(is_device_fault(&WhisperError::GenericError(-100)));
    for code in [-6, -8, -9] {
        assert!(!is_device_fault_code(code), "{code}");
        assert!(
            !is_device_fault(&WhisperError::GenericError(code)),
            "{code}"
        );
        assert!(is_transient_code(code), "{code}");
        assert!(is_transient(&WhisperError::GenericError(code)), "{code}");
    }
    for code in [-1, -2, -3, -4, -5, -7, 0, 7, 8, -101] {
        assert!(!is_device_fault_code(code), "{code}");
        assert!(!is_transient_code(code), "{code}");
    }
    assert!(!is_device_fault(&WhisperError::NoSamples));
    assert!(!is_device_fault(&WhisperError::FailedToDecode));
    assert!(!is_transient(&WhisperError::FailedToDecode));
}

#[test]
fn only_device_memory_load_failures_justify_a_cpu_fallback() {
    let lines = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert!(is_device_memory_failure(
        "could not load model: x",
        &lines(&["ggml_vulkan: failed to allocate the Vulkan0 model buffer"])
    ));
    assert!(is_device_memory_failure(
        "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        &[]
    ));
    assert!(is_device_memory_failure(
        "ErrorOutOfDeviceMemory",
        &lines(&["unrelated"])
    ));
    assert!(!is_device_memory_failure(
        "could not load model: bad magic",
        &lines(&["whisper_init: failed to load model", "invalid model data"])
    ));
    assert!(!is_device_memory_failure("no such file", &[]));
}

#[test]
fn backend_log_lines_are_kept_after_a_marker() {
    let m = backend_log_marker();
    push_backend_log("first".into());
    push_backend_log("second".into());
    assert_eq!(backend_log_since(m), ["first", "second"]);
    let m2 = backend_log_marker();
    push_backend_log("third".into());
    assert_eq!(backend_log_since(m2), ["third"]);
}

#[test]
fn cohere_words_without_voice_are_kept() {
    let said = vec![seg_with_words(&[
        ("Heard", 0.2, 0.8),
        ("unheard", 20.0, 20.5),
    ])];
    let voiced = [(0.0, 1.0)];
    assert_eq!(unvoiced_guard(said.clone(), &voiced, true), said);
    let dropped = unvoiced_guard(said, &voiced, false);
    assert_eq!(dropped[0].words.len(), 1);
    assert_eq!(dropped[0].words[0].word, "Heard");
}

#[test]
fn dtw_presets_follow_the_base_model() {
    let name = |id: &str| dtw_preset(id).map(|p| format!("{p:?}"));
    assert_eq!(name("large-v3-turbo").as_deref(), Some("LargeV3Turbo"));
    assert_eq!(name("large-v3-turbo-q5_0"), name("large-v3-turbo"));
    assert_eq!(name("large-v3-q5_0").as_deref(), Some("LargeV3"));
    assert_eq!(name("tiny.en").as_deref(), Some("TinyEn"));
    assert_eq!(name("base.en-q8_0").as_deref(), Some("BaseEn"));
    assert_eq!(name("small.en-q5_1").as_deref(), Some("SmallEn"));
    assert_eq!(name("medium.en-q5_0").as_deref(), Some("MediumEn"));
    assert_eq!(name("small-q8_0").as_deref(), Some("Small"));
    assert!(name("silero-v5.1.2").is_none());
    assert!(name("nope").is_none());
    for e in crate::models::CATALOG.iter().filter(|e| {
        e.kind == crate::models::ModelKind::Transcription && e.family == Family::Whisper
    }) {
        assert!(dtw_preset(e.id).is_some(), "{} has no DTW preset", e.id);
    }
}

#[test]
fn repair_starts_half_a_second_before_the_loop() {
    let mut segs = vec![seg(0.0, 3.0, " The quick brown fox.")];
    let looped = " one two three four five six seven eight nine";
    for i in 0..14 {
        let t = 300.0 + i as f64 * 2.0;
        segs.push(seg(t, t + 2.0, looped));
    }
    let from = repair_start(&segs, 240.0).expect("a loop");
    assert!((from - 299.5).abs() < 1e-9, "{from}");
    assert_eq!(
        repair_start(&segs, 299.8),
        Some(299.8),
        "clamped to the chunk start"
    );
    assert_eq!(repair_start(&segs[..1], 0.0), None);
    let clean = vec![seg(0.0, 2.0, " a b c"), seg(2.0, 4.0, " d e f")];
    assert_eq!(repair_start(&clean, 0.0), None);
}

/// A segment whose words are (text, start, end); its text is the words joined by spaces.
fn seg_with_words(words: &[(&str, f64, f64)]) -> Segment {
    let start = words.first().map_or(0.0, |w| w.1);
    let end = words.last().map_or(0.0, |w| w.2);
    let text = words.iter().map(|w| w.0).collect::<Vec<_>>().join(" ");
    Segment {
        words: words
            .iter()
            .map(|&(w, s, e)| pipeline::Word {
                word: w.into(),
                start: s,
                end: e,
            })
            .collect(),
        ..seg(start, end, &text)
    }
}

#[test]
fn repair_starts_on_a_collapsed_run_without_a_repetition() {
    let run: Vec<(&str, f64, f64)> = [
        "one", "two", "three", "four", "five", "six", "seven", "eight",
    ]
    .iter()
    .map(|w| (*w, 300.0, 300.0))
    .collect();
    let segs = vec![
        seg_with_words(&[("The", 0.0, 0.5), ("quick", 1.0, 1.5)]),
        seg_with_words(&run),
    ];
    assert!(pipeline::guard_repetitions(segs.clone()).1.is_empty());
    assert_eq!(repair_start(&segs, 240.0), Some(299.5));
    assert_eq!(
        repair_start(&segs, 299.8),
        Some(299.8),
        "clamped to the chunk start"
    );
}

#[test]
fn repair_stays_off_for_normally_timed_words() {
    let words: Vec<(&str, f64, f64)> = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"]
        .iter()
        .enumerate()
        .map(|(k, w)| (*w, k as f64, k as f64 + 0.5))
        .collect();
    assert_eq!(repair_start(&[seg_with_words(&words)], 0.0), None);
    let two: Vec<(&str, f64, f64)> = (0..2).map(|_| ("x", 300.0, 300.0)).collect();
    assert_eq!(repair_start(&[seg_with_words(&two)], 0.0), None);
}

#[test]
fn repair_fires_on_three_words_at_one_instant() {
    let three = seg_with_words(&[
        ("one", 300.0, 300.0),
        ("two", 300.0, 300.0),
        ("three", 300.0, 300.0),
    ]);
    assert_eq!(repair_start(&[three], 240.0), Some(299.5));
}

#[test]
fn splice_keeps_earlier_segments_and_swaps_in_the_repair() {
    let original = vec![
        seg(0.0, 2.0, " keep one"),
        seg(2.0, 4.0, " keep two"),
        seg(4.0, 6.0, " loop"),
        seg(6.0, 8.0, " loop"),
    ];
    let repaired = vec![seg(4.2, 7.9, " the real words")];
    let out = splice_repair(original.clone(), repaired, 4.0, 8.0);
    let texts: Vec<_> = out.iter().map(|s| s.text.trim().to_string()).collect();
    assert_eq!(texts, ["keep one", "keep two", "the real words"]);
    assert_eq!(out[2].start, 4.2, "absolute times are kept");
    assert_eq!(
        splice_repair(original.clone(), Vec::new(), 4.0, 8.0).len(),
        4
    );
    let overlapping = splice_repair(
        vec![seg(0.0, 4.5, " keep"), seg(4.5, 6.0, " loop")],
        vec![seg(4.0, 6.0, " real")],
        4.2,
        6.0,
    );
    assert!(
        overlapping[0].end <= overlapping[1].start,
        "no overlap after the splice"
    );
}

#[test]
fn speech_after_a_short_repair_is_kept() {
    let original = vec![
        seg(0.0, 2.0, " keep"),
        seg(4.0, 6.0, " loop"),
        seg(6.0, 8.0, " loop"),
        seg(20.0, 23.0, " speech after the loop"),
        seg(23.0, 26.0, " and more"),
    ];
    let repaired = vec![seg(4.2, 9.0, " real words")];
    let out = splice_repair(original.clone(), repaired.clone(), 4.0, 26.0);
    let texts: Vec<_> = out.iter().map(|s| s.text.trim().to_string()).collect();
    assert_eq!(
        texts,
        ["keep", "real words", "speech after the loop", "and more"]
    );
    let full = splice_repair(original, repaired, 4.0, 9.5);
    assert_eq!(
        full.len(),
        2,
        "a repair reaching the chunk end keeps no tail"
    );
}

/// Words (text, start) each ending 0.2 s after their start.
fn timed_words<'a>(words: &[(&'a str, f64)]) -> Vec<(&'a str, f64, f64)> {
    words.iter().map(|&(w, s)| (w, s, s + 0.2)).collect()
}

fn joined_text(segs: &[Segment]) -> String {
    segs.iter().map(|s| s.text.as_str()).collect::<String>()
}

#[test]
fn splice_rebuilds_the_text_of_a_trimmed_segment() {
    let first = [
        ("Look", 80.0),
        ("at", 80.3),
        ("the", 80.5),
        ("logs,", 80.8),
        ("and", 83.6),
        ("create", 83.9),
        ("a", 84.1),
        ("testing", 84.3),
        ("harness", 84.7),
        ("until", 85.2),
        ("this", 85.5),
        ("is", 85.7),
        ("fully", 85.9),
        ("resolved.", 86.3),
    ];
    let mut straddling = seg_with_words(&timed_words(&first));
    straddling.text =
        " Look at the logs, and create a testing harness until this is fully resolved.".into();
    straddling.start = 80.0;
    straddling.end = 86.5;
    let mut rep_a = seg_with_words(&timed_words(&first[4..]));
    rep_a.text = " and create a testing harness until this is fully resolved.".into();
    rep_a.start = 83.5;
    rep_a.end = 86.6;
    let mut rep_b = seg_with_words(&timed_words(&[
        ("And", 86.8),
        ("I", 87.0),
        ("really", 87.1),
        ("want", 87.3),
        ("to", 87.5),
        ("keep", 87.6),
        ("using", 87.8),
        ("Hark.", 87.9),
    ]));
    rep_b.text = " And I really want to keep using Hark.".into();
    rep_b.start = 86.8;
    rep_b.end = 88.0;
    let out = splice_repair(vec![straddling], vec![rep_a, rep_b], 83.5, 111.9);
    let text = joined_text(&out);
    assert_eq!(
        text.trim(),
        "Look at the logs, and create a testing harness until this is fully resolved. And I really want to keep using Hark."
    );
    assert_eq!(text.matches("create a testing harness").count(), 1);
    assert_eq!(out[0].words.len(), 4);
    assert!(out[0].end <= out[1].start, "no overlap after the splice");
}

#[test]
fn splice_drops_words_repeated_at_the_junction() {
    let kept = seg_with_words(&[("We", 1.0, 1.2), ("should", 1.4, 1.6), ("ship", 3.9, 4.1)]);
    let mut rep = seg_with_words(&[("ship", 4.0, 4.2), ("it", 4.3, 4.4), ("today.", 4.5, 5.0)]);
    rep.text = " ship it today.".into();
    let out = splice_repair(vec![kept], vec![rep], 3.5, 5.0);
    assert_eq!(joined_text(&out), "We should ship it today.");
}

#[test]
fn splice_drops_a_repaired_segment_made_only_of_repeated_words() {
    let kept = seg_with_words(&[("one", 1.0, 1.2), ("two", 1.4, 1.6)]);
    let mut a = seg_with_words(&[("one", 1.5, 1.6)]);
    a.text = " one".into();
    let mut b = seg_with_words(&[("two", 1.7, 1.8), ("three", 2.0, 2.2)]);
    b.text = " two three".into();
    let out = splice_repair(vec![kept], vec![a, b], 1.4, 2.2);
    assert_eq!(joined_text(&out), "one two three");
}

#[test]
fn splice_drops_a_straddling_segment_whose_words_all_start_after_the_cut() {
    let mut early = seg_with_words(&[("late", 5.0, 5.2), ("words", 5.4, 5.6)]);
    early.start = 4.2;
    let rep = seg_with_words(&[("fresh", 4.0, 5.9)]);
    let out = splice_repair(vec![early], vec![rep], 4.5, 6.0);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, "fresh");
}

#[test]
fn a_guest_load_needs_its_file_one_state_the_margin_and_the_missing_default() {
    assert_eq!(guest_need_mib(0, 600, 0), 1112);
    assert_eq!(guest_need_mib(2951, 1800, 0), 5263);
    assert_eq!(guest_need_mib(2951, 1800, 2700), 7963);
    assert_eq!(guest_need_mib(u64::MAX, 600, 1), u64::MAX);
    assert_eq!(guest_need_mib(1, 600, u64::MAX), u64::MAX);
}

#[test]
fn one_decode_state_is_sized_by_the_model_it_derives_from() {
    for (id, mib) in [
        ("large-v1", 1800),
        ("large-v2", 1800),
        ("large-v3", 1800),
        ("large-v3-q5_0", 1800),
        ("large-v3-turbo", 1000),
        ("large-v3-turbo-q8_0", 1000),
        ("medium", 1200),
        ("medium.en", 1200),
        ("medium.en-q5_0", 1200),
        ("small", 600),
        ("base.en", 600),
        ("tiny-q5_1", 600),
    ] {
        assert_eq!(state_need_mib(id), mib, "{id}");
    }
}

#[test]
fn another_guest_state_needs_every_footprint_less_what_is_taken_plus_the_margin() {
    assert_eq!(next_state_need_mib(1, 1800, 1176), 2936);
    assert_eq!(next_state_need_mib(2, 600, 900), 1412);
    assert_eq!(next_state_need_mib(1, 600, 0), 1712);
    assert_eq!(next_state_need_mib(1, 600, 5000), 512);
    assert_eq!(next_state_need_mib(u64::MAX, 600, 0), u64::MAX);
}

#[test]
fn the_warm_up_clip_is_three_seconds_of_sound() {
    let clip = warmup_clip();
    assert_eq!(clip.len(), 3 * 16_000);
    assert!(clip.iter().all(|s| (-1.0..=1.0).contains(s)));
    assert!(clip.iter().any(|s| s.abs() > 0.1));
}

#[test]
fn a_device_fault_moves_the_primary_to_the_cpu_and_costs_a_guest_its_state() {
    let e = WhisperError::GenericError(-100);
    assert!(matches!(
        device_fault(Role::Primary, &e),
        ChunkFailure::DeviceFault(m) if m.ends_with(" while decoding on the GPU")
    ));
    assert_eq!(
        device_fault(Role::Guest, &e),
        ChunkFailure::StateLost("GPU fault while decoding beside the default model".into())
    );
}

fn cpu_backend() -> WhisperBackend {
    WhisperBackend::new(DevicePick::Cpu, 1, PromptStyle::default(), BTreeMap::new())
}

#[test]
fn a_guest_holds_the_recycle_and_only_the_primary_takes_its_chunks() {
    let primary = cpu_backend();
    let guest = primary.guest();
    assert!(!primary.recycle_blocked());
    let held = GuestGuard::new(&guest.shared);
    assert!(primary.recycle_blocked());
    assert!(!guest.recycle_blocked());
    drop(held);
    assert!(!primary.recycle_blocked());
    guest.shared.guest_chunks.store(3, Ordering::SeqCst);
    assert_eq!(guest.take_foreign_chunks(), 0);
    assert_eq!(primary.take_foreign_chunks(), 3);
    assert_eq!(primary.take_foreign_chunks(), 0);
}

#[test]
fn a_failed_guest_load_is_not_counted_and_a_fallback_reaches_the_guest() {
    let primary = WhisperBackend::new(
        DevicePick::Gpu {
            index: 0,
            name: "g".into(),
        },
        1,
        PromptStyle::default(),
        BTreeMap::new(),
    );
    let guest = primary.guest();
    primary.fall_back();
    assert_eq!(guest.current_pick(), DevicePick::Cpu);
    assert_eq!(guest.device().unwrap().fell_back_from.as_deref(), Some("g"));
    let missing = ModelRef {
        id: "small",
        path: "/nonexistent/ggml-small.bin".into(),
    };
    assert!(matches!(guest.load(&missing, 1), Err(EngineError::Load(_))));
    assert_eq!(guest.shared.guests.load(Ordering::SeqCst), 0);
}

#[test]
#[ignore = "needs base weights"]
fn a_retired_state_reports_state_lost_for_every_role() {
    let mut cfg = Config::default();
    if let Ok(dir) = std::env::var("HARK_TEST_MODELS_DIR") {
        cfg.models.extra_dirs = vec![dir];
    }
    let (_, path) = Registry::from_config(&cfg)
        .resolve_installed("base")
        .expect(
            "this test needs the base weights in HARK_TEST_MODELS_DIR (default ~/.config/Wspr/models)",
        );
    let model = ModelRef { id: "base", path };
    let primary = cpu_backend();
    let task = ChunkTask {
        audio: Arc::new(warmup_clip()),
        span: Span {
            start: 0,
            end: 48_000,
        },
        pieces: Arc::default(),
        opts: Arc::default(),
        language: None,
    };
    for backend in [primary.guest(), primary] {
        backend.load(&model, 1).unwrap();
        let loaded = backend.loaded.read().unwrap().clone().unwrap();
        *loaded.states[0].lock().unwrap() = None;
        assert_eq!(
            backend.run(0, &task, &AtomicBool::new(false)).unwrap_err(),
            ChunkFailure::StateLost("state was retired".into())
        );
    }
}
