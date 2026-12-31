use super::*;
use crate::pipeline::Word;

fn seg(id: usize, start: f64, end: f64, text: &str) -> Segment {
    Segment {
        id,
        seek_cs: 0,
        start,
        end,
        text: text.into(),
        tokens: vec![1, 2],
        avg_logprob: -0.25,
        no_speech_prob: 0.01,
        words: vec![Word {
            word: "hi".into(),
            start,
            end,
        }],
    }
}

#[test]
fn srt_cues() {
    let segs = [
        seg(0, 0.0, 4.5, " Hello there."),
        seg(1, 3661.0079, 3662.5, " Bye."),
    ];
    assert_eq!(
        render_srt(&segs),
        "1\n00:00:00,000 --> 00:00:04,500\nHello there.\n\n2\n01:01:01,008 --> 01:01:02,500\nBye.\n\n"
    );
}

#[test]
fn vtt_cues_and_empty_segments_are_skipped() {
    let segs = [
        seg(0, 1.25, 2.0, " One"),
        seg(1, 2.0, 3.0, "  "),
        seg(2, 3.0, 4.0, " Two"),
    ];
    assert_eq!(
        render_vtt(&segs),
        "WEBVTT\n\n00:00:01.250 --> 00:00:02.000\nOne\n\n00:00:03.000 --> 00:00:04.000\nTwo\n\n"
    );
    assert_eq!(render_vtt(&[]), "WEBVTT\n\n");
    assert_eq!(render_srt(&[]), "");
}

/// Apple's system zlib compresses a few bytes differently from stock zlib; the filter only needs the ratio close.
#[cfg(not(target_os = "linux"))]
#[test]
fn compression_ratio_is_close_to_python_zlib() {
    let s = "Ask not what your country can do for you, ask what you can do for your country. "
        .repeat(3)
        + "And so my fellow Americans, the quick brown fox jumps over every lazy dog 12345.";
    let r = compression_ratio(&s);
    assert!((320.0 / 126.0..=320.0 / 122.0).contains(&r), "{r}");
    assert_eq!(compression_ratio(""), 0.0);
}

#[cfg(target_os = "linux")]
#[test]
fn compression_ratio_matches_python_zlib() {
    // python3 zlib.compress gives 123 bytes for these 320 bytes (default level).
    let s = "Ask not what your country can do for you, ask what you can do for your country. "
        .repeat(3)
        + "And so my fellow Americans, the quick brown fox jumps over every lazy dog 12345.";
    assert_eq!(s.len(), 320);
    assert!((compression_ratio(&s) - 320.0 / 123.0).abs() < 1e-12);
    let t = "the quick brown fox ".repeat(6) + "jumps over the lazy dog.";
    assert!((compression_ratio(&t) - 144.0 / 52.0).abs() < 1e-12);
    assert_eq!(compression_ratio(""), 0.0);
}

#[test]
fn verbose_json_key_sets_follow_granularities() {
    let t = Transcription {
        language: Some("en".into()),
        segments: vec![seg(0, 0.0, 1.0, " hi")],
        ..Default::default()
    };
    let keys = |g: &[&str]| -> Vec<String> {
        let g: Vec<String> = g.iter().map(|s| s.to_string()).collect();
        let v = verbose_json(&t, 1.0, 0.0, &g);
        let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
        k.sort();
        k
    };
    let base = ["duration", "language", "task", "text", "usage"];
    let with = |extra: &[&str]| {
        let mut k: Vec<String> = base.iter().chain(extra).map(|s| s.to_string()).collect();
        k.sort();
        k
    };
    assert_eq!(keys(&[]), with(&["segments"]));
    assert_eq!(keys(&["segment"]), with(&["segments"]));
    assert_eq!(keys(&["word"]), with(&["words"]));
    assert_eq!(keys(&["word", "segment"]), with(&["segments", "words"]));
    let v = verbose_json(&t, 1.0, 0.2, &[]);
    assert_eq!(v["language"], "english");
    assert_eq!(v["segments"][0]["temperature"], 0.2);
    assert_eq!(v["usage"]["seconds"], 1.0);
    assert_eq!(v["segments"][0]["seek"], 0);
}

fn trimmed_word(w: &str, start: f64, end: f64) -> Word {
    Word {
        word: w.into(),
        start,
        end,
    }
}

fn turn(slot: u8, start_ms: i64, end_ms: i64) -> Turn {
    Turn {
        slot,
        start_ms,
        end_ms,
    }
}

/// Whisper's real shape: words are trimmed and carry no punctuation, the segment text does.
fn speaker_sample(second_words: Vec<Word>) -> Spoken {
    let mut a = seg(0, 0.0, 3.5, " Are we, we're not allowed. Yes.");
    a.words = vec![
        trimmed_word("Are", 0.0, 0.5),
        trimmed_word("we", 0.5, 1.0),
        trimmed_word("we're", 1.0, 1.5),
        trimmed_word("not", 1.5, 2.0),
        trimmed_word("allowed", 2.0, 2.5),
        trimmed_word("Yes", 3.0, 3.5),
    ];
    let mut b = seg(1, 4.0, 5.0, " And more, please.");
    b.words = second_words;
    let t = Transcription {
        segments: vec![a, b],
        ..Default::default()
    };
    attribute(&t, &[turn(0, 0, 2_600), turn(1, 2_600, 6_000)]).unwrap()
}

fn second_words() -> Vec<Word> {
    vec![
        trimmed_word("And", 4.0, 4.3),
        trimmed_word("more", 4.3, 4.6),
        trimmed_word("please", 4.6, 5.0),
    ]
}

#[test]
fn runs_keep_the_punctuation_and_spacing_of_the_segment_text() {
    let sp = speaker_sample(second_words());
    let t = Transcription::default();
    let d = serde_json::to_value(diarized_json(&t, 6.0, Some(&sp))).unwrap();
    let texts: Vec<&str> = d["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["text"].as_str().unwrap())
        .collect();
    assert_eq!(
        texts,
        ["Are we, we're not allowed.", "Yes.", "And more, please."]
    );
    let speakers: Vec<&str> = d["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["speaker"].as_str().unwrap())
        .collect();
    assert_eq!(speakers, ["A", "B", "B"]);
    assert_eq!(
        render_srt_speakers(&sp),
        "1\n00:00:00,000 --> 00:00:02,500\nA: Are we, we're not allowed.\n\n2\n00:00:03,000 --> 00:00:03,500\nB: Yes.\n\n3\n00:00:04,000 --> 00:00:05,000\nB: And more, please.\n\n"
    );
    assert_eq!(
        render_vtt_speakers(&sp),
        "WEBVTT\n\n00:00:00.000 --> 00:00:02.500\n<v A>Are we, we're not allowed.\n\n00:00:03.000 --> 00:00:03.500\n<v B>Yes.\n\n00:00:04.000 --> 00:00:05.000\n<v B>And more, please.\n\n"
    );
    assert_eq!(
        render_text_speakers(&sp),
        "A: Are we, we're not allowed.\nB: Yes. And more, please."
    );
}

#[test]
fn a_word_missing_from_the_segment_text_keeps_the_punctuation() {
    let mut words = second_words();
    words[1] = trimmed_word("moar", 4.3, 4.6);
    let sp = speaker_sample(words);
    assert_eq!(
        render_text_speakers(&sp),
        "A: Are we, we're not allowed.\nB: Yes. And more, please."
    );
}

#[test]
fn a_segment_without_words_keeps_its_trimmed_text() {
    let mut a = seg(0, 0.0, 2.0, "  Hello, world.  ");
    a.words.clear();
    let t = Transcription {
        segments: vec![a],
        ..Default::default()
    };
    let sp = attribute(&t, &[turn(0, 0, 2_000)]).unwrap();
    assert_eq!(render_text_speakers(&sp), "A: Hello, world.");
}

#[test]
fn language_names() {
    assert_eq!(language_name(Some("fr")), "french");
    assert_eq!(language_name(None), "");
    assert_eq!(language_name(Some("zz")), "");
}

fn located(text: &str, words: &[(&str, &str)]) -> Vec<(String, f64, f64, String)> {
    let mut seg = SpokenSegment {
        text: text.into(),
        words: words
            .iter()
            .enumerate()
            .map(|(i, (w, l))| SpokenWord {
                text: (*w).into(),
                start: i as f64,
                end: i as f64 + 1.0,
                letter: (*l).into(),
                at: None,
            })
            .collect(),
        from_words: true,
    };
    locate_words(&mut seg);
    runs_of(&seg)
        .into_iter()
        .map(|r| (r.letter, r.start, r.end, r.text))
        .collect()
}

fn texts(runs: &[(String, f64, f64, String)]) -> Vec<(&str, &str)> {
    runs.iter().map(|r| (r.0.as_str(), r.3.as_str())).collect()
}

#[test]
fn runs_match_case_insensitively() {
    let w = [
        "you",
        "want",
        "to",
        "integrate",
        "everything",
        "into",
        "one",
        "like",
    ];
    let words: Vec<(&str, &str)> = w.iter().map(|x| (*x, "A")).collect();
    let r = located(" You want to integrate everything into one, like.", &words);
    assert_eq!(
        texts(&r),
        [("A", "You want to integrate everything into one, like.")]
    );
}

#[test]
fn runs_match_only_at_word_boundaries() {
    let all = [
        ("That", "A"),
        ("a", "A"),
        ("bit", "A"),
        ("a", "A"),
        ("test", "A"),
    ];
    let r = located(" That a bit, a test.", &all);
    assert_eq!(texts(&r), [("A", "That a bit, a test.")]);
    let split = [
        ("That", "A"),
        ("a", "A"),
        ("bit", "B"),
        ("a", "A"),
        ("test", "A"),
    ];
    let r = located(" That a bit, a test.", &split);
    assert_eq!(
        texts(&r),
        [("A", "That a"), ("B", "bit,"), ("A", "a test.")]
    );
}

#[test]
fn runs_keep_punctuation_when_a_word_is_missing() {
    let w = [
        ("We", "A"),
        ("have", "A"),
        ("three", "A"),
        ("options", "A"),
        ("right", "A"),
    ];
    let r = located(" We have 3 options, right?", &w);
    assert_eq!(texts(&r), [("A", "We have 3 options, right?")]);
}

#[test]
fn missing_word_that_is_a_whole_run_merges_into_the_previous_run() {
    let w = [("Yes", "A"), ("okey", "B"), ("Go", "A"), ("on", "A")];
    let r = located(" Yes, okay. Go on.", &w);
    assert_eq!(texts(&r), [("A", "Yes, okay. Go on.")]);
    assert_eq!((r[0].1, r[0].2), (0.0, 4.0));
}

#[test]
fn missing_first_run_merges_into_the_next_run() {
    let w = [("hmm", "B"), ("Yes", "A"), ("sure", "A")];
    let r = located(" Yes, sure.", &w);
    assert_eq!(texts(&r), [("A", "Yes, sure.")]);
    assert_eq!((r[0].1, r[0].2), (0.0, 3.0));
}

#[test]
fn nothing_located_falls_back_to_joined_words() {
    let r = located(" ...", &[("alpha", "A"), ("beta", "A")]);
    assert_eq!(texts(&r), [("A", "alpha beta")]);
}

/// Speaker output of one segment whose words, stripped of punctuation, carry these letters.
fn spoken_from(text: &str, words: &[(&str, &str)]) -> Spoken {
    let mut seg = SpokenSegment {
        text: text.into(),
        words: words
            .iter()
            .enumerate()
            .map(|(i, (w, l))| SpokenWord {
                text: (*w).into(),
                start: i as f64,
                end: i as f64 + 1.0,
                letter: (*l).into(),
                at: None,
            })
            .collect(),
        from_words: true,
    };
    locate_words(&mut seg);
    Spoken {
        segments: vec![seg],
    }
}

#[test]
fn symbols_before_the_first_word_reach_every_speaker_format() {
    for (text, words, want) in [
        (
            " -10 degrees tonight.",
            &["10", "degrees", "tonight"][..],
            "-10 degrees tonight.",
        ),
        (
            " $500 is the price.",
            &["500", "is", "the", "price"],
            "$500 is the price.",
        ),
        (
            " \u{bf}C\u{f3}mo est\u{e1}s?",
            &["C\u{f3}mo", "est\u{e1}s"],
            "\u{bf}C\u{f3}mo est\u{e1}s?",
        ),
    ] {
        let words: Vec<(&str, &str)> = words.iter().map(|w| (*w, "A")).collect();
        let sp = spoken_from(text, &words);
        let end = words.len();
        assert_eq!(render_text_speakers(&sp), format!("A: {want}"));
        assert_eq!(
            render_srt_speakers(&sp),
            format!("1\n00:00:00,000 --> 00:00:0{end},000\nA: {want}\n\n")
        );
        assert_eq!(
            render_vtt_speakers(&sp),
            format!("WEBVTT\n\n00:00:00.000 --> 00:00:0{end}.000\n<v A>{want}\n\n")
        );
        let t = Transcription::default();
        let d = serde_json::to_value(diarized_json(&t, 6.0, Some(&sp))).unwrap();
        assert_eq!(d["segments"].as_array().unwrap().len(), 1);
        assert_eq!(d["segments"][0]["text"], want);
    }
}

#[test]
fn a_speaker_change_keeps_the_symbols_with_the_word_they_lead() {
    let w = [("yes", "A"), ("500", "B"), ("really", "A")];
    let r = located(" yes, $500 (really)", &w);
    assert_eq!(texts(&r), [("A", "yes,"), ("B", "$500"), ("A", "(really)")]);
    let w = [("n\u{e9}", "A"), ("500", "B"), ("vraiment", "A")];
    let r = located(" n\u{e9},\u{a0}\u{20ac}500\u{3000}\u{ab}vraiment\u{bb}", &w);
    assert_eq!(
        texts(&r),
        [
            ("A", "n\u{e9},"),
            ("B", "\u{20ac}500"),
            ("A", "\u{ab}vraiment\u{bb}")
        ]
    );
}

#[test]
fn a_speaker_change_inside_a_token_splits_at_the_word() {
    let r = located(
        " oh yes\u{2014}no.",
        &[("oh", "A"), ("yes", "A"), ("no", "B")],
    );
    assert_eq!(texts(&r), [("A", "oh yes\u{2014}"), ("B", "no.")]);
}

#[test]
fn run_texts_joined_by_a_space_are_the_segment_text() {
    let text =
        " \u{2014} -10, $500  (really) \u{bf}C\u{f3}mo\u{a0}est\u{e1}s? \u{ab} oui \u{bb} three.";
    let cores = ["10", "500", "really", "C\u{f3}mo", "est\u{e1}s", "oui", "3"];
    let want = text.split_whitespace().collect::<Vec<_>>().join(" ");
    for mask in 0..1u32 << cores.len() {
        let words: Vec<(&str, &str)> = cores
            .iter()
            .enumerate()
            .map(|(i, w)| (*w, if mask >> i & 1 == 0 { "A" } else { "B" }))
            .collect();
        let joined = located(text, &words)
            .into_iter()
            .map(|r| r.3)
            .collect::<Vec<_>>()
            .join(" ");
        let joined = joined.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(joined, want, "mask {mask:b}");
    }
}

#[test]
fn apostrophe_belongs_to_the_word() {
    let r = located(" We're done.", &[("we're", "A"), ("done", "A")]);
    assert_eq!(texts(&r), [("A", "We're done.")]);
}
