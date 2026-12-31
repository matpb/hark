use super::*;
use std::time::{Duration, Instant};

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

fn tok(id: i32, text: &str, t0: i64, t1: i64, t_dtw: i64) -> TokenInfo {
    TokenInfo {
        id,
        bytes: text.as_bytes().to_vec(),
        t0,
        t1,
        t_dtw,
        plog: -0.5,
    }
}

#[test]
fn fixed_plan_is_contiguous_and_absorbs_a_short_tail() {
    assert!(plan_fixed_chunks(MIN_CHUNK - 1).is_empty());
    assert_eq!(plan_fixed_chunks(MIN_CHUNK).len(), 1);
    let total = 2 * MAX_CHUNK + 40 * SR;
    let plan = plan_fixed_chunks(total);
    assert_eq!(plan.len(), 3);
    assert_eq!(plan[0].start, 0);
    assert_eq!(plan.last().unwrap().end, total);
    for w in plan.windows(2) {
        assert_eq!(w[0].end, w[1].start);
    }
    let plan = plan_fixed_chunks(MAX_CHUNK + 500);
    assert_eq!(plan.len(), 1, "a tail under 1 s joins the last chunk");
    assert_eq!(plan[0].end, MAX_CHUNK + 500);
}

fn cs(secs: f32) -> f32 {
    secs * 100.0
}

#[test]
fn vad_regions_are_padded_and_clamped() {
    let total = 10 * SR;
    let c = plan_vad_chunks(&[(cs(0.05), cs(2.0)), (cs(9.9), cs(10.0))], total);
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].start, 0);
    assert_eq!(c[0].end, total);
    let c = plan_vad_chunks(&[(cs(3.0), cs(4.5))], total);
    assert_eq!(
        c,
        vec![Span {
            start: 3 * SR - VAD_PAD,
            end: 4 * SR + SR / 2 + VAD_PAD
        }]
    );
}

#[test]
fn vad_gaps_under_two_seconds_merge_and_over_stay_split() {
    let total = 60 * SR;
    let merged = plan_vad_chunks(&[(cs(1.0), cs(3.0)), (cs(4.5), cs(6.0))], total);
    assert_eq!(merged.len(), 1);
    let rr = &[(cs(1.0), cs(3.0)), (cs(9.0), cs(11.0))];
    let grouped = plan_vad_chunks(rr, total);
    assert_eq!(grouped.len(), 1, "split regions still group into one chunk");
    assert_eq!(grouped[0].start, SR - VAD_PAD);
    assert_eq!(grouped[0].end, 11 * SR + VAD_PAD);
}

#[test]
fn vad_groups_up_to_120_seconds_then_starts_a_new_chunk() {
    let total = 400 * SR;
    let regions = [
        (cs(10.0), cs(20.0)),
        (cs(100.0), cs(110.0)),
        (cs(140.0), cs(150.0)),
        (cs(300.0), cs(310.0)),
    ];
    let c = plan_vad_chunks(&regions, total);
    assert_eq!(c.len(), 3);
    assert!(c.iter().all(|s| s.len() <= MAX_CHUNK));
    assert_eq!(c[0].start, 10 * SR - VAD_PAD);
    assert_eq!(c[0].end, 110 * SR + VAD_PAD);
    assert_eq!(c[1].start, 140 * SR - VAD_PAD);
}

#[test]
fn vad_region_over_120_seconds_is_split_at_hard_boundaries() {
    let total = 400 * SR;
    let c = plan_vad_chunks(&[(cs(10.0), cs(300.0))], total);
    assert_eq!(c.len(), 3);
    assert!(c.iter().all(|s| s.len() <= MAX_CHUNK));
    assert_eq!(c[1].start, c[0].end);
    assert_eq!(c[2].start, c[1].end);
    assert_eq!(c[2].end, 300 * SR + VAD_PAD);
}

#[test]
fn vad_no_regions_or_tiny_chunks_plan_nothing() {
    assert!(plan_vad_chunks(&[], 10 * SR).is_empty());
    assert_eq!(plan_vad_chunks(&[(cs(1.0), cs(1.2))], 10 * SR).len(), 1);
    assert!(plan_vad_chunks(&[(f32::NAN, 5.0), (5.0, f32::INFINITY)], 10 * SR).is_empty());
    assert!(plan_vad_chunks(&[(cs(5.0), cs(4.0))], 10 * SR).is_empty());
}

#[test]
fn window_plan_advance_drops_the_tail_and_respects_the_minimum() {
    let mut segs = vec![
        seg(0.0, 50.0, "a"),
        seg(50.0, 100.0, "b"),
        seg(100.0, 119.0, "c"),
    ];
    let adv = plan_advance(&mut segs, 0.0, MAX_CHUNK, false, MIN_ADVANCE);
    assert_eq!(segs.len(), 2);
    assert_eq!(adv, 100 * SR);
    let mut segs = vec![seg(0.0, 5.0, "a"), seg(6.0, 9.0, "b")];
    assert_eq!(
        plan_advance(&mut segs, 0.0, MAX_CHUNK, false, MIN_ADVANCE),
        MIN_ADVANCE
    );
    let mut segs = vec![seg(0.0, 5.0, "a"), seg(6.0, 9.0, "b")];
    assert_eq!(
        plan_advance(&mut segs, 0.0, MAX_CHUNK, true, MIN_ADVANCE),
        MAX_CHUNK
    );
    assert_eq!(segs.len(), 2);
    let mut one = vec![seg(0.0, 100.0, "a")];
    assert_eq!(
        plan_advance(&mut one, 0.0, MAX_CHUNK, false, MIN_ADVANCE),
        MAX_CHUNK
    );
    let mut segs = vec![seg(0.0, 1.0, "a"), seg(500.0, 501.0, "b")];
    assert_eq!(plan_advance(&mut segs, 0.0, 16_000, false, 0), 16_000);
}

#[test]
fn window_last_absorbs_a_short_remainder() {
    assert!(window_is_last(MAX_CHUNK, 0));
    assert!(window_is_last(MAX_CHUNK + MIN_CHUNK, 0));
    assert!(!window_is_last(MAX_CHUNK + MIN_CHUNK + 1, 0));
}

fn words_count(t: &str) -> usize {
    t.split_whitespace().count()
}

#[test]
fn initial_prompt_orders_terms_before_the_request_prompt() {
    let big = usize::MAX;
    assert_eq!(
        build_initial_prompt(&[], &[], None, PromptStyle::List, big, &words_count).unwrap(),
        None
    );
    assert_eq!(
        build_initial_prompt(&[], &[], Some("  "), PromptStyle::List, big, &words_count).unwrap(),
        None
    );
    assert_eq!(
        build_initial_prompt(
            &[],
            &[],
            Some("hello"),
            PromptStyle::List,
            big,
            &words_count
        )
        .unwrap()
        .as_deref(),
        Some("hello")
    );
    let terms = vec!["Kubernetes".to_string(), "Grafana".to_string()];
    assert_eq!(
        build_initial_prompt(
            &terms,
            &[],
            Some("hello"),
            PromptStyle::List,
            big,
            &words_count
        )
        .unwrap()
        .as_deref(),
        Some("Kubernetes, Grafana hello")
    );
    assert_eq!(
        build_initial_prompt(&terms, &[], None, PromptStyle::List, big, &words_count)
            .unwrap()
            .as_deref(),
        Some("Kubernetes, Grafana")
    );
}

#[test]
fn initial_prompt_drops_terms_from_the_end_and_keeps_the_request_whole() {
    let terms: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
    let p = |limit, req| {
        build_initial_prompt(&terms, &[], req, PromptStyle::List, limit, &words_count).unwrap()
    };
    assert_eq!(p(4, None).as_deref(), Some("a, b, c, d"));
    assert_eq!(p(3, None).as_deref(), Some("a, b, c"));
    assert_eq!(p(1, None).as_deref(), Some("a"));
    assert_eq!(p(0, None), None);
    assert_eq!(p(6, Some("x y")).as_deref(), Some("a, b, c, d x y"));
    assert_eq!(p(5, Some("x y")).as_deref(), Some("a, b, c x y"));
    assert_eq!(p(2, Some("x y")).as_deref(), Some("x y"));
    assert_eq!(
        p(1, Some("one two three four")).as_deref(),
        Some("one two three four"),
        "an oversized request prompt is kept whole"
    );
}

#[test]
fn words_split_on_leading_space_and_skip_special_tokens() {
    let toks = [
        tok(50_258, "[_BEG_]", 0, 0, -1),
        tok(1, " Hel", 0, 10, 4),
        tok(2, "lo", 10, 20, 12),
        tok(3, ",", 20, 22, 21),
        tok(4, " world", 22, 50, 30),
        tok(5, ".", 50, 52, 51),
        tok(50_500, "[_TT_100]", 0, 0, -1),
    ];
    let w = words_from_tokens(&toks, 50_256, false, 10.0, 11.0);
    assert_eq!(w.len(), 2);
    assert_eq!(w[0].word, "Hello");
    assert!((w[0].start - 10.0).abs() < 1e-9 && (w[0].end - 10.22).abs() < 1e-9);
    assert_eq!(w[1].word, "world");
    assert!((w[1].end - 10.52).abs() < 1e-9);
    let w = words_from_tokens(&toks, 50_256, true, 0.0, 1.0);
    assert!((w[0].start - 0.04).abs() < 1e-9);
    assert!((w[1].start - 0.30).abs() < 1e-9);
}

#[test]
fn words_clamp_order_and_drop_pure_punctuation() {
    let toks = [
        tok(1, " a", 50, 40, -1),
        tok(2, " ...", 41, 42, -1),
        tok(3, " b", 10, 12, 5),
    ];
    let w = words_from_tokens(&toks, 50_256, false, 0.0, 1.0);
    assert_eq!(w.len(), 2);
    assert!(w[0].end >= w[0].start);
    assert!(w[1].start >= w[0].start);
    assert!(w[1].end >= w[1].start);
}

#[test]
fn words_join_bytes_of_a_split_utf8_character() {
    let bytes = "é".as_bytes();
    let toks = [
        TokenInfo {
            id: 1,
            bytes: b" caf".to_vec(),
            t0: 0,
            t1: 5,
            t_dtw: -1,
            plog: 0.0,
        },
        TokenInfo {
            id: 2,
            bytes: vec![bytes[0]],
            t0: 5,
            t1: 6,
            t_dtw: -1,
            plog: 0.0,
        },
        TokenInfo {
            id: 3,
            bytes: vec![bytes[1]],
            t0: 6,
            t1: 8,
            t_dtw: -1,
            plog: 0.0,
        },
    ];
    let w = words_from_tokens(&toks, 50_256, false, 0.0, 1.0);
    assert_eq!(w.len(), 1);
    assert_eq!(w[0].word, "café");
}

#[test]
fn punctuation_strip_handles_unicode_and_keeps_inner_apostrophes() {
    assert_eq!(strip_punct("\u{201C}don't!\u{201D}"), "don't");
    assert_eq!(strip_punct("\u{00BF}que?"), "que");
    assert_eq!(strip_punct("..."), "");
    assert_eq!(strip_punct("\u{3002}"), "");
}

#[test]
fn mean_logprob_ignores_special_tokens() {
    let toks = [
        tok(1, "a", 0, 1, 0),
        tok(2, "b", 0, 1, 0),
        tok(60_000, "x", 0, 1, 0),
    ];
    assert!((mean_logprob(&toks, 50_256) + 0.5).abs() < 1e-9);
    assert_eq!(mean_logprob(&[], 50_256), 0.0);
}

fn words_to_segments(text: &str) -> Vec<Segment> {
    text.split_whitespace()
        .enumerate()
        .map(|(i, w)| seg(i as f64, i as f64 + 1.0, w))
        .collect()
}

#[test]
fn guard_catches_the_463x_runaway() {
    let phrase = "And then I'll just go through the data. ";
    let segs = words_to_segments(&format!("intro {} tail", phrase.repeat(463)));
    let (out, reps) = guard_repetitions(segs);
    assert_eq!(reps.len(), 1);
    assert_eq!(reps[0].count, 463);
    assert_eq!(reps[0].phrase_words, 8);
    assert_eq!(reps[0].dropped_words, 8 * 462);
    let text: Vec<&str> = out.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(text.first(), Some(&"intro"));
    assert_eq!(text.last(), Some(&"tail"));
    assert_eq!(out.len(), 2 + 8);
}

#[test]
fn guard_catches_the_59x_runaway() {
    let phrase = "I'm going to go ahead and do that. And then ";
    let (_, reps) = guard_repetitions(words_to_segments(&phrase.repeat(59)));
    assert_eq!(reps.len(), 1);
    assert_eq!(reps[0].count, 59);
    assert_eq!(reps[0].phrase_words, 10);
}

#[test]
fn guard_catches_a_single_token_stutter() {
    let (_, reps) = guard_repetitions(words_to_segments(&"[: ".repeat(31)));
    assert_eq!(reps.len(), 1);
    assert_eq!(reps[0].count, 31);
}

#[test]
fn guard_collapses_three_copies_of_a_seven_word_phrase() {
    let phrase = " et moi, c'est un école de travail.";
    let segs = vec![
        seg(0.0, 3.0, phrase),
        seg(3.0, 6.0, phrase),
        seg(6.0, 9.0, phrase),
    ];
    let (out, reps) = guard_repetitions(segs);
    assert_eq!(
        reps,
        vec![RepetitionReport {
            count: 3,
            phrase_words: 7,
            dropped_words: 14,
            start: 0.0,
            end: 9.0,
        }]
    );
    let joined: String = out.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(joined, " et moi, c'est un école de travail.");
}

#[test]
fn guard_collapses_the_live_dictation_loop() {
    let looped =
        " et moi, c'est un école de travail. C'est un école de travail. C'est un école de travail.";
    let (out, reps) = guard_repetitions(vec![seg(0.0, 21.6, looped)]);
    assert_eq!(reps.len(), 1, "{reps:?}");
    assert_eq!(
        (reps[0].count, reps[0].phrase_words, reps[0].dropped_words),
        (3, 5, 10)
    );
    assert_eq!(out[0].text, " et moi, c'est un école de travail.");
}

#[test]
fn guard_leaves_two_copies_of_a_seven_word_phrase_alone() {
    let phrase = " et moi, c'est un école de travail.";
    let segs = vec![seg(0.0, 3.0, phrase), seg(3.0, 6.0, phrase)];
    let (out, reps) = guard_repetitions(segs.clone());
    assert!(reps.is_empty(), "{reps:?}");
    assert_eq!(out, segs);
}

#[test]
fn guard_leaves_three_copies_of_a_four_word_phrase_alone() {
    let phrase = " je pense que oui";
    let segs = vec![
        seg(0.0, 1.0, phrase),
        seg(1.0, 2.0, phrase),
        seg(2.0, 3.0, phrase),
    ];
    let (out, reps) = guard_repetitions(segs.clone());
    assert!(reps.is_empty(), "{reps:?}");
    assert_eq!(out, segs);
}

#[test]
fn four_word_phrases_still_need_five_copies() {
    let (_, reps) = guard_repetitions(words_to_segments(&"je pense que oui ".repeat(4)));
    assert!(reps.is_empty(), "{reps:?}");
    let (_, reps) = guard_repetitions(words_to_segments(&"je pense que oui ".repeat(5)));
    assert_eq!(reps.len(), 1);
    assert_eq!(reps[0].count, 5);
    assert_eq!(reps[0].phrase_words, 4);
    assert_eq!(reps[0].dropped_words, 16);
}

#[test]
fn guard_collapses_three_copies_of_a_five_word_phrase() {
    let text = "alpha bravo charlie delta echo ".repeat(3);
    let (_, reps) = guard_repetitions(words_to_segments(&text));
    assert_eq!(reps.len(), 1);
    assert_eq!(reps[0].count, 3);
    assert_eq!(reps[0].phrase_words, 5);
    assert_eq!(reps[0].dropped_words, 10);
}

#[test]
fn guard_collapses_three_copies_of_a_twelve_word_phrase() {
    let phrase = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima ";
    let (_, reps) = guard_repetitions(words_to_segments(&phrase.repeat(3)));
    assert_eq!(reps.len(), 1);
    assert_eq!(reps[0].count, 3);
    assert_eq!(reps[0].phrase_words, 12);
    assert_eq!(reps[0].dropped_words, 24);
}

#[test]
fn guard_leaves_three_copies_of_a_thirteen_word_phrase_alone() {
    let phrase = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike ";
    let (_, reps) = guard_repetitions(words_to_segments(&phrase.repeat(3)));
    assert!(reps.is_empty(), "{reps:?}");
}

#[test]
fn guard_leaves_natural_speech_repetition_alone() {
    for natural in [
        "Thank you. Thank you. Thank you. Thank you. Thank you.",
        "okay, okay, okay, okay, okay,",
        "Yeah. Yeah. Yeah. Yeah. Yeah.",
        "yeah yeah yeah",
        "no no no no",
    ] {
        let (out, reps) = guard_repetitions(words_to_segments(natural));
        assert!(reps.is_empty(), "false positive on {natural:?}: {reps:?}");
        assert_eq!(out.len(), natural.split_whitespace().count());
    }
}

#[test]
fn guard_is_case_and_punctuation_insensitive() {
    let (_, reps) = guard_repetitions(words_to_segments("go. Go, GO! go go go go go go go go"));
    assert_eq!(reps.len(), 1);
}

#[test]
fn guard_is_a_no_op_on_a_clean_transcript() {
    let segs = vec![seg(0.0, 1.0, " hello"), seg(1.0, 2.0, " world")];
    let (out, reps) = guard_repetitions(segs.clone());
    assert_eq!(out, segs);
    assert!(reps.is_empty());
}

#[test]
fn guard_reports_the_span_and_removes_emptied_segments_and_their_words() {
    let mut segs = words_to_segments(&"alpha beta ".repeat(12));
    for s in &mut segs {
        s.words = vec![Word {
            word: s.text.clone(),
            start: s.start,
            end: s.end,
        }];
    }
    let (out, reps) = guard_repetitions(segs);
    assert_eq!(reps[0].start, 0.0);
    assert!(reps[0].end > reps[0].start);
    assert_eq!(out.len(), 2);
    assert_eq!(out.iter().map(|s| s.words.len()).sum::<usize>(), 2);
}

#[test]
fn guard_trims_words_inside_a_partly_dropped_segment() {
    let body = "go ".repeat(12);
    let text = format!(" intro {body}tail");
    let words: Vec<Word> = text
        .split_whitespace()
        .enumerate()
        .map(|(i, w)| Word {
            word: w.into(),
            start: i as f64,
            end: i as f64 + 0.5,
        })
        .collect();
    let mut s = seg(0.0, 20.0, &text);
    s.words = words;
    let (out, reps) = guard_repetitions(vec![s]);
    assert_eq!(reps.len(), 1);
    assert_eq!(out[0].text, " intro go tail");
    let kept: Vec<&str> = out[0].words.iter().map(|w| w.word.as_str()).collect();
    assert_eq!(kept, vec!["intro", "go", "tail"]);
}

#[test]
fn guard_stays_linear_on_a_large_transcript() {
    let segs = words_to_segments(&"lorem ipsum dolor sit amet ".repeat(56_000));
    let started = Instant::now();
    let (_, reps) = guard_repetitions(segs);
    assert!(!reps.is_empty());
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn word_ends_follow_the_jfk_like_rule() {
    let toks = [
        tok(1, " And", 40, 51, 51),
        tok(2, " so", 60, 60, 90),
        tok(3, " my", 95, 130, 100),
        tok(4, " fellow", 105, 104, 110),
        tok(5, " Americans", 120, 120, 150),
    ];
    let w = words_from_tokens(&toks, 50_256, true, 0.0, 2.0);
    let times: Vec<(f64, f64)> = w.iter().map(|w| (w.start, w.end)).collect();
    assert_eq!(
        times,
        vec![
            (0.51, 0.90),
            (0.90, 1.00),
            (1.00, 1.10),
            (1.10, 1.50),
            (1.50, 2.0)
        ]
    );
    for pair in w.windows(2) {
        assert!(pair[1].start >= pair[0].start);
        assert!(pair[0].end <= pair[1].start + 1e-9);
    }
}

#[test]
fn word_end_keeps_a_real_t1_and_the_last_word_a_nonzero_t1() {
    let toks = [tok(1, " one", 0, 40, 0), tok(2, " two", 60, 90, 60)];
    let w = words_from_tokens(&toks, 50_256, true, 0.0, 5.0);
    assert!((w[0].end - 0.40).abs() < 1e-9);
    assert!((w[1].end - 0.90).abs() < 1e-9);
}

#[test]
fn a_short_chunk_is_widened_to_one_second_centered_on_the_speech() {
    let total = 60 * SR;
    let c = plan_vad_chunks(&[(cs(30.0), cs(30.3))], total);
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].len(), MIN_CHUNK);
    let mid = (c[0].start + c[0].end) / 2;
    assert!(mid.abs_diff(30 * SR + SR * 3 / 20) <= 1, "{c:?}");
}

#[test]
fn a_widened_chunk_is_clamped_to_the_buffer() {
    let total = 10 * SR;
    let head = plan_vad_chunks(&[(cs(0.0), cs(0.1))], total);
    assert_eq!(
        head,
        vec![Span {
            start: 0,
            end: MIN_CHUNK
        }]
    );
    let tail = plan_vad_chunks(&[(cs(9.95), cs(10.0))], total);
    assert_eq!(
        tail,
        vec![Span {
            start: total - MIN_CHUNK,
            end: total
        }]
    );
}

#[test]
fn audio_under_one_second_plans_nothing() {
    assert!(plan_vad_chunks(&[(cs(0.1), cs(0.5))], SR - 1).is_empty());
    assert_eq!(plan_vad_chunks(&[(cs(0.1), cs(0.5))], SR).len(), 1);
}

#[test]
fn a_widened_chunk_that_would_overlap_a_neighbour_is_dropped() {
    let total = 400 * SR;
    let c = plan_vad_chunks(&[(cs(10.0), cs(130.4)), (cs(130.5), cs(131.0))], total);
    assert!(c.iter().all(|s| s.len() >= MIN_CHUNK));
    assert!(c.windows(2).all(|p| p[0].end <= p[1].start), "{c:?}");
}

#[test]
fn finalize_renumbers_ids_and_orders_words() {
    let mut a = seg(0.0, 1.0, " one");
    a.words = vec![Word {
        word: "one".into(),
        start: 5.0,
        end: 6.0,
    }];
    let mut b = seg(1.0, 2.0, " two");
    b.words = vec![Word {
        word: "two".into(),
        start: 1.0,
        end: 0.5,
    }];
    let (out, reps) = finalize_segments(vec![a, b]);
    assert!(reps.is_empty());
    assert_eq!(out.iter().map(|s| s.id).collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!(out[1].words[0].start, 5.0);
    assert!(out[1].words[0].end >= 5.0);
}

/// A segment whose words are (text, start, end); its text is the words joined by spaces.
fn timed(words: &[(&str, f64, f64)]) -> Segment {
    let start = words.first().map_or(0.0, |w| w.1);
    let end = words.last().map_or(0.0, |w| w.2);
    let text = words.iter().map(|w| w.0).collect::<Vec<_>>().join(" ");
    Segment {
        words: words
            .iter()
            .map(|&(w, s, e)| Word {
                word: w.into(),
                start: s,
                end: e,
            })
            .collect(),
        ..seg(start, end, &text)
    }
}

fn same_time(t: f64, n: usize) -> Vec<(&'static str, f64, f64)> {
    vec![("word", t, t); n]
}

#[test]
fn collapsed_runs_match_the_contract_examples() {
    let m = COLLAPSED_MIN_WORDS;
    assert_eq!(
        collapsed_runs(&[timed(&same_time(5.0, 10))], m),
        vec![(5.0, 10)]
    );
    assert!(collapsed_runs(&[timed(&same_time(5.0, 7))], m).is_empty());
    let spaced: Vec<_> = (0..20)
        .map(|k| {
            let s = k as f64 * 0.3;
            ("word", s, s + 0.25)
        })
        .collect();
    assert!(collapsed_runs(&[timed(&spaced)], m).is_empty());
    let mut words: Vec<(&str, f64, f64)> =
        (0..5).map(|k| ("ok", k as f64, k as f64 + 0.5)).collect();
    words.extend(same_time(5.0, 9));
    words.extend((6..9).map(|k| ("ok", k as f64, k as f64 + 0.5)));
    assert_eq!(collapsed_runs(&[timed(&words)], m), vec![(5.0, 9)]);
}

#[test]
fn collapsed_runs_keep_a_span_of_exactly_a_tenth_and_drop_anything_longer() {
    let m = COLLAPSED_MIN_WORDS;
    let edge: Vec<_> = (0..8).map(|_| ("edge", 5.0, 5.1)).collect();
    assert_eq!(collapsed_runs(&[timed(&edge)], m), vec![(5.0, 8)]);
    let mut past: Vec<_> = (0..7).map(|_| ("past", 5.0, 5.1)).collect();
    past.push(("past", 5.0, 5.11));
    assert!(collapsed_runs(&[timed(&past)], m).is_empty());
}

#[test]
fn collapsed_runs_are_maximal_and_cross_segment_boundaries() {
    let m = COLLAPSED_MIN_WORDS;
    assert_eq!(
        collapsed_runs(&[timed(&same_time(5.0, 16))], m),
        vec![(5.0, 16)]
    );
    let two: Vec<_> = same_time(5.0, 8)
        .into_iter()
        .chain(same_time(9.0, 8))
        .collect();
    assert_eq!(collapsed_runs(&[timed(&two)], m), vec![(5.0, 8), (9.0, 8)]);
    let split = [timed(&same_time(5.0, 4)), timed(&same_time(5.0, 4))];
    assert_eq!(collapsed_runs(&split, m), vec![(5.0, 8)]);
}

#[test]
fn collapsed_runs_handle_empty_and_huge_input() {
    let m = COLLAPSED_MIN_WORDS;
    assert!(collapsed_runs(&[], m).is_empty());
    assert!(collapsed_runs(&[seg(0.0, 1.0, "no words")], m).is_empty());
    assert_eq!(
        collapsed_runs(&[timed(&same_time(5.0, 8000))], m),
        vec![(5.0, 8000)]
    );
    let spaced: Vec<_> = (0..8000)
        .map(|k| ("ok", k as f64, k as f64 + 0.5))
        .collect();
    assert!(collapsed_runs(&[timed(&spaced)], m).is_empty());
}

#[test]
fn collapsed_runs_take_the_minimum_as_an_argument() {
    assert_eq!(
        collapsed_runs(&[timed(&same_time(5.0, 3))], COLLAPSED_REPAIR_MIN_WORDS),
        vec![(5.0, 3)]
    );
    assert!(collapsed_runs(&[timed(&same_time(5.0, 3))], COLLAPSED_MIN_WORDS).is_empty());
}

#[test]
fn damage_counts_collapsed_words_and_words_the_guard_drops() {
    assert_eq!(damage(&[]), 0);
    let clean = [timed(&[("a", 0.0, 0.5), ("b", 1.0, 1.5)])];
    assert_eq!(damage(&clean), 0);
    let repeated: Vec<_> = (0..12).map(|k| ("go", k as f64, k as f64 + 0.5)).collect();
    assert_eq!(damage(&[timed(&repeated)]), 11, "12 repeats keep one");
    assert_eq!(damage(&[timed(&same_time(50.0, 8))]), 8);
    let both = [timed(&repeated), timed(&same_time(50.0, 8))];
    assert_eq!(damage(&both), 19);
}

fn plain(words: &[&str]) -> Vec<Word> {
    words
        .iter()
        .map(|w| Word {
            word: (*w).into(),
            start: 0.0,
            end: 0.0,
        })
        .collect()
}

#[test]
fn junction_overlap_matches_normalized_words_and_takes_the_longest() {
    assert_eq!(
        junction_overlap(&plain(&["logs,", "and"]), &plain(&["and", "create", "a"])),
        1
    );
    assert_eq!(
        junction_overlap(
            &plain(&["fully", "resolved."]),
            &plain(&["Fully", "resolved", "And"])
        ),
        2
    );
    assert_eq!(junction_overlap(&plain(&["one"]), &plain(&["two"])), 0);
    assert_eq!(
        junction_overlap(&plain(&["a", "b", "a"]), &plain(&["a", "b", "a", "c"])),
        3
    );
    assert_eq!(
        junction_overlap(&plain(&["x", "a"]), &plain(&["a", "x", "a"])),
        1
    );
}

#[test]
fn junction_overlap_edges() {
    assert_eq!(junction_overlap(&[], &plain(&["a"])), 0);
    assert_eq!(junction_overlap(&plain(&["a"]), &[]), 0);
    assert_eq!(
        junction_overlap(&plain(&["..."]), &plain(&["--"])),
        0,
        "empty forms never match"
    );
    assert_eq!(
        junction_overlap(&plain(&["ok", "..."]), &plain(&["...", "go"])),
        0
    );
    let long = vec!["la"; 8];
    assert_eq!(
        junction_overlap(&plain(&long), &plain(&long)),
        6,
        "capped at 6"
    );
    let big: Vec<String> = (0..100_000).map(|i| format!("w{i}")).collect();
    let big_words: Vec<Word> = plain(&big.iter().map(String::as_str).collect::<Vec<_>>());
    assert_eq!(junction_overlap(&big_words, &big_words[99_997..]), 3);
}

#[test]
fn drop_collapsed_tail_removes_a_tail_run_and_keeps_normal_words() {
    let normal: Vec<(&str, f64, f64)> = (0..20).map(|k| ("ok", k as f64, k as f64 + 0.5)).collect();
    let segs = vec![timed(&normal), timed(&same_time(19.9, 27))];
    let (out, n) = drop_collapsed_tail(segs, 20.0);
    assert_eq!(n, 27);
    assert_eq!(out, vec![timed(&normal)]);
}

#[test]
fn drop_collapsed_tail_keeps_a_run_before_the_tail_window() {
    let segs = vec![timed(&same_time(10.0, 27))];
    let (out, n) = drop_collapsed_tail(segs.clone(), 20.0);
    assert_eq!(n, 0);
    assert_eq!(out, segs);
}

#[test]
fn drop_collapsed_tail_keeps_a_seven_word_tail_run() {
    let segs = vec![timed(&same_time(19.9, 7))];
    let (out, n) = drop_collapsed_tail(segs.clone(), 20.0);
    assert_eq!(n, 0, "tail drops need {COLLAPSED_MIN_WORDS} words");
    assert_eq!(out, segs);
}

#[test]
fn drop_collapsed_tail_rebuilds_the_text_of_a_partly_dropped_segment() {
    let mut words: Vec<(&str, f64, f64)> =
        vec![("one", 1.0, 1.5), ("two", 2.0, 2.5), ("three", 3.0, 3.5)];
    words.extend(same_time(19.9, 27));
    let mut mixed = timed(&words);
    mixed.text = format!(" {}", mixed.text);
    let (out, n) = drop_collapsed_tail(vec![mixed], 20.0);
    assert_eq!(n, 27);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, " one two three", "leading space kept");
    assert_eq!(out[0].end, 3.5, "end is the last kept word's end");
    assert_eq!(out[0].words.len(), 3);
}

fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32).collect()
}

fn span(start: usize, end: usize) -> Span {
    Span { start, end }
}

/// Compacted length by brute force: piece lengths plus each gap kept up to 2 * GAP_KEEP.
fn compacted_len(pieces: &[Span]) -> usize {
    let mut n = 0;
    for (i, p) in pieces.iter().enumerate() {
        n += p.len();
        if i > 0 {
            n += (p.start - pieces[i - 1].end).min(2 * GAP_KEEP);
        }
    }
    n
}

fn assert_secs(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
}

fn secs(samples: usize) -> f64 {
    samples as f64 / SR as f64
}

/// Original sample of compacted sample `c` for the fixture pieces [0, 16000) and
/// [80000, 96000) with kept gap sides `k`; an independent statement of the mapping.
fn orig_of(c: usize, k: usize) -> usize {
    let head_end = 16_000 + k;
    let tail_end = 16_000 + 2 * k;
    if c < head_end {
        c
    } else if c < tail_end {
        80_000 - k + (c - head_end)
    } else {
        80_000 + (c - tail_end)
    }
}

/// Pieces [0, 1 s) and [5 s, 6 s) of a 6.25 s ramp: a 4 s gap, compacted to 2 * GAP_KEEP.
fn long_gap_map() -> Vec<MapEntry> {
    compact(&ramp(100_000), &[span(0, 16_000), span(80_000, 96_000)]).map
}

#[test]
fn compact_keeps_the_head_and_tail_of_a_long_gap() {
    let k = GAP_KEEP;
    let audio = ramp(100_000);
    let c = compact(&audio, &[span(0, 16_000), span(80_000, 96_000)]);
    assert_eq!(c.audio.len(), 32_000 + 2 * k);
    assert_eq!(
        c.map,
        vec![
            MapEntry {
                comp: 0,
                orig: 0,
                len: 16_000
            },
            MapEntry {
                comp: 16_000,
                orig: 16_000,
                len: k
            },
            MapEntry {
                comp: 16_000 + k,
                orig: 80_000 - k,
                len: k
            },
            MapEntry {
                comp: 16_000 + 2 * k,
                orig: 80_000,
                len: 16_000
            },
        ]
    );
    let want: Vec<f32> = (0..16_000)
        .chain(16_000..16_000 + k)
        .chain(80_000 - k..80_000)
        .chain(80_000..96_000)
        .map(|i| i as f32)
        .collect();
    assert_eq!(c.audio, want);
}

#[test]
fn compact_keeps_a_short_gap_whole() {
    let k = GAP_KEEP;
    let audio = ramp(32_000 + k);
    let c = compact(&audio, &[span(0, 16_000), span(16_000 + k, 32_000 + k)]);
    assert_eq!(c.audio.len(), 32_000 + k);
    assert_eq!(
        c.map,
        vec![
            MapEntry {
                comp: 0,
                orig: 0,
                len: 16_000
            },
            MapEntry {
                comp: 16_000,
                orig: 16_000,
                len: k
            },
            MapEntry {
                comp: 16_000 + k,
                orig: 16_000 + k,
                len: 16_000
            },
        ]
    );
}

#[test]
fn compact_switches_to_two_halves_just_past_the_whole_gap_limit() {
    let k = GAP_KEEP;
    let audio = ramp(32_001 + 2 * k);
    let whole = compact(
        &audio,
        &[span(0, 16_000), span(16_000 + 2 * k, 32_000 + 2 * k)],
    );
    assert_eq!(
        whole.map.len(),
        3,
        "a gap of exactly 2 * GAP_KEEP is kept whole"
    );
    assert_eq!(
        whole.map[1],
        MapEntry {
            comp: 16_000,
            orig: 16_000,
            len: 2 * k
        }
    );
    let split = compact(
        &audio,
        &[span(0, 16_000), span(16_001 + 2 * k, 32_001 + 2 * k)],
    );
    assert_eq!(
        split.map,
        vec![
            MapEntry {
                comp: 0,
                orig: 0,
                len: 16_000
            },
            MapEntry {
                comp: 16_000,
                orig: 16_000,
                len: k
            },
            MapEntry {
                comp: 16_000 + k,
                orig: 16_001 + k,
                len: k
            },
            MapEntry {
                comp: 16_000 + 2 * k,
                orig: 16_001 + 2 * k,
                len: 16_000
            },
        ]
    );
}

#[test]
fn compact_of_one_piece_or_none() {
    let audio = ramp(50_000);
    let one = compact(&audio, &[span(1_000, 1_500)]);
    assert_eq!(
        one.map,
        vec![MapEntry {
            comp: 0,
            orig: 1_000,
            len: 500
        }]
    );
    let want: Vec<f32> = (1_000..1_500).map(|i| i as f32).collect();
    assert_eq!(one.audio, want);
    let none = compact(&audio, &[]);
    assert!(none.audio.is_empty() && none.map.is_empty());
}

#[test]
fn map_time_matches_the_contract_examples() {
    let k = GAP_KEEP;
    let map = long_gap_map();
    let at = |c: usize| map_time(&map, secs(c));
    assert_secs(at(0), 0.0);
    assert_secs(at(SR / 2), 0.5);
    assert_secs(at(16_000 + k / 2), secs(16_000 + k / 2));
    assert_secs(at(16_000 + k), secs(80_000 - k));
    assert_secs(at(16_000 + k + k / 2), secs(80_000 - k + k / 2));
    assert_secs(at(16_000 + 2 * k + 1_600), 5.1);
    assert_secs(at(32_000 + 2 * k), 6.0);
    assert_secs(at(32_000 + 2 * k + SR), 6.0);
    assert_secs(map_time(&[], 1.0), 0.0);
    for c in 0..=32_000 + 2 * k {
        assert_secs(at(c), secs(orig_of(c, k)));
    }
}

#[test]
fn map_time_never_goes_back() {
    let map = long_gap_map();
    let mut prev = f64::NEG_INFINITY;
    for k in 0..=3_000 {
        let v = map_time(&map, k as f64 * 0.001);
        assert!(v >= prev, "went back at step {k}: {prev} -> {v}");
        prev = v;
    }
}

#[test]
fn remap_segments_maps_words_and_keeps_them_monotonic() {
    let k = GAP_KEEP;
    // Compacted sample ranges: piece 1, head of the gap, tail of the gap, piece 2.
    let ranges = [
        ("a", 8_000, 14_400),
        ("b", 16_000 + k / 4, 16_000 + k / 2),
        ("c", 16_000 + k, 16_000 + k + 1_600),
        ("d", 16_000 + 2 * k + 1_600, 16_000 + 2 * k + 3_200),
    ];
    let words: Vec<(&str, f64, f64)> = ranges
        .iter()
        .map(|&(w, s, e)| (w, secs(s), secs(e)))
        .collect();
    let seg = timed(&words);
    let out = remap_segments(vec![seg.clone()], &long_gap_map(), 2.0);
    assert_eq!(out.len(), 1);
    assert_secs(out[0].start, secs(orig_of(8_000, k)) + 2.0);
    assert_secs(out[0].end, secs(orig_of(16_000 + 2 * k + 3_200, k)) + 2.0);
    assert_eq!(out[0].text, seg.text);
    assert_eq!(out[0].words.len(), ranges.len());
    for (w, &(word, s, e)) in out[0].words.iter().zip(&ranges) {
        assert_eq!(w.word, word);
        assert_secs(w.start, secs(orig_of(s, k)) + 2.0);
        assert_secs(w.end, secs(orig_of(e, k)) + 2.0);
    }
    for pair in out[0].words.windows(2) {
        assert!(pair[1].start >= pair[0].start);
        assert!(pair[0].end <= pair[1].start + 1e-9);
    }
}

#[test]
fn remap_segments_bounds_a_segment_by_its_words() {
    let k = GAP_KEEP;
    // The raw start sits in the head of the gap; the words sit in piece 2.
    let raw_start = 16_000 + k / 2;
    let first = 16_000 + 2 * k + 800;
    let last_end = 16_000 + 2 * k + 6_000;
    let bounded = Segment {
        start: secs(raw_start),
        end: secs(32_000 + 2 * k),
        words: vec![
            Word {
                word: "one".into(),
                start: secs(first),
                end: secs(first + 1_600),
            },
            Word {
                word: "two".into(),
                start: secs(first + 3_200),
                end: secs(last_end),
            },
        ],
        ..seg(0.0, 0.0, "")
    };
    assert!(
        secs(orig_of(raw_start, k)) < secs(orig_of(first, k)),
        "the raw start must map before the first word"
    );
    let out = remap_segments(vec![bounded], &long_gap_map(), 0.0);
    let s = &out[0];
    assert_eq!(s.words[0].start, secs(orig_of(first, k)));
    assert_eq!(s.start, s.words[0].start);
    assert_eq!(s.words[1].end, secs(orig_of(last_end, k)));
    assert_eq!(
        s.end, s.words[1].end,
        "end is the last word's end, not the raw end"
    );

    let bare = Segment {
        start: secs(raw_start),
        end: secs(16_000 + k + k / 2),
        ..seg(0.0, 0.0, "")
    };
    let out = remap_segments(vec![bare], &long_gap_map(), 1.0);
    assert!(out[0].words.is_empty());
    assert_secs(out[0].start, secs(orig_of(raw_start, k)) + 1.0);
    assert_secs(out[0].end, secs(orig_of(16_000 + k + k / 2, k)) + 1.0);
}

#[test]
fn remap_segments_handles_a_long_transcript() {
    let words: Vec<(&str, f64, f64)> = (0..8_000)
        .map(|k| {
            let s = k as f64 * 0.0003;
            ("w", s, s + 0.0002)
        })
        .collect();
    let out = remap_segments(vec![timed(&words)], &long_gap_map(), 0.0);
    assert_eq!(out[0].words.len(), 8_000);
    assert!(out[0].words.windows(2).all(|p| p[0].start <= p[1].start));
}

#[test]
fn vad_plan_keeps_its_output_for_grouped_regions() {
    let total = 400 * SR;
    let regions = [
        (cs(10.0), cs(20.0)),
        (cs(100.0), cs(110.0)),
        (cs(140.0), cs(150.0)),
        (cs(300.0), cs(310.0)),
    ];
    assert_eq!(
        plan_vad_chunks(&regions, total),
        vec![
            span(156_800, 1_763_200),
            span(2_236_800, 2_403_200),
            span(4_796_800, 4_963_200),
        ]
    );
}

#[test]
fn compacted_plan_splits_three_fifty_second_regions_into_two_chunks() {
    let total = 240 * SR;
    let regions = [
        (cs(10.0), cs(60.0)),
        (cs(90.0), cs(140.0)),
        (cs(170.0), cs(220.0)),
    ];
    let piece = |a: usize, b: usize| span(a * SR - VAD_PAD, b * SR + VAD_PAD);
    let plan = plan_vad_chunks_compacted(&regions, total);
    assert_eq!(
        plan,
        vec![
            (
                span(10 * SR - VAD_PAD, 140 * SR + VAD_PAD),
                vec![piece(10, 60), piece(90, 140)]
            ),
            (
                span(170 * SR - VAD_PAD, 220 * SR + VAD_PAD),
                vec![piece(170, 220)]
            ),
        ]
    );
    let piece_len = 50 * SR + 2 * VAD_PAD;
    assert_eq!(compacted_len(&plan[0].1), 2 * piece_len + 2 * GAP_KEEP);
    assert_eq!(compacted_len(&plan[1].1), piece_len);
    for (outer, pieces) in &plan {
        assert!(
            pieces
                .iter()
                .all(|p| outer.start <= p.start && p.end <= outer.end)
        );
    }
}

#[test]
fn compacted_plan_joins_regions_whose_raw_span_exceeds_two_minutes() {
    let total = 200 * SR;
    let regions = [(cs(10.0), cs(60.0)), (cs(85.0), cs(135.0))];
    let plan = plan_vad_chunks_compacted(&regions, total);
    assert_eq!(
        plan,
        vec![(
            span(10 * SR - VAD_PAD, 135 * SR + VAD_PAD),
            vec![
                span(10 * SR - VAD_PAD, 60 * SR + VAD_PAD),
                span(85 * SR - VAD_PAD, 135 * SR + VAD_PAD),
            ]
        )]
    );
    assert_eq!(
        plan_vad_chunks(&regions, total).len(),
        2,
        "the raw span is 125.4 s"
    );
}

#[test]
fn compacted_plan_keeps_all_pieces_of_a_group_that_fits_compacted() {
    let total = 400 * SR;
    let regions = [
        (cs(10.0), cs(20.0)),
        (cs(100.0), cs(110.0)),
        (cs(140.0), cs(150.0)),
        (cs(300.0), cs(310.0)),
    ];
    assert_eq!(
        plan_vad_chunks_compacted(&regions, total),
        vec![(
            span(156_800, 4_963_200),
            vec![
                span(156_800, 323_200),
                span(1_596_800, 1_763_200),
                span(2_236_800, 2_403_200),
                span(4_796_800, 4_963_200),
            ]
        )]
    );
}

#[test]
fn compacted_plan_widens_a_short_chunk_into_its_own_piece() {
    let total = 60 * SR;
    let regions = [(cs(30.0), cs(30.3))];
    assert_eq!(
        plan_vad_chunks_compacted(&regions, total),
        vec![(span(474_400, 490_400), vec![span(474_400, 490_400)])]
    );
    assert_eq!(
        plan_vad_chunks(&regions, total),
        vec![span(474_400, 490_400)]
    );
}

#[test]
fn compacted_plan_plans_nothing_without_regions_or_audio() {
    assert!(plan_vad_chunks_compacted(&[], 10 * SR).is_empty());
    assert!(plan_vad_chunks_compacted(&[(cs(0.1), cs(0.5))], SR - 1).is_empty());
    assert!(plan_vad_chunks_compacted(&[(f32::NAN, 5.0)], 10 * SR).is_empty());
}

#[test]
fn compacted_plan_fills_each_chunk_to_the_limit_on_a_long_recording() {
    // Regions of 1 s every 5 s: each piece is 1.4 s and each gap keeps min(gap, 2 * GAP_KEEP).
    let k = GAP_KEEP;
    let piece = SR + 2 * VAD_PAD;
    let kept = (5 * SR - piece).min(2 * k);
    let per_group = (MAX_CHUNK + kept) / (piece + kept);
    let regions: Vec<(f32, f32)> = (0..2_000)
        .map(|i| ((500 * i + 100) as f32, (500 * i + 200) as f32))
        .collect();
    let plan = plan_vad_chunks_compacted(&regions, 10_000 * SR);
    let sizes: Vec<usize> = plan.iter().map(|(_, p)| p.len()).collect();
    let groups = 2_000usize.div_ceil(per_group);
    assert_eq!(sizes.len(), groups);
    assert!(sizes[..groups - 1].iter().all(|&n| n == per_group));
    assert_eq!(sizes[groups - 1], 2_000 - (groups - 1) * per_group);
    assert_eq!(sizes.iter().sum::<usize>(), 2_000);
    assert_eq!(plan[0].0.start, SR - VAD_PAD);
    assert_eq!(
        compacted_len(&plan[0].1),
        per_group * piece + (per_group - 1) * kept
    );
    assert!(plan.iter().all(|(_, p)| compacted_len(p) <= MAX_CHUNK));
    assert!(
        (per_group + 1) * piece + per_group * kept > MAX_CHUNK,
        "one more piece must not fit"
    );
}

fn strs(t: &[&str]) -> Vec<String> {
    t.iter().map(|s| s.to_string()).collect()
}

#[test]
fn sentence_writes_zero_to_three_and_more_terms() {
    assert_eq!(sentence(&[]), "");
    assert_eq!(sentence(&strs(&["A"])), "We talked about A.");
    assert_eq!(sentence(&strs(&["A", "B"])), "We talked about A and B.");
    assert_eq!(
        sentence(&strs(&["A", "B", "C"])),
        "We talked about A, B and C."
    );
    assert_eq!(
        sentence(&strs(&["A", "B", "C", "D"])),
        "We talked about A, B, C and D."
    );
}

#[test]
fn sentence_prompt_writes_profile_terms_as_a_sentence() {
    let s = |terms: &[&str], req| {
        build_initial_prompt(
            &strs(terms),
            &[],
            req,
            PromptStyle::Sentence,
            usize::MAX,
            &words_count,
        )
        .unwrap()
    };
    assert_eq!(
        s(&["OKAPI", "Laravel"], None).as_deref(),
        Some("We talked about OKAPI and Laravel.")
    );
    assert_eq!(
        s(&[], Some("OKAPI, Laravel, Priya")).as_deref(),
        Some("We talked about OKAPI, Laravel and Priya.")
    );
    assert_eq!(
        s(&["DataGrid", "OKAPI"], Some("okapi, Laravel")).as_deref(),
        Some("We talked about DataGrid, okapi and Laravel.")
    );
    assert_eq!(
        s(&["OKAPI"], Some("Hello there. This is earlier text.")).as_deref(),
        Some("We talked about OKAPI. Hello there. This is earlier text.")
    );
    assert_eq!(s(&[], Some("hello")).as_deref(), Some("hello"));
    assert_eq!(
        s(&["OKAPI"], Some("hello")).as_deref(),
        Some("We talked about OKAPI. hello"),
        "a single-item request prompt is not a term list"
    );
    assert_eq!(s(&[], Some("  ")), None);
    assert_eq!(s(&[], None), None);
}

#[test]
fn sentence_prompt_drops_profile_terms_from_the_end_and_keeps_request_terms() {
    let terms = strs(&["a", "b", "c", "d"]);
    let p = |limit, req| {
        build_initial_prompt(&terms, &[], req, PromptStyle::Sentence, limit, &words_count).unwrap()
    };
    assert_eq!(
        p(10, Some("x, y")).as_deref(),
        Some("We talked about a, b, c, d, x and y.")
    );
    assert_eq!(
        p(9, Some("x, y")).as_deref(),
        Some("We talked about a, b, c, x and y.")
    );
    assert_eq!(
        p(4, Some("x, y")).as_deref(),
        Some("We talked about x and y."),
        "request terms are never dropped"
    );
    assert_eq!(
        p(0, Some("x, y")).as_deref(),
        Some("We talked about x and y.")
    );
    assert_eq!(
        p(8, None).as_deref(),
        Some("We talked about a, b, c and d.")
    );
    assert_eq!(p(7, None).as_deref(), Some("We talked about a, b and c."));
    assert_eq!(p(6, None).as_deref(), Some("We talked about a and b."));
    assert_eq!(p(4, None).as_deref(), Some("We talked about a."));
    assert_eq!(p(3, None), None);
    assert_eq!(
        p(5, Some("x y")).as_deref(),
        Some("x y"),
        "a prose request prompt stays whole"
    );
    assert_eq!(p(6, Some("x y")).as_deref(), Some("We talked about a. x y"));
}

#[test]
fn list_prompt_leaves_a_request_term_list_alone() {
    let terms = strs(&["OKAPI"]);
    assert_eq!(
        build_initial_prompt(
            &terms,
            &[],
            Some("okapi, Laravel"),
            PromptStyle::List,
            usize::MAX,
            &words_count
        )
        .unwrap()
        .as_deref(),
        Some("OKAPI okapi, Laravel")
    );
}

// The 1.1.1 builder, frozen verbatim, as the oracle for requests without keywords.
fn build_initial_prompt_1_1_1(
    terms: &[String],
    request: Option<&str>,
    style: PromptStyle,
    limit: usize,
    count: &dyn Fn(&str) -> usize,
) -> Option<String> {
    let request = request.map(str::trim).filter(|p| !p.is_empty());
    let request_terms = match style {
        PromptStyle::Sentence => request
            .map(prompt_terms)
            .filter(|t| t.len() >= 2)
            .unwrap_or_default(),
        PromptStyle::List => Vec::new(),
    };
    let profile: Vec<String> = if request_terms.is_empty() {
        terms.to_vec()
    } else {
        let lower: Vec<String> = request_terms.iter().map(|t| t.to_lowercase()).collect();
        terms
            .iter()
            .filter(|t| !lower.contains(&t.to_lowercase()))
            .cloned()
            .collect()
    };
    let compose = |n: usize| -> String {
        match style {
            PromptStyle::List => {
                let mut parts = Vec::new();
                if n > 0 {
                    parts.push(profile[..n].join(", "));
                }
                if let Some(p) = request {
                    parts.push(p.to_string());
                }
                parts.join(" ")
            }
            PromptStyle::Sentence if !request_terms.is_empty() => {
                let all: Vec<String> = profile[..n].iter().chain(&request_terms).cloned().collect();
                sentence(&all)
            }
            PromptStyle::Sentence => {
                let mut parts = Vec::new();
                if n > 0 {
                    parts.push(sentence(&profile[..n]));
                }
                if let Some(p) = request {
                    parts.push(p.to_string());
                }
                parts.join(" ")
            }
        }
    };
    let (mut lo, mut hi) = (0usize, profile.len());
    if hi > 0 && count(&compose(hi)) <= limit {
        lo = hi;
    }
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if count(&compose(mid)) <= limit {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let prompt = compose(lo);
    (!prompt.is_empty()).then_some(prompt)
}

fn keywords_prompt(
    terms: &[&str],
    keywords: &[&str],
    req: Option<&str>,
    style: PromptStyle,
) -> Result<Option<String>, PromptTooLong> {
    build_initial_prompt(
        &strs(terms),
        &strs(keywords),
        req,
        style,
        usize::MAX,
        &words_count,
    )
}

#[test]
fn keywords_follow_the_profile_terms_and_lead_the_prompt_list() {
    assert_eq!(
        keywords_prompt(
            &["P1", "P2"],
            &["K1"],
            Some("L1, L2"),
            PromptStyle::Sentence
        ),
        Ok(Some("We talked about P1, P2, K1, L1 and L2.".to_string()))
    );
}

#[test]
fn keywords_only_prompt_keeps_prose_after_the_sentence() {
    assert_eq!(
        keywords_prompt(
            &[],
            &["K1", "K2"],
            Some("Notes follow."),
            PromptStyle::Sentence
        ),
        Ok(Some("We talked about K1 and K2. Notes follow.".to_string()))
    );
    assert_eq!(
        keywords_prompt(&[], &["K1"], None, PromptStyle::Sentence),
        Ok(Some("We talked about K1.".to_string()))
    );
}

#[test]
fn keywords_in_list_style_join_with_commas_before_the_prose() {
    assert_eq!(
        keywords_prompt(
            &["P1"],
            &["K1", "K2"],
            Some("prose here"),
            PromptStyle::List
        ),
        Ok(Some("P1, K1, K2 prose here".to_string()))
    );
    assert_eq!(
        keywords_prompt(&[], &["K1", "K2"], None, PromptStyle::List),
        Ok(Some("K1, K2".to_string()))
    );
    assert_eq!(
        keywords_prompt(&[], &["K1"], Some("A, B"), PromptStyle::List),
        Ok(Some("K1 A, B".to_string())),
        "a list style prompt is prose, never split"
    );
}

#[test]
fn keywords_replace_an_equal_profile_term_ignoring_case() {
    assert_eq!(
        keywords_prompt(&["Ghidra", "P2"], &["ghidra"], None, PromptStyle::Sentence),
        Ok(Some("We talked about P2 and ghidra.".to_string()))
    );
    assert_eq!(
        keywords_prompt(&[], &["Zed"], Some("zed, Y"), PromptStyle::Sentence),
        Ok(Some("We talked about Zed and Y.".to_string())),
        "a prompt list item equal to a keyword is dropped"
    );
}

#[test]
fn keywords_and_the_same_terms_as_a_prompt_list_build_the_same_prompt() {
    for terms in [&[][..], &["P1", "P2"][..]] {
        let a = keywords_prompt(terms, &["A", "B", "C"], None, PromptStyle::Sentence);
        let b = keywords_prompt(terms, &[], Some("A, B, C"), PromptStyle::Sentence);
        assert!(matches!(a, Ok(Some(_))));
        assert_eq!(a, b);
    }
}

#[test]
fn keywords_stay_whole_while_profile_terms_drop_from_the_end() {
    let terms = strs(&["a", "b", "c", "d"]);
    let keywords = strs(&["x", "y"]);
    let p = |limit| {
        build_initial_prompt(
            &terms,
            &keywords,
            None,
            PromptStyle::Sentence,
            limit,
            &words_count,
        )
    };
    let some = |s: &str| Ok(Some(s.to_string()));
    assert_eq!(p(10), some("We talked about a, b, c, d, x and y."));
    assert_eq!(p(9), some("We talked about a, b, c, x and y."));
    assert_eq!(p(6), some("We talked about x and y."));
    assert_eq!(
        p(5),
        Err(PromptTooLong {
            needed: 6,
            limit: 5
        })
    );
    assert_eq!(
        p(0),
        Err(PromptTooLong {
            needed: 6,
            limit: 0
        })
    );
}

#[test]
fn keywords_with_prose_count_the_prose_in_the_budget() {
    let keywords = strs(&["x", "y"]);
    let p = |limit| {
        build_initial_prompt(
            &strs(&["a"]),
            &keywords,
            Some("one two"),
            PromptStyle::List,
            limit,
            &words_count,
        )
    };
    assert_eq!(p(5), Ok(Some("a, x, y one two".to_string())));
    assert_eq!(p(4), Ok(Some("x, y one two".to_string())));
    assert_eq!(
        p(3),
        Err(PromptTooLong {
            needed: 4,
            limit: 3
        })
    );
}

#[test]
fn keywords_cost_one_count_call_more_than_the_same_prompt_without() {
    let calls = std::cell::Cell::new(0usize);
    let count = |t: &str| {
        calls.set(calls.get() + 1);
        words_count(t)
    };
    let terms = strs(&["a", "b", "c", "d"]);
    let run = |keywords: &[String]| {
        calls.set(0);
        build_initial_prompt(&terms, keywords, None, PromptStyle::Sentence, 100, &count).unwrap();
        calls.get()
    };
    let plain = run(&[]);
    assert_eq!(plain, 1);
    assert_eq!(run(&strs(&["x"])), 2);
}

#[test]
fn an_over_long_prompt_without_keywords_still_passes_whole() {
    let calls = std::cell::Cell::new(0usize);
    let count = |t: &str| {
        calls.set(calls.get() + 1);
        words_count(t)
    };
    assert_eq!(
        build_initial_prompt(
            &[],
            &[],
            Some("one two three four five"),
            PromptStyle::List,
            1,
            &count
        ),
        Ok(Some("one two three four five".to_string()))
    );
    assert_eq!(calls.get(), 0, "no profile terms, no count call");
    assert_eq!(
        build_initial_prompt(
            &strs(&["a"]),
            &[],
            Some("x, y"),
            PromptStyle::Sentence,
            0,
            &words_count
        ),
        Ok(Some("We talked about x and y.".to_string()))
    );
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n
    }
}

const POOL: [&str; 16] = [
    "Kubernetes",
    "kubernetes",
    "Grafana",
    "OKAPI",
    "okapi",
    "DataGrid",
    "New York",
    "S\u{e3}o Paulo",
    "Z\u{fc}rich",
    "ZÜRICH",
    "Ghidra",
    "PostgreSQL",
    "tmux",
    "Yggdrasil",
    "the build server",
    "\u{4e1c}\u{4eac}",
];

fn generated_request(rng: &mut Lcg) -> Option<String> {
    let item = |rng: &mut Lcg| -> String {
        match rng.next(10) {
            0 => "one two three four five".to_string(),
            1 => "x".repeat(41),
            _ => POOL[rng.next(POOL.len())].to_string(),
        }
    };
    match rng.next(9) {
        0 => None,
        1 => Some(String::new()),
        2 => Some("  ".to_string()),
        3 => Some(POOL[rng.next(POOL.len())].to_string()),
        4..=6 => {
            let n = 2 + rng.next(5);
            let mut out = String::new();
            for i in 0..n {
                if i > 0 {
                    out.push_str(if rng.next(2) == 0 { ", " } else { "\n" });
                }
                out.push_str(&item(rng));
            }
            Some(out)
        }
        7 => Some("Hello there. This is earlier text.".to_string()),
        _ => Some(
            "We went over the plan again and again until it made sense to all of us here"
                .repeat(1 + rng.next(4)),
        ),
    }
}

#[test]
fn prompt_builder_without_keywords_matches_1_1_1() {
    let mut rng = Lcg(0x5eed);
    let limits = [0usize, 3, 10, 40, 223, usize::MAX];
    let mut cases = 0;
    for _ in 0..4000 {
        let terms: Vec<String> = (0..rng.next(31))
            .map(|_| POOL[rng.next(POOL.len())].to_string())
            .collect();
        let request = generated_request(&mut rng);
        let style = if rng.next(2) == 0 {
            PromptStyle::Sentence
        } else {
            PromptStyle::List
        };
        let limit = limits[rng.next(limits.len())];
        let by_chars = rng.next(2) == 0;
        let measure = |t: &str| {
            if by_chars {
                t.chars().count() / 3 + 1
            } else {
                words_count(t)
            }
        };
        let old_calls = std::cell::RefCell::new(Vec::new());
        let new_calls = std::cell::RefCell::new(Vec::new());
        let old = build_initial_prompt_1_1_1(&terms, request.as_deref(), style, limit, &|t| {
            old_calls.borrow_mut().push(t.to_string());
            measure(t)
        });
        let new = build_initial_prompt(&terms, &[], request.as_deref(), style, limit, &|t| {
            new_calls.borrow_mut().push(t.to_string());
            measure(t)
        });
        assert_eq!(
            new,
            Ok(old),
            "{terms:?} {request:?} {style:?} limit {limit}"
        );
        assert_eq!(
            new_calls.borrow().len(),
            old_calls.borrow().len(),
            "count calls: {terms:?} {request:?} {style:?} limit {limit}"
        );
        assert_eq!(*new_calls.borrow(), *old_calls.borrow());
        cases += 1;
    }
    assert!(cases >= 3000);
}

#[test]
fn prompt_style_deserializes_lowercase() {
    #[derive(serde::Deserialize)]
    struct W {
        s: PromptStyle,
    }
    let w: W = toml::from_str("s = \"list\"").unwrap();
    assert_eq!(w.s, PromptStyle::List);
    let w: W = toml::from_str("s = \"sentence\"").unwrap();
    assert_eq!(w.s, PromptStyle::Sentence);
    assert!(toml::from_str::<W>("s = \"List\"").is_err());
    assert_eq!(PromptStyle::default(), PromptStyle::Sentence);
}

#[test]
fn prompt_terms_splits_a_term_list() {
    assert_eq!(
        prompt_terms("OKAPI, Laravel, Priya"),
        vec!["OKAPI", "Laravel", "Priya"]
    );
    assert_eq!(
        prompt_terms("OKAPI, examplecorp.com, Priya"),
        vec!["OKAPI", "examplecorp.com", "Priya"]
    );
    assert_eq!(prompt_terms("OKAPI\nLaravel"), vec!["OKAPI", "Laravel"]);
    assert_eq!(prompt_terms("a,, b ,\n"), vec!["a", "b"]);
    assert!(prompt_terms("Ana and Priya discuss OKAPI.").is_empty());
    assert!(prompt_terms("").is_empty());
    assert!(prompt_terms("OKAPI, one two three four five").is_empty());
    assert!(prompt_terms(&format!("OKAPI, {}", "x".repeat(41))).is_empty());
    assert_eq!(prompt_terms(&"x".repeat(40)).len(), 1);
    assert!(prompt_terms("OKAPI, ok?").is_empty());
    assert!(prompt_terms("OKAPI, ok!").is_empty());
}

#[test]
fn canonical_case_restores_mixed_case_terms_at_word_boundaries() {
    assert_eq!(
        canonical_case(
            "the Okapi web and okapi-design, Okapi's docs",
            &strs(&["OKAPI"])
        ),
        "the OKAPI web and OKAPI-design, OKAPI's docs"
    );
    assert_eq!(
        canonical_case("datagrid rocks", &strs(&["DataGrid"])),
        "DataGrid rocks"
    );
    assert_eq!(canonical_case("Okapiano", &strs(&["OKAPI"])), "Okapiano");
    assert_eq!(canonical_case("aOkapi", &strs(&["OKAPI"])), "aOkapi");
    assert_eq!(canonical_case(" okapi", &strs(&["OKAPI"])), " OKAPI");
    assert_eq!(canonical_case("okapi", &strs(&["OKAPI"])), "OKAPI");
    assert_eq!(canonical_case("", &strs(&["OKAPI"])), "");
}

#[test]
fn canonical_case_leaves_sentence_case_terms_alone() {
    let t = strs(&["Laravel", "hark", "tmux"]);
    assert_eq!(
        canonical_case("Laravel and laravel, Hark TMUX", &t),
        "Laravel and laravel, Hark TMUX"
    );
    assert_eq!(canonical_case("Okapi", &[]), "Okapi");
}

fn rules(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(f, t)| (f.to_string(), t.to_string()))
        .collect()
}

fn worded(text: &str, words: &[(&str, f64, f64)]) -> Segment {
    Segment {
        id: 7,
        seek_cs: 120,
        tokens: vec![3, 1, 4],
        avg_logprob: -0.25,
        no_speech_prob: 0.5,
        words: words
            .iter()
            .map(|&(w, start, end)| Word {
                word: w.into(),
                start,
                end,
            })
            .collect(),
        ..seg(1.2, 2.8, text)
    }
}

#[test]
fn corrections_replace_whole_words_and_keep_times() {
    let r = rules(&[("OKPI", "OKAPI"), ("Datagrid", "DataGrid")]);
    for (from, to) in [
        ("The okpi's app, OKPI.", "The OKAPI's app, OKAPI."),
        ("OKPIs and xOKPI", "OKPIs and xOKPI"),
        ("OKPI2 2OKPI éOKPI OKPIé", "OKPI2 2OKPI éOKPI OKPIé"),
        ("datagrid-view", "datagrid-view"),
        ("DATAGRID", "DataGrid"),
        ("okpi OKPI,okpi", "OKAPI OKAPI,OKAPI"),
        ("", ""),
    ] {
        assert_eq!(replace_words(from, &r), to, "{from:?}");
    }
    let overlapping = rules(&[("data", "X"), ("data-grid", "Y")]);
    assert_eq!(replace_words("Data-Grid data", &overlapping), "Y X");
    assert_eq!(
        replace_words(&"okpi ".repeat(100_000), &r),
        "OKAPI ".repeat(100_000)
    );

    let times = [(1.2, 1.5), (1.6, 2.1), (2.2, 2.8)];
    let of = |words: [&str; 3], text: &str| {
        let w: Vec<_> = words
            .iter()
            .zip(times)
            .map(|(w, (s, e))| (*w, s, e))
            .collect();
        worded(text, &w)
    };
    let mut segments = vec![
        of(["Open", "OKPI", "now"], " Open OKPI now"),
        of([" a", " datagrid", " b"], " a datagrid b"),
    ];
    correct_segments(&mut segments, &r);
    assert_eq!(
        segments,
        vec![
            of(["Open", "OKAPI", "now"], " Open OKAPI now"),
            of([" a", " DataGrid", " b"], " a DataGrid b"),
        ]
    );
    correct_segments(&mut [], &r);
}

/// A segment as the engines build one: words are the text's tokens without edge punctuation.
fn tokenised(text: &str) -> Segment {
    let words: Vec<(&str, f64, f64)> = text
        .split_whitespace()
        .map(strip_punct)
        .filter(|w| !w.is_empty())
        .map(|w| (w, 0.0, 1.0))
        .collect();
    worded(text, &words)
}

/// (what was heard, what comes out) under `okapi = "OKAPI"` and `CQ = "OKAPI"`.
const COMPOUNDS: &[(&str, &str)] = &[
    ("Okapi", "OKAPI"),
    ("okapi,", "OKAPI,"),
    ("(okapi)", "(OKAPI)"),
    ("okapi.", "OKAPI."),
    ("okapi's", "OKAPI's"),
    ("Okapi?", "OKAPI?"),
    ("\u{ab} okapi \u{bb}", "\u{ab} OKAPI \u{bb}"),
    ("okapi...", "OKAPI..."),
    ("okapi: yes", "OKAPI: yes"),
    ("okapi - fine", "OKAPI - fine"),
    ("- okapi", "- OKAPI"),
    ("-okapi", "-OKAPI"),
    ("okapi-", "OKAPI-"),
    ("okapi.org", "okapi.org"),
    ("www.okapi.org", "www.okapi.org"),
    ("https://okapi.org/x", "https://okapi.org/x"),
    ("okapi-laravel", "okapi-laravel"),
    ("my-okapi", "my-okapi"),
    ("okapi_db", "okapi_db"),
    ("db_okapi", "db_okapi"),
    ("info@okapi.org", "info@okapi.org"),
    ("@okapi", "@okapi"),
    ("okapi@", "okapi@"),
    ("/okapi", "/okapi"),
    ("okapi/", "okapi/"),
    ("\\okapi", "\\okapi"),
    ("okapi\\", "okapi\\"),
    ("_okapi_", "_okapi_"),
    ("/opt/okapi/x", "/opt/okapi/x"),
    ("okapili", "okapili"),
    ("okapi:8080", "okapi:8080"),
    ("8080:okapi", "8080:okapi"),
    ("cq-test", "cq-test"),
    ("@okapi and okapi", "@okapi and OKAPI"),
    ("okapi okapi.org okapi", "OKAPI okapi.org OKAPI"),
    ("see @okapi, then CQ.", "see @okapi, then OKAPI."),
];

#[test]
fn corrections_leave_compound_tokens_alone_in_text_and_words() {
    let r = rules(&[("okapi", "OKAPI"), ("CQ", "OKAPI")]);
    for &(from, to) in COMPOUNDS {
        assert_eq!(replace_words(from, &r), to, "{from:?}");
        for lead in ["", " "] {
            let mut segments = vec![tokenised(&format!("{lead}{from}"))];
            correct_segments(&mut segments, &r);
            assert_eq!(segments, [tokenised(&format!("{lead}{to}"))], "{from:?}");
        }
    }
    // Words that the text does not hold are corrected on their own.
    let mut odd = vec![worded(" nothing here", &[(" okapi", 0.0, 1.0)])];
    correct_segments(&mut odd, &r);
    assert_eq!(odd, [worded(" nothing here", &[(" OKAPI", 0.0, 1.0)])]);
    assert_eq!(
        replace_words(&"okapi-x okapi ".repeat(50_000), &r),
        "okapi-x OKAPI ".repeat(50_000)
    );
    let mut long = vec![tokenised(&" @okapi okapi".repeat(20_000))];
    correct_segments(&mut long, &r);
    assert_eq!(long, [tokenised(&" @okapi OKAPI".repeat(20_000))]);
}

#[test]
fn canonical_case_still_reaches_into_compounds() {
    assert_eq!(
        canonical_case(
            "okapi.org @okapi my-okapi /okapi okapi_db",
            &strs(&["OKAPI"])
        ),
        "OKAPI.org @OKAPI my-OKAPI /OKAPI OKAPI_db"
    );
}

#[test]
fn corrections_do_not_chain() {
    let r = rules(&[("A", "B"), ("B", "C")]);
    assert_eq!(replace_words("A", &r), "B");
    assert_eq!(replace_words("a b", &r), "B C");
    let inside = rules(&[("grid", "data-grid")]);
    assert_eq!(replace_words("grid grid", &inside), "data-grid data-grid");
    let mut segments = vec![worded(" A B", &[("A", 0.0, 1.0), ("B", 1.0, 2.0)])];
    correct_segments(&mut segments, &r);
    assert_eq!(
        segments,
        vec![worded(" B C", &[("B", 0.0, 1.0), ("C", 1.0, 2.0)])]
    );
}

#[test]
fn corrections_empty_list_changes_nothing() {
    let text = " The okpi's datagrid, OKPI. ";
    assert_eq!(replace_words(text, &[]), text);
    let before = vec![worded(text, &[("okpi's", 0.0, 1.0)])];
    let mut segments = before.clone();
    correct_segments(&mut segments, &[]);
    assert_eq!(segments, before);
}

/// A helper piece: text and (word, start, end) as reported.
fn piece(start: f64, end: f64, text: &str, words: &[(&str, f64, f64)]) -> Segment {
    Segment {
        seek_cs: 7,
        words: words
            .iter()
            .map(|&(w, start, end)| Word {
                word: w.into(),
                start,
                end,
            })
            .collect(),
        ..seg(start, end, text)
    }
}

fn cuts(segments: &[Segment]) -> Vec<(f64, f64, &str)> {
    segments
        .iter()
        .map(|s| (s.start, s.end, s.text.as_str()))
        .collect()
}

fn spoken(segments: &[Segment]) -> Vec<&str> {
    segments
        .iter()
        .flat_map(|s| s.words.iter().map(|w| w.word.as_str()))
        .collect()
}

#[test]
fn sentences_from_tokens_equal_to_words() {
    let p = piece(
        0.0,
        5.0,
        " Yeah, we did it. Then what?",
        &[
            ("Yeah,", 0.5, 0.8),
            ("we", 0.9, 1.0),
            ("did", 1.0, 1.2),
            ("it.", 1.2, 1.5),
            ("Then", 1.8, 2.0),
            ("what?", 2.0, 2.4),
        ],
    );
    let input = p.clone();
    let (out, spread) = sentence_segments(std::slice::from_ref(&p));
    assert_eq!(p, input);
    assert_eq!(spread, 0);
    assert_eq!(
        cuts(&out),
        [(0.5, 1.5, " Yeah, we did it."), (1.5, 2.4, " Then what?")]
    );
    assert_eq!(spoken(&out), ["Yeah", "we", "did", "it", "Then", "what"]);
    assert_eq!((out[0].words[0].start, out[0].words[0].end), (0.5, 0.8));
    for s in &out {
        assert_eq!((s.seek_cs, s.avg_logprob, s.no_speech_prob), (7, 0.0, 0.0));
        assert!(s.tokens.is_empty());
    }
}

#[test]
fn sentences_end_at_punctuation_behind_closers_and_at_one_second_gaps() {
    let p = piece(
        0.0,
        9.0,
        "said.\" (why?) so\u{2026}\u{201d} go! on",
        &[
            ("said.\"", 0.0, 0.2),
            ("(why?)", 0.2, 0.4),
            ("so\u{2026}\u{201d}", 0.4, 0.6),
            ("go!", 0.6, 0.8),
            ("on", 0.8, 1.0),
        ],
    );
    let (out, _) = sentence_segments(&[p]);
    let texts: Vec<&str> = out.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(
        texts,
        [" said.\"", " (why?)", " so\u{2026}\u{201d}", " go!", " on"]
    );

    let p = piece(
        0.0,
        9.0,
        "one two three four",
        &[
            ("one", 0.0, 0.5),
            ("two", 1.5, 2.0),
            ("three", 2.9, 3.0),
            ("four", 6.0, 6.5),
        ],
    );
    let (out, _) = sentence_segments(&[p]);
    assert_eq!(
        cuts(&out),
        [
            (0.0, 0.5, " one"),
            (0.5, 3.0, " two three"),
            (5.0, 6.5, " four")
        ]
    );
}

#[test]
fn a_standalone_symbol_is_text_only() {
    let p = piece(
        0.0,
        3.0,
        "- cats & dogs run. \u{266a}",
        &[("cats", 0.2, 0.5), ("dogs", 0.9, 1.1), ("run.", 1.1, 1.4)],
    );
    let (out, _) = sentence_segments(&[p]);
    assert_eq!(cuts(&out), [(0.2, 1.4, " - cats & dogs run. \u{266a}")]);
    assert_eq!(spoken(&out), ["cats", "dogs", "run"]);
    // A symbol the engine timed as a word takes its time and makes no word.
    let p = piece(
        0.0,
        3.0,
        "a & b",
        &[("a", 0.0, 0.2), ("&", 0.3, 0.4), ("b", 0.5, 0.7)],
    );
    let (out, _) = sentence_segments(&[p]);
    assert_eq!(cuts(&out), [(0.0, 0.7, " a & b")]);
    assert_eq!(spoken(&out), ["a", "b"]);
}

#[test]
fn a_word_without_its_token_keeps_the_piece_whole() {
    let p = piece(0.0, 3.0, "a. b.", &[("a.", 0.2, 0.4), ("zzz,", 0.5, 0.7)]);
    let (out, spread) = sentence_segments(&[p]);
    assert_eq!(spread, 0);
    assert_eq!(cuts(&out), [(0.2, 0.7, " a. b.")]);
    assert_eq!(spoken(&out), ["a", "zzz"]);
}

#[test]
fn a_late_first_word_starts_the_first_segment_and_later_ones_lead_by_a_second() {
    let (out, _) = sentence_segments(&[
        piece(0.0, 35.0, "Late.", &[("Late.", 8.0, 8.4)]),
        piece(35.0, 70.0, "Later.", &[("Later.", 40.0, 40.5)]),
    ]);
    assert_eq!(cuts(&out), [(8.0, 8.4, " Late."), (39.0, 40.5, " Later.")]);
}

#[test]
fn pieces_are_never_merged() {
    let (out, _) = sentence_segments(&[
        piece(0.0, 1.0, "no stop", &[("no", 0.0, 0.3), ("stop", 0.3, 0.6)]),
        piece(1.0, 2.0, "more", &[("more", 1.0, 1.4)]),
    ]);
    assert_eq!(cuts(&out), [(0.0, 0.6, " no stop"), (0.6, 1.4, " more")]);
}

/// `n` words of `secs` each, back to back from `from`.
fn run_on(n: usize, from: f64, secs: f64) -> Segment {
    let names: Vec<String> = (0..n).map(|i| format!("w{i}")).collect();
    let words: Vec<(&str, f64, f64)> = names
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let start = from + i as f64 * secs;
            (w.as_str(), start, start + secs)
        })
        .collect();
    piece(0.0, from + n as f64 * secs, &names.join(" "), &words)
}

#[test]
fn a_forty_second_run_on_is_cut_before_thirty_seconds() {
    let (out, _) = sentence_segments(&[run_on(80, 0.0, 0.5)]);
    let shape: Vec<(f64, f64, usize)> = out
        .iter()
        .map(|s| (s.start, s.end, s.words.len()))
        .collect();
    assert_eq!(shape, [(0.0, 30.0, 60), (30.0, 40.0, 20)]);
    // The lead-in silence counts toward the 30 s.
    let (out, _) = sentence_segments(&[
        piece(0.0, 1.0, "a.", &[("a.", 0.0, 0.5)]),
        run_on(35, 5.0, 1.0),
    ]);
    let shape: Vec<(f64, f64, usize)> = out
        .iter()
        .map(|s| (s.start, s.end, s.words.len()))
        .collect();
    assert_eq!(shape, [(0.0, 0.5, 1), (4.0, 34.0, 29), (34.0, 40.0, 6)]);
    let (out, _) = sentence_segments(&[run_on(200_000, 0.0, 0.25)]);
    assert_eq!(out.len(), 1667);
    assert_eq!(spoken(&out).len(), 200_000);
}

#[test]
fn a_piece_without_words_spreads_its_tokens_evenly() {
    let (out, spread) = sentence_segments(&[
        piece(10.0, 14.0, " alpha beta. gamma, delta", &[]),
        piece(14.0, 15.0, "  ", &[]),
    ]);
    assert_eq!(spread, 4);
    assert_eq!(
        cuts(&out),
        [(10.0, 12.0, " alpha beta."), (12.0, 14.0, " gamma, delta")]
    );
    assert_eq!(spoken(&out), ["alpha", "beta", "gamma", "delta"]);
    assert_eq!((out[1].words[1].start, out[1].words[1].end), (13.0, 14.0));
    assert_eq!(sentence_segments(&[]), (Vec::new(), 0));
}

#[test]
fn untimed_punctuation_ends_a_sentence_and_never_starts_the_next() {
    let words = [
        ("Vraiment", 0.2, 0.8),
        ("Oui", 1.0, 1.3),
        ("Bien", 1.6, 1.9),
    ];
    let p = piece(0.0, 3.0, "Vraiment ? \u{ab} Oui \u{bb}. Bien", &words);
    let (out, _) = sentence_segments(&[p]);
    assert_eq!(
        cuts(&out),
        [
            (0.2, 0.8, " Vraiment ?"),
            (0.8, 1.3, " \u{ab} Oui \u{bb}."),
            (1.3, 1.9, " Bien")
        ]
    );
    assert_eq!(spoken(&out), ["Vraiment", "Oui", "Bien"]);
    // A closing quote after the full stop, and a second mark, stay with the closed segment.
    let p = piece(
        0.0,
        3.0,
        "\u{ab} Oui. \u{bb} ! 50 % : \u{ab} Bien /",
        &[("Oui.", 0.2, 0.8), ("50", 1.0, 1.3), ("Bien", 3.0, 3.4)],
    );
    let (out, _) = sentence_segments(&[p]);
    assert_eq!(
        cuts(&out),
        [
            (0.2, 0.8, " \u{ab} Oui. \u{bb} !"),
            (0.8, 1.3, " 50 % :"),
            (2.0, 3.4, " \u{ab} Bien /")
        ]
    );
}

/// A dictation client keeps all but the last segment and resends the audio from its start.
#[test]
fn resending_from_the_last_segment_loses_and_doubles_no_word() {
    let said = [
        ("One.", 0.4, 0.9),
        ("Two", 0.9, 1.3),
        ("three.", 1.3, 1.8),
        ("Four", 4.0, 4.4),
        ("five.", 4.4, 5.0),
        ("Six", 5.2, 5.6),
        ("seven", 5.6, 6.0),
    ];
    let all = piece(0.0, 6.5, "One. Two three. Four five. Six seven", &said);
    for heard in [2, 3, 5, 7] {
        let text: Vec<&str> = said[..heard].iter().map(|w| w.0).collect();
        let first = piece(0.0, 6.5, &text.join(" "), &said[..heard]);
        let (out, _) = sentence_segments(&[first]);
        let (last, kept) = out.split_last().unwrap();
        let from = last.start;
        let rest: Vec<(&str, f64, f64)> = said
            .iter()
            .filter(|w| w.2 > from)
            .map(|&(w, s, e)| {
                assert!(s >= from, "{w} is cut in half at {from}");
                (w, s - from, e - from)
            })
            .collect();
        let text: Vec<&str> = rest.iter().map(|w| w.0).collect();
        let second = piece(0.0, 6.5 - from, &text.join(" "), &rest);
        let (again, _) = sentence_segments(&[second]);
        let mut words = spoken(kept);
        words.extend(spoken(&again));
        let (whole, _) = sentence_segments(std::slice::from_ref(&all));
        assert_eq!(words, spoken(&whole), "after {heard} words");
    }
}
