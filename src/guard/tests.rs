use super::*;

/// A segment whose words are 0.3 s long and start at the given times.
fn seg_at(text: &str, starts: &[f64]) -> Segment {
    let words: Vec<Word> = text
        .split_whitespace()
        .zip(starts)
        .map(|(w, &s)| Word {
            word: w.into(),
            start: s,
            end: s + 0.3,
        })
        .collect();
    Segment {
        id: 0,
        seek_cs: 0,
        start: starts[0],
        end: words.last().unwrap().end,
        text: format!(" {text}"),
        tokens: Vec::new(),
        avg_logprob: 0.0,
        no_speech_prob: 0.0,
        words,
    }
}

fn wordless(text: &str, start: f64, end: f64) -> Segment {
    Segment {
        start,
        end,
        words: Vec::new(),
        ..seg_at(text, &[start])
    }
}

fn texts(segs: &[Segment]) -> Vec<&str> {
    segs.iter().map(|s| s.text.as_str()).collect()
}

#[test]
fn regions_secs_sorts_merges_and_converts() {
    let got = regions_secs(&[(900.0, 950.0), (150.0, 420.0), (400.0, 500.0)]);
    assert_eq!(got, vec![(1.5, 5.0), (9.0, 9.5)]);
    assert_eq!(regions_secs(&[]), Vec::<(f64, f64)>::new());
    assert_eq!(regions_secs(&[(0.0, 100.0)]), vec![(0.0, 1.0)]);
    assert_eq!(
        regions_secs(&[(100.0, 500.0), (200.0, 300.0)]),
        vec![(1.0, 5.0)]
    );
}

#[test]
fn decode_end_keeps_the_tail_and_clamps_to_the_audio() {
    let sr = SAMPLE_RATE as usize;
    assert_eq!(decode_end(&[(1.0, 10.0)], 60 * sr), 10 * sr + 6 * sr / 10);
    assert_eq!(decode_end(&[(0.0, 0.2)], 60 * sr), sr);
    assert_eq!(decode_end(&[(1.0, 59.8)], 60 * sr), 60 * sr);
    assert_eq!(decode_end(&[(0.0, 0.2)], sr / 2), sr / 2);
    assert_eq!(decode_end(&[], 60 * sr), 60 * sr);
}

#[test]
fn drop_unvoiced_drops_a_segment_in_silence() {
    let segs = vec![
        seg_at("We ship it today.", &[0.6, 1.0, 1.4, 1.8]),
        seg_at("Thank you.", &[9.0, 9.4]),
    ];
    let (kept, n) = drop_unvoiced(segs, &[(0.5, 4.0)], VOICED_PAD_SECS);
    assert_eq!(texts(&kept), [" We ship it today."]);
    assert_eq!(n, 2);
}

#[test]
fn drop_unvoiced_drops_a_segment_in_a_gap_between_regions() {
    let segs = vec![
        seg_at("We ship it today.", &[0.6, 1.0, 1.4, 1.8]),
        seg_at("Thank you.", &[6.0, 6.4]),
        seg_at("Then we test.", &[10.2, 10.6, 11.0]),
    ];
    let (kept, n) = drop_unvoiced(segs, &[(0.5, 4.0), (10.0, 12.0)], VOICED_PAD_SECS);
    assert_eq!(texts(&kept), [" We ship it today.", " Then we test."]);
    assert_eq!(n, 2);
}

#[test]
fn drop_unvoiced_trims_a_tail_inside_one_segment() {
    let seg = seg_at(
        "drop that in there. Thank you.",
        &[3.0, 3.3, 3.5, 3.7, 6.0, 6.4],
    );
    let (kept, n) = drop_unvoiced(vec![seg], &[(0.5, 4.0)], VOICED_PAD_SECS);
    assert_eq!(texts(&kept), [" drop that in there."]);
    assert_eq!(kept[0].words.len(), 4);
    assert_eq!(kept[0].end, 4.0);
    assert_eq!(n, 2);
}

#[test]
fn drop_unvoiced_keeps_a_word_inside_the_pad_and_drops_one_outside() {
    // midpoint 4.2 is 0.2 s after the region end
    let inside = seg_at("hello", &[4.05]);
    let (kept, n) = drop_unvoiced(vec![inside], &[(0.5, 4.0)], VOICED_PAD_SECS);
    assert_eq!((texts(&kept), n), (vec![" hello"], 0));
    // second midpoint 4.4 is 0.4 s after the region end
    let seg = seg_at("hello world", &[3.5, 4.25]);
    let (kept, n) = drop_unvoiced(vec![seg], &[(0.5, 4.0)], VOICED_PAD_SECS);
    assert_eq!((texts(&kept), n), (vec![" hello"], 1));
}

#[test]
fn drop_unvoiced_keeps_everything_without_regions() {
    let segs = vec![seg_at("Thank you.", &[9.0, 9.4])];
    let (kept, n) = drop_unvoiced(segs.clone(), &[], VOICED_PAD_SECS);
    assert_eq!((kept, n), (segs, 0));
}

#[test]
fn drop_unvoiced_judges_a_wordless_segment_by_its_span() {
    let segs = vec![
        wordless("in speech", 1.0, 2.0),
        wordless("near", 4.2, 4.5),
        wordless("late", 6.0, 7.0),
    ];
    let (kept, n) = drop_unvoiced(segs, &[(0.5, 4.0)], VOICED_PAD_SECS);
    assert_eq!(texts(&kept), [" in speech", " near"]);
    assert_eq!(n, 0);
}

#[test]
fn drop_unvoiced_trims_after_the_last_of_several_regions() {
    let seg = seg_at("a b c d", &[1.0, 5.0, 9.0, 12.0]);
    let regions = [(0.5, 1.5), (4.5, 5.5), (8.5, 9.5)];
    let (kept, n) = drop_unvoiced(vec![seg], &regions, VOICED_PAD_SECS);
    assert_eq!(texts(&kept), [" a b c"]);
    assert_eq!(n, 1);
}

#[test]
fn drop_unvoiced_handles_a_long_transcript() {
    let segs: Vec<Segment> = (0..5000)
        .map(|i| seg_at("word", &[f64::from(i) * 2.0]))
        .collect();
    let (kept, n) = drop_unvoiced(segs, &[(0.0, 100.0)], VOICED_PAD_SECS);
    assert_eq!(kept.len(), 51);
    assert_eq!(n, 4949);
}

const ECHO_PROMPT: &str = "We talked about OKAPI, Laravel, Priya, examplecorp and Claude.";

fn echo_terms() -> Vec<String> {
    ["OKAPI", "Laravel", "Priya", "examplecorp", "Claude"]
        .iter()
        .map(|t| t.to_string())
        .collect()
}

/// Dropped word count when `text` is the only segment against a fixed prompt.
fn echo(text: &str) -> usize {
    let starts: Vec<f64> = (0..text.split_whitespace().count())
        .map(|i| i as f64 * 0.3)
        .collect();
    let seg = seg_at(text, &starts);
    let (kept, n) = drop_prompt_echo(vec![seg], ECHO_PROMPT, &echo_terms());
    assert_eq!(kept.len() + usize::from(n > 0), 1);
    n
}

#[test]
fn drop_prompt_echo_drops_an_echo_with_a_cut_first_word() {
    assert_eq!(echo("PI, Laravel, Priya,"), 3);
}

#[test]
fn drop_prompt_echo_drops_consecutive_prompt_words() {
    assert_eq!(echo("Laravel, Priya"), 2);
    assert_eq!(echo("examplecorp and Claude"), 3);
    assert_eq!(echo("OKAPI, Laravel, Priya, examplecorp"), 4);
    assert_eq!(echo("We talked about OKAPI, Laravel"), 5);
    assert_eq!(
        echo("We talked about OKAPI, Laravel, Priya, examplecorp and Claude."),
        9
    );
}

#[test]
fn drop_prompt_echo_keeps_the_carrier_words_and_single_terms() {
    assert_eq!(echo("We talked about OKAPI."), 0);
    assert_eq!(echo("talked about"), 0);
    assert_eq!(echo("We talked"), 0);
    assert_eq!(echo("Laravel"), 0);
}

#[test]
fn drop_prompt_echo_keeps_real_sentences_and_odd_matches() {
    assert_eq!(echo("the OKAPI Laravel repo"), 0);
    assert_eq!(echo("Priya, Laravel"), 0);
    assert_eq!(echo("Priya, Laravel,"), 0);
    assert_eq!(echo("Laravel, Claude"), 0);
    assert_eq!(echo("Laravel Priya examplecorp Claude x"), 0);
}

#[test]
fn drop_prompt_echo_only_lets_the_first_word_be_a_suffix() {
    assert_eq!(echo("Laravel, gan,"), 0);
    assert_eq!(echo("ravel, Priya"), 2);
}

#[test]
fn drop_prompt_echo_needs_terms() {
    let seg = seg_at("Laravel, Priya", &[0.0, 0.3]);
    let (kept, n) = drop_prompt_echo(vec![seg.clone()], ECHO_PROMPT, &[]);
    assert_eq!((kept, n), (vec![seg.clone()], 0));
    let one = vec!["Laravel".to_string()];
    let (kept, n) = drop_prompt_echo(vec![seg.clone()], ECHO_PROMPT, &one);
    assert_eq!((kept, n), (vec![seg.clone()], 0));
    let two = vec!["laravel".to_string(), "PRIYA".to_string()];
    let (kept, n) = drop_prompt_echo(vec![seg], ECHO_PROMPT, &two);
    assert_eq!((kept, n), (Vec::new(), 2));
}

#[test]
fn drop_prompt_echo_counts_a_wordless_segment_by_its_text() {
    let seg = wordless("Laravel, Priya", 0.0, 1.0);
    let (kept, n) = drop_prompt_echo(vec![seg], ECHO_PROMPT, &echo_terms());
    assert_eq!((kept.len(), n), (0, 2));
}

#[test]
fn drop_prompt_echo_ignores_punctuation_only_words_and_an_empty_prompt() {
    assert_eq!(echo("PI, - Laravel, ... Priya,"), 5);
    let seg = seg_at("Thank you.", &[0.0, 0.3]);
    let (kept, n) = drop_prompt_echo(vec![seg.clone()], "", &echo_terms());
    assert_eq!((kept, n), (vec![seg], 0));
}

#[test]
fn drop_prompt_echo_keeps_the_other_segments_in_order() {
    let segs = vec![
        seg_at("we use Laravel", &[0.0, 0.3, 0.6]),
        seg_at("Laravel, Priya", &[1.0, 1.3]),
        seg_at("done", &[2.0]),
    ];
    let (kept, n) = drop_prompt_echo(segs, "OKAPI, Laravel, Priya", &echo_terms());
    assert_eq!(texts(&kept), [" we use Laravel", " done"]);
    assert_eq!(n, 2);
}

/// A segment from (word, start, end) triples.
fn seg_timed(text: &str, words: &[(&str, f64, f64)]) -> Segment {
    let words: Vec<Word> = words
        .iter()
        .map(|&(w, start, end)| Word {
            word: w.into(),
            start,
            end,
        })
        .collect();
    Segment {
        start: words[0].start,
        end: words.last().unwrap().end,
        text: text.into(),
        words,
        ..seg_at("x", &[0.0])
    }
}

#[test]
fn drop_end_repeat_drops_a_pinned_copy_in_its_own_segment() {
    let segs = vec![
        seg_timed(
            " I'm guessing? Cool.",
            &[
                ("I'm", 10.0, 10.2),
                ("guessing?", 10.3, 10.9),
                ("Cool.", 11.98, 12.0),
            ],
        ),
        seg_timed(" Cool.", &[("Cool.", 12.36, 12.4)]),
    ];
    let (kept, n) = drop_end_repeat(segs, 12.4);
    assert_eq!(texts(&kept), [" I'm guessing? Cool."]);
    assert_eq!(n, 1);
}

#[test]
fn drop_end_repeat_trims_the_copy_inside_a_segment() {
    let seg = seg_timed(
        " in Canada. Yeah. Yeah.",
        &[
            ("in", 15.0, 15.1),
            ("Canada.", 15.2, 15.6),
            ("Yeah.", 15.8, 15.84),
            ("Yeah.", 16.16, 16.2),
        ],
    );
    let (kept, n) = drop_end_repeat(vec![seg], 16.2);
    assert_eq!(texts(&kept), [" in Canada. Yeah."]);
    assert_eq!(kept[0].words.len(), 3);
    assert_eq!(kept[0].end, 15.84);
    assert_eq!(n, 1);
}

#[test]
fn drop_end_repeat_applies_again_until_it_stops_matching() {
    let seg = seg_timed(
        " click it. Okay. Okay. Okay.",
        &[
            ("click", 84.0, 84.1),
            ("it.", 84.1, 84.2),
            ("Okay.", 84.24, 84.26),
            ("Okay.", 84.58, 84.58),
            ("Okay.", 84.58, 84.62),
        ],
    );
    let (kept, n) = drop_end_repeat(vec![seg], 84.68);
    assert_eq!(texts(&kept), [" click it. Okay."]);
    assert_eq!(n, 2);
}

#[test]
fn drop_end_repeat_drops_a_repeated_two_word_phrase() {
    let seg = seg_timed(
        " the plan, the plan",
        &[
            ("the", 2.0, 2.1),
            ("plan,", 2.1, 2.3),
            ("the", 2.3, 2.34),
            ("plan", 2.34, 2.38),
        ],
    );
    let (kept, n) = drop_end_repeat(vec![seg], 2.4);
    assert_eq!(texts(&kept), [" the plan,"]);
    assert_eq!(n, 2);
}

#[test]
fn drop_end_repeat_keeps_real_repeats_and_other_text() {
    let long = seg_timed(" No. No.", &[("No.", 5.0, 5.3), ("No.", 5.5, 5.8)]);
    let (kept, n) = drop_end_repeat(vec![long.clone()], 5.8);
    assert_eq!((kept, n), (vec![long], 0));
    let far = seg_timed(
        " Cool. Cool.",
        &[("Cool.", 3.0, 3.02), ("Cool.", 3.4, 3.44)],
    );
    let (kept, n) = drop_end_repeat(vec![far.clone()], 9.0);
    assert_eq!((kept, n), (vec![far], 0));
    let plain = seg_timed(
        " we ship. Done.",
        &[
            ("we", 1.0, 1.04),
            ("ship.", 1.1, 1.14),
            ("Done.", 1.2, 1.24),
        ],
    );
    let (kept, n) = drop_end_repeat(vec![plain.clone()], 1.24);
    assert_eq!((kept, n), (vec![plain], 0));
}

#[test]
fn drop_end_repeat_leaves_wordless_segments_and_empty_input_alone() {
    let (kept, n) = drop_end_repeat(Vec::new(), 1.0);
    assert_eq!((kept.len(), n), (0, 0));
    let seg = wordless("Cool. Cool.", 0.0, 1.0);
    let (kept, n) = drop_end_repeat(vec![seg.clone()], 1.0);
    assert_eq!((kept, n), (vec![seg], 0));
}

#[test]
fn drop_end_repeat_compares_words_without_case_or_punctuation() {
    let seg = seg_timed(" Cool COOL,", &[("Cool", 1.0, 1.02), ("COOL,", 1.3, 1.34)]);
    let (kept, n) = drop_end_repeat(vec![seg], 1.34);
    assert_eq!((texts(&kept), n), (vec![" Cool"], 1));
}
