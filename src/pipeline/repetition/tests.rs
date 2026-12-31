//! Repetition guard, collapsed timestamps and final assembly tests.

use super::*;
use crate::pipeline::tests::{seg, timed};
use std::time::{Duration, Instant};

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
