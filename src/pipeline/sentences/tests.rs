//! Sentence segment tests.

use super::*;
use crate::pipeline::tests::seg;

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
