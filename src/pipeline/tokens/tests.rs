//! Words and log probability from tokens.

use super::*;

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
