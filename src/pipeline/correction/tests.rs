//! Vocabulary casing and `[corrections]` tests.

use super::*;
use crate::pipeline::Word;
use crate::pipeline::tests::{seg, strs};
use crate::pipeline::tokens::strip_punct;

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
