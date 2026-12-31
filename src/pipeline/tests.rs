use super::*;

pub(super) fn seg(start: f64, end: f64, text: &str) -> Segment {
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

/// A segment whose words are (text, start, end); its text is the words joined by spaces.
pub(super) fn timed(words: &[(&str, f64, f64)]) -> Segment {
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

pub(super) fn strs(t: &[&str]) -> Vec<String> {
    t.iter().map(|s| s.to_string()).collect()
}
