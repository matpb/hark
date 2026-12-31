//! Words and log probability from the tokens of a decoded segment.

use super::Word;

/// One token of a decoded segment, in the units whisper.cpp reports (centiseconds).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenInfo {
    pub id: i32,
    pub bytes: Vec<u8>,
    pub t0: i64,
    pub t1: i64,
    pub t_dtw: i64,
    pub plog: f32,
}

fn is_punct(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(c as u32,
            0xA1 | 0xA7 | 0xAB | 0xB6 | 0xB7 | 0xBB | 0xBF
            | 0x2010..=0x2027 | 0x2030..=0x205E
            | 0x3001..=0x3003 | 0x3008..=0x3011
            | 0xFF01..=0xFF0F | 0xFF1A..=0xFF1F)
}

pub(super) fn strip_punct(s: &str) -> &str {
    s.trim_matches(is_punct)
}

/// Groups text tokens (id below end-of-text) into words with absolute times.
pub fn words_from_tokens(
    tokens: &[TokenInfo],
    eot: i32,
    use_dtw: bool,
    offset_secs: f64,
    segment_end: f64,
) -> Vec<Word> {
    struct Acc {
        bytes: Vec<u8>,
        start: i64,
        end: i64,
    }
    let mut accs: Vec<Acc> = Vec::new();
    for t in tokens.iter().filter(|t| t.id < eot && !t.bytes.is_empty()) {
        let start = if use_dtw && t.t_dtw >= 0 {
            t.t_dtw
        } else {
            t.t0
        };
        if accs.is_empty() || t.bytes[0] == b' ' {
            accs.push(Acc {
                bytes: t.bytes.clone(),
                start,
                end: t.t1,
            });
        } else if let Some(a) = accs.last_mut() {
            a.bytes.extend_from_slice(&t.bytes);
            a.end = t.t1;
        }
    }
    let cs = |v: i64| offset_secs + v as f64 * 0.01;
    let mut out: Vec<Word> = Vec::new();
    let mut raw_ends: Vec<f64> = Vec::new();
    let mut last_start = f64::NEG_INFINITY;
    for a in accs {
        let text = String::from_utf8_lossy(&a.bytes);
        let word = strip_punct(text.trim());
        if word.is_empty() {
            continue;
        }
        let start = cs(a.start).max(last_start);
        last_start = start;
        raw_ends.push(cs(a.end));
        out.push(Word {
            word: word.to_string(),
            start,
            end: start,
        });
    }
    fix_word_ends(&mut out, &raw_ends, segment_end);
    out
}

/// End = max(t1, start) clamped to the next word's start; under 20 ms it becomes the next
/// word's start. A zero-length last word ends at the segment end.
fn fix_word_ends(words: &mut [Word], raw_ends: &[f64], segment_end: f64) {
    const MIN_WORD_SECS: f64 = 0.02;
    for i in 0..words.len() {
        let start = words[i].start;
        let mut end = raw_ends[i].max(start);
        match words.get(i + 1).map(|w| w.start) {
            Some(next) => {
                end = end.min(next);
                if end - start < MIN_WORD_SECS {
                    end = next;
                }
            }
            None => {
                if end <= start {
                    end = segment_end.max(start);
                }
            }
        }
        words[i].end = end;
    }
}

/// Mean log probability of the text tokens.
pub fn mean_logprob(tokens: &[TokenInfo], eot: i32) -> f64 {
    let (sum, n) = tokens
        .iter()
        .filter(|t| t.id < eot)
        .fold((0.0f64, 0usize), |(s, n), t| (s + f64::from(t.plog), n + 1));
    if n == 0 || !sum.is_finite() {
        0.0
    } else {
        sum / n as f64
    }
}

#[cfg(test)]
mod tests;
