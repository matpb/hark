//! Sentence-sized segments from the pieces the Cohere helper decodes.

use super::{Segment, Word, strip_punct};

/// A silence this long between two words ends a sentence segment.
const SENTENCE_GAP_SECS: f64 = 1.0;
/// Longest sentence segment.
const SENTENCE_MAX_SECS: f64 = 30.0;
/// The most silence a segment takes in before its first word.
const SENTENCE_LEAD_SECS: f64 = 1.0;
/// Absorbs float error when word times are compared with the limits above.
const TIME_EPS: f64 = 1e-6;

/// True when `token` ends in sentence punctuation, closing quotes and brackets aside.
fn ends_sentence(token: &str) -> bool {
    token
        .trim_end_matches(['"', '\'', '\u{201d}', '\u{2019}', '\u{bb}', ')', ']', '}'])
        .ends_with(['.', '?', '!', '\u{2026}'])
}

/// A token that is only an opening quote or bracket.
fn is_opening(token: &str) -> bool {
    token.chars().all(|c| {
        matches!(
            c,
            '\u{ab}'
                | '('
                | '['
                | '{'
                | '\u{201c}'
                | '\u{2018}'
                | '\u{201e}'
                | '\u{bf}'
                | '\u{a1}'
                | '\u{300c}'
                | '\u{300e}'
        )
    })
}

/// A token that is only punctuation closing what stands before it.
fn is_trailing(token: &str) -> bool {
    token.chars().all(|c| {
        matches!(
            c,
            '.' | '?'
                | '!'
                | '\u{2026}'
                | ':'
                | ';'
                | ','
                | '%'
                | '\u{bb}'
                | '\u{201d}'
                | '\u{2019}'
                | ')'
                | ']'
                | '}'
                | '\u{300d}'
                | '\u{300f}'
        )
    })
}

fn push_token(segment: &mut Segment, token: &str) {
    segment.text.push(' ');
    segment.text.push_str(token);
}

/// The times of each token: the next word it equals, or `None`. `None` overall when a word is
/// left without its token.
fn token_times(tokens: &[&str], words: &[Word]) -> Option<Vec<Option<(f64, f64)>>> {
    let mut next = 0;
    let times = tokens
        .iter()
        .map(|token| {
            let word = words.get(next).filter(|w| w.word.trim() == *token)?;
            next += 1;
            Some((word.start, word.end.max(word.start)))
        })
        .collect();
    (next == words.len()).then_some(times)
}

/// Builds sentence segments piece by piece, carrying the last word's end across them.
#[derive(Default)]
struct Sentences<'a> {
    out: Vec<Segment>,
    prev_end: Option<f64>,
    tokens: Vec<&'a str>,
    /// Opening marks without a time, held for the segment of the next timed word.
    opening: Vec<&'a str>,
    words: Vec<Word>,
    start: Option<f64>,
    end: f64,
    /// `seek_cs` of the piece being read.
    seek_cs: i64,
}

impl<'a> Sentences<'a> {
    fn start_at(&self, first_word: f64) -> f64 {
        self.prev_end.map_or(first_word, |end| {
            end.max(first_word - SENTENCE_LEAD_SECS).min(first_word)
        })
    }

    fn word(&mut self, token: &str, start: f64, end: f64) {
        let word = strip_punct(token);
        if !word.is_empty() {
            self.words.push(Word {
                word: word.to_string(),
                start,
                end,
            });
        }
    }

    fn timed(&mut self, token: &'a str, start: f64, end: f64) {
        let full = self.start.is_some_and(|from| {
            start - self.end >= SENTENCE_GAP_SECS - TIME_EPS
                || end - from > SENTENCE_MAX_SECS + TIME_EPS
        });
        if full {
            self.close();
        }
        if self.start.is_none() {
            self.start = Some(self.start_at(start));
        }
        self.end = end;
        self.prev_end = Some(end);
        self.tokens.append(&mut self.opening);
        self.tokens.push(token);
        self.word(token, start, end);
    }

    /// Ends the open segment; without a timed token there is none and the text stays open.
    fn close(&mut self) {
        let Some(start) = self.start.take() else {
            return;
        };
        let words = std::mem::take(&mut self.words);
        self.out.push(Segment {
            id: 0,
            seek_cs: self.seek_cs,
            start,
            end: self.end,
            text: format!(" {}", std::mem::take(&mut self.tokens).join(" ")),
            tokens: Vec::new(),
            avg_logprob: 0.0,
            no_speech_prob: 0.0,
            words,
        });
    }

    fn piece(&mut self, piece: &'a Segment, spread: &mut usize) {
        let tokens: Vec<&str> = piece.text.split_whitespace().collect();
        if tokens.is_empty() {
            return;
        }
        self.seek_cs = piece.seek_cs;
        let times = if piece.words.is_empty() {
            *spread += tokens.len();
            let step = (piece.end - piece.start).max(0.0) / tokens.len() as f64;
            let at = |i: usize| piece.start + i as f64 * step;
            Some(
                (0..tokens.len())
                    .map(|i| Some((at(i), at(i + 1))))
                    .collect(),
            )
        } else {
            token_times(&tokens, &piece.words)
        };
        let first = self.out.len();
        match times {
            Some(times) => {
                for (token, time) in tokens.into_iter().zip(times) {
                    if time.is_none() && is_opening(token) {
                        self.opening.push(token);
                        continue;
                    }
                    // Closing punctuation never starts a segment.
                    if self.start.is_none()
                        && self.tokens.is_empty()
                        && self.opening.is_empty()
                        && is_trailing(token)
                        && let Some(last) = self.out[first..].last_mut()
                    {
                        push_token(last, token);
                        continue;
                    }
                    match time {
                        Some((start, end)) => self.timed(token, start, end),
                        None => {
                            self.tokens.append(&mut self.opening);
                            self.tokens.push(token);
                        }
                    }
                    if ends_sentence(token) {
                        self.close();
                    }
                }
                self.close();
                // Text after the last word has no time of its own: it stays with that word.
                self.tokens.append(&mut self.opening);
                if let Some(last) = self.out[first..].last_mut() {
                    for token in self.tokens.drain(..) {
                        push_token(last, token);
                    }
                }
            }
            // A word without its token: one segment, keeping every word the engine timed.
            None => {
                let start = piece.words[0].start;
                self.start = Some(self.start_at(start));
                for w in &piece.words {
                    self.end = w.end.max(w.start);
                    self.word(w.word.trim(), w.start, self.end);
                }
                self.prev_end = Some(self.end);
                self.tokens = tokens;
                self.close();
            }
        }
    }
}

/// Cuts decoded pieces (absolute times, words as the engine reported them) into sentence-sized
/// segments. Returns them with the number of tokens spread evenly over pieces that had no words.
pub fn sentence_segments(pieces: &[Segment]) -> (Vec<Segment>, usize) {
    let mut builder = Sentences::default();
    let mut spread = 0;
    for piece in pieces {
        builder.piece(piece, &mut spread);
    }
    (builder.out, spread)
}

#[cfg(test)]
mod tests;
