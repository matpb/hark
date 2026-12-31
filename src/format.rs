//! Response rendering: text, srt, vtt and OpenAI's verbose_json.

use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use serde::Serialize;
use serde_json::{Value, json};

use crate::diarize::slot_letter;
use crate::pipeline::{Segment, Transcription};
use crate::speaker_join::{JoinWord, Turn, join};

/// UTF-8 bytes over zlib-compressed bytes, as openai-whisper computes it.
pub fn compression_ratio(text: &str) -> f64 {
    let raw = text.as_bytes();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    let compressed = enc
        .write_all(raw)
        .and_then(|_| enc.finish())
        .map(|v| v.len())
        .unwrap_or(0);
    if compressed == 0 {
        0.0
    } else {
        raw.len() as f64 / compressed as f64
    }
}

fn clock(secs: f64, sep: char) -> String {
    let total_ms = (secs.max(0.0) * 1000.0).round() as u64;
    let (h, rem) = (total_ms / 3_600_000, total_ms % 3_600_000);
    let (m, rem) = (rem / 60_000, rem % 60_000);
    let (s, ms) = (rem / 1000, rem % 1000);
    format!("{h:02}:{m:02}:{s:02}{sep}{ms:03}")
}

fn cues(segments: &[Segment], sep: char) -> String {
    let mut out = String::new();
    let mut n = 0;
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        n += 1;
        if sep == ',' {
            out.push_str(&format!("{n}\n"));
        }
        out.push_str(&format!(
            "{} --> {}\n{text}\n\n",
            clock(seg.start, sep),
            clock(seg.end.max(seg.start), sep)
        ));
    }
    out
}

pub fn render_srt(segments: &[Segment]) -> String {
    cues(segments, ',')
}

pub fn render_vtt(segments: &[Segment]) -> String {
    format!("WEBVTT\n\n{}", cues(segments, '.'))
}

fn round6(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1e6).round() / 1e6
    } else {
        0.0
    }
}

/// Full lowercase language name for an ISO code, as whisper-1 reports it.
pub fn language_name(code: Option<&str>) -> String {
    code.and_then(whisper_rs::get_lang_id)
        .and_then(whisper_rs::get_lang_str_full)
        .unwrap_or("")
        .to_string()
}

/// `segments` appear when no granularity or `segment` is asked, `words` only with `word`.
pub fn verbose_json(
    t: &Transcription,
    duration_secs: f64,
    temperature: f32,
    granularities: &[String],
) -> Value {
    let want_words = granularities.iter().any(|g| g == "word");
    let want_segments = granularities.is_empty() || granularities.iter().any(|g| g == "segment");
    let duration = round6(duration_secs);
    let mut obj = serde_json::Map::new();
    obj.insert("task".into(), json!("transcribe"));
    obj.insert(
        "language".into(),
        json!(language_name(t.language.as_deref())),
    );
    obj.insert("duration".into(), json!(duration));
    obj.insert("text".into(), json!(t.text()));
    if want_segments {
        let segments: Vec<Value> = t
            .segments
            .iter()
            .map(|s| {
                json!({
                    "id": s.id,
                    "seek": s.seek_cs,
                    "start": round6(s.start),
                    "end": round6(s.end),
                    "text": s.text,
                    "tokens": s.tokens,
                    "temperature": round6(f64::from(temperature)),
                    "avg_logprob": round6(s.avg_logprob),
                    "compression_ratio": round6(compression_ratio(&s.text)),
                    "no_speech_prob": round6(s.no_speech_prob),
                })
            })
            .collect();
        obj.insert("segments".into(), Value::Array(segments));
    }
    if want_words {
        let words: Vec<Value> = t
            .words()
            .map(|w| json!({"word": w.word, "start": round6(w.start), "end": round6(w.end)}))
            .collect();
        obj.insert("words".into(), Value::Array(words));
    }
    obj.insert(
        "usage".into(),
        json!({"type": "duration", "seconds": duration}),
    );
    Value::Object(obj)
}

/// One word of a transcript with the letter of its speaker.
#[derive(Debug, Clone, PartialEq)]
pub struct SpokenWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub letter: String,
    /// Byte offset of the word in its segment's text; `None` when the word was not found there.
    pub at: Option<usize>,
}

/// The words of one whisper segment; `from_words` is false when the segment had none and stands in as one word.
#[derive(Debug, Clone, PartialEq)]
pub struct SpokenSegment {
    pub text: String,
    pub words: Vec<SpokenWord>,
    pub from_words: bool,
}

/// Every word of a transcript with a speaker letter, segments in the order of `Transcription::segments`.
#[derive(Debug, Clone, PartialEq)]
pub struct Spoken {
    pub segments: Vec<SpokenSegment>,
}

fn to_ms(secs: f64) -> i64 {
    (secs * 1000.0).round() as i64
}

/// Joins the words to the helper's turns. `None` when there are no words or no turns ("no speech").
pub fn attribute(t: &Transcription, turns: &[Turn]) -> Option<Spoken> {
    if turns.is_empty() {
        return None;
    }
    let mut flat: Vec<(String, f64, f64)> = Vec::new();
    let mut shape: Vec<(usize, bool)> = Vec::new();
    for seg in &t.segments {
        if seg.words.is_empty() {
            flat.push((seg.text.clone(), seg.start, seg.end));
            shape.push((1, false));
        } else {
            flat.extend(seg.words.iter().map(|w| (w.word.clone(), w.start, w.end)));
            shape.push((seg.words.len(), true));
        }
    }
    if flat.is_empty() {
        return None;
    }
    let words: Vec<JoinWord> = flat
        .iter()
        .map(|(_, s, e)| JoinWord {
            start_ms: to_ms(*s),
            end_ms: to_ms(*e),
        })
        .collect();
    let slots = join(&words, turns)
        .into_iter()
        .collect::<Option<Vec<u8>>>()?;
    let mut order: Vec<u8> = Vec::new();
    let mut letters = Vec::with_capacity(slots.len());
    for slot in slots {
        let idx = order.iter().position(|s| *s == slot).unwrap_or_else(|| {
            order.push(slot);
            order.len() - 1
        });
        letters.push(slot_letter(idx));
    }
    let mut flat = flat.into_iter().zip(letters);
    let segments = shape
        .into_iter()
        .map(|(n, from_words)| SpokenSegment {
            words: flat
                .by_ref()
                .take(n)
                .map(|((text, start, end), letter)| SpokenWord {
                    text,
                    start,
                    end,
                    letter,
                    at: None,
                })
                .collect(),
            from_words,
            text: String::new(),
        })
        .collect();
    let mut segments: Vec<SpokenSegment> = segments;
    for (seg, src) in segments.iter_mut().zip(&t.segments) {
        seg.text = src.text.clone();
        if seg.from_words {
            locate_words(seg);
        }
    }
    Some(Spoken { segments })
}

impl Spoken {
    /// The letter holding most of the segment's words; a tie goes to the letter that appears first in it.
    fn segment_speaker(&self, index: usize) -> Option<&str> {
        let words = &self.segments.get(index)?.words;
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for w in words {
            match counts.iter_mut().find(|(l, _)| *l == w.letter) {
                Some((_, n)) => *n += 1,
                None => counts.push((&w.letter, 1)),
            }
        }
        let mut best: Option<(&str, usize)> = None;
        for (l, n) in counts {
            if best.is_none_or(|(_, b)| n > b) {
                best = Some((l, n));
            }
        }
        best.map(|(l, _)| l)
    }
}

/// True when `c` at byte `i` of `text` belongs to a word: alphanumeric, or an apostrophe between alphanumerics.
fn word_char_at(text: &str, i: usize, c: char) -> bool {
    if c.is_alphanumeric() {
        return true;
    }
    c == '\''
        && text[..i]
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric)
        && text[i + 1..]
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric)
}

/// Byte range of the first case-insensitive whole-word match of `word` in `text` at or after `from`.
fn find_word(text: &str, from: usize, word: &str) -> Option<(usize, usize)> {
    if word.is_empty() {
        return None;
    }
    let wchars: Vec<char> = word.chars().collect();
    for (i, _) in text.get(from..)?.char_indices().map(|(i, c)| (from + i, c)) {
        let before_ok = text[..i]
            .char_indices()
            .next_back()
            .is_none_or(|(j, c)| !word_char_at(text, j, c));
        if !before_ok {
            continue;
        }
        let mut chars = text[i..].char_indices();
        let mut end = i;
        let mut matched = true;
        for &w in &wchars {
            match chars.next() {
                Some((k, c)) if c.to_lowercase().eq(w.to_lowercase()) => end = i + k + c.len_utf8(),
                _ => {
                    matched = false;
                    break;
                }
            }
        }
        if !matched {
            continue;
        }
        let after_ok = text[end..]
            .chars()
            .next()
            .is_none_or(|c| !word_char_at(text, end, c));
        if after_ok {
            return Some((i, end));
        }
    }
    None
}

/// Finds each word in the segment text, forward and case-insensitive at word boundaries; a word not found keeps `at` None.
fn locate_words(seg: &mut SpokenSegment) {
    let mut pos = 0;
    for w in &mut seg.words {
        if let Some((start, end)) = find_word(&seg.text, pos, w.text.trim()) {
            w.at = Some(start);
            pos = end;
        }
    }
}

/// A maximal run of consecutive words with one speaker.
struct Run {
    letter: String,
    start: f64,
    end: f64,
    text: String,
}

/// Where a later run's text starts: after the last whitespace between the word at `prev` and its first word
/// at `at`, so leading symbols stay with that word. Without whitespace there it starts at the word.
fn run_start(text: &str, prev: usize, at: usize) -> usize {
    text[prev..at]
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_whitespace())
        .map_or(at, |(i, c)| prev + i + c.len_utf8())
}

/// The runs of one whisper segment. Text comes from the segment's own text, so punctuation and spacing stay.
fn runs_of(seg: &SpokenSegment) -> Vec<Run> {
    if !seg.from_words {
        return seg
            .words
            .first()
            .map(|w| Run {
                letter: w.letter.clone(),
                start: w.start,
                end: w.end,
                text: seg.text.trim().to_string(),
            })
            .into_iter()
            .filter(|r| !r.text.is_empty())
            .collect();
    }
    if seg.words.iter().all(|w| w.at.is_none()) {
        let mut out: Vec<Run> = Vec::new();
        for w in &seg.words {
            let text = w.text.trim();
            match out.last_mut() {
                Some(r) if r.letter == w.letter => {
                    r.end = w.end;
                    if !text.is_empty() {
                        if !r.text.is_empty() {
                            r.text.push(' ');
                        }
                        r.text.push_str(text);
                    }
                }
                _ => out.push(Run {
                    letter: w.letter.clone(),
                    start: w.start,
                    end: w.end,
                    text: text.to_string(),
                }),
            }
        }
        out.retain(|r| !r.text.is_empty());
        return out;
    }
    // (letter, start, end, offset in the text) per run after merging.
    let mut runs: Vec<(String, f64, f64, usize)> = Vec::new();
    // Offset of the last located word seen.
    let mut last = 0;
    let mut lead: Option<f64> = None;
    let mut i = 0;
    while i < seg.words.len() {
        let letter = &seg.words[i].letter;
        let mut j = i;
        while j + 1 < seg.words.len() && seg.words[j + 1].letter == *letter {
            j += 1;
        }
        let at = seg.words[i..=j].iter().find_map(|w| w.at);
        let (start, end) = (seg.words[i].start, seg.words[j].end);
        match (at, runs.last_mut()) {
            (None, Some(prev)) => prev.2 = end,
            (None, None) => lead = lead.or(Some(start)),
            (Some(_), Some(prev)) if prev.0 == *letter => prev.2 = end,
            (Some(at), prev) => {
                let from = prev.map_or(0, |_| run_start(&seg.text, last, at));
                runs.push((letter.clone(), lead.take().unwrap_or(start), end, from));
            }
        }
        last = seg.words[i..=j]
            .iter()
            .rev()
            .find_map(|w| w.at)
            .unwrap_or(last);
        i = j + 1;
    }
    let mut out = Vec::new();
    for (k, (letter, start, end, from)) in runs.iter().enumerate() {
        let to = runs.get(k + 1).map_or(seg.text.len(), |r| r.3);
        let text = seg
            .text
            .get(*from..to)
            .unwrap_or_default()
            .trim()
            .to_string();
        if !text.is_empty() {
            out.push(Run {
                letter: letter.clone(),
                start: *start,
                end: *end,
                text,
            });
        }
    }
    out
}

/// Speaker runs of the whole transcript: a run never spans two segments.
fn segment_runs(spoken: &Spoken) -> Vec<Run> {
    spoken.segments.iter().flat_map(runs_of).collect()
}

fn run_cues(runs: &[Run], sep: char) -> String {
    let mut out = String::new();
    for (i, r) in runs.iter().enumerate() {
        if sep == ',' {
            out.push_str(&format!("{}\n", i + 1));
        }
        let text = if sep == ',' {
            format!("{}: {}", r.letter, r.text)
        } else {
            format!("<v {}>{}", r.letter, r.text)
        };
        out.push_str(&format!(
            "{} --> {}\n{text}\n\n",
            clock(r.start, sep),
            clock(r.end.max(r.start), sep)
        ));
    }
    out
}

pub fn render_srt_speakers(spoken: &Spoken) -> String {
    run_cues(&segment_runs(spoken), ',')
}

pub fn render_vtt_speakers(spoken: &Spoken) -> String {
    format!("WEBVTT\n\n{}", run_cues(&segment_runs(spoken), '.'))
}

/// One `A: text` line per run of same-speaker words; a run continuing into the next segment joins with one space.
pub fn render_text_speakers(spoken: &Spoken) -> String {
    let mut lines: Vec<(String, String)> = Vec::new();
    for r in segment_runs(spoken) {
        match lines.last_mut() {
            Some((letter, text)) if *letter == r.letter => {
                text.push(' ');
                text.push_str(&r.text);
            }
            _ => lines.push((r.letter, r.text)),
        }
    }
    lines
        .iter()
        .map(|(l, t)| format!("{l}: {t}"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Serialize)]
pub struct DiarizedSegment {
    #[serde(rename = "type")]
    kind: &'static str,
    id: String,
    start: f64,
    end: f64,
    text: String,
    speaker: String,
}

#[derive(Serialize)]
struct DiarizedUsage {
    #[serde(rename = "type")]
    kind: &'static str,
    seconds: f64,
}

/// OpenAI's `TranscriptionDiarized`; the field order is the serialization order.
#[derive(Serialize)]
pub struct Diarized {
    task: &'static str,
    duration: f64,
    text: String,
    segments: Vec<DiarizedSegment>,
    usage: DiarizedUsage,
}

/// `diarized_json`: one segment per speaker run; `spoken` is `None` for "no speech".
pub fn diarized_json(t: &Transcription, duration_secs: f64, spoken: Option<&Spoken>) -> Diarized {
    let duration = round6(duration_secs);
    let segments = spoken
        .map(segment_runs)
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(i, r)| DiarizedSegment {
            kind: "transcript.text.segment",
            id: format!("seg_{:03}", i + 1),
            start: round6(r.start),
            end: round6(r.end.max(r.start)),
            text: r.text,
            speaker: r.letter,
        })
        .collect();
    Diarized {
        task: "transcribe",
        duration,
        text: t.text(),
        segments,
        usage: DiarizedUsage {
            kind: "duration",
            seconds: duration,
        },
    }
}

/// `verbose_json` plus `speaker` on every word and segment object; `null` when `spoken` is `None`.
pub fn verbose_json_speakers(
    t: &Transcription,
    duration_secs: f64,
    temperature: f32,
    granularities: &[String],
    spoken: Option<&Spoken>,
) -> Value {
    let mut v = verbose_json(t, duration_secs, temperature, granularities);
    if let Some(segments) = v.get_mut("segments").and_then(Value::as_array_mut) {
        for (i, s) in segments.iter_mut().enumerate() {
            s["speaker"] = spoken
                .and_then(|sp| sp.segment_speaker(i))
                .map_or(Value::Null, |l| json!(l));
        }
    }
    if let Some(words) = v.get_mut("words").and_then(Value::as_array_mut) {
        let letters: Vec<&str> = spoken
            .into_iter()
            .flat_map(|sp| sp.segments.iter().filter(|s| s.from_words))
            .flat_map(|s| s.words.iter().map(|w| w.letter.as_str()))
            .collect();
        for (i, w) in words.iter_mut().enumerate() {
            w["speaker"] = letters.get(i).map_or(Value::Null, |l| json!(l));
        }
    }
    v
}

#[cfg(test)]
mod tests {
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
        let text = " \u{2014} -10, $500  (really) \u{bf}C\u{f3}mo\u{a0}est\u{e1}s? \u{ab} oui \u{bb} three.";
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
}
