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
}

/// The words of one whisper segment; `from_words` is false when the segment had none and stands in as one word.
#[derive(Debug, Clone, PartialEq)]
pub struct SpokenSegment {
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
                })
                .collect(),
            from_words,
        })
        .collect();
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

/// A maximal run of consecutive words with one speaker.
struct Run {
    letter: String,
    start: f64,
    end: f64,
    text: String,
}

fn runs<'a>(words: impl Iterator<Item = &'a SpokenWord>) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for w in words {
        match out.last_mut() {
            Some(r) if r.letter == w.letter => {
                r.end = w.end;
                r.text.push_str(&w.text);
            }
            _ => out.push(Run {
                letter: w.letter.clone(),
                start: w.start,
                end: w.end,
                text: w.text.clone(),
            }),
        }
    }
    for r in &mut out {
        r.text = r.text.trim().to_string();
    }
    out.retain(|r| !r.text.is_empty());
    out
}

/// Speaker runs, one list per whisper segment: a run never spans two segments.
fn segment_runs(spoken: &Spoken) -> Vec<Run> {
    spoken
        .segments
        .iter()
        .flat_map(|s| runs(s.words.iter()))
        .collect()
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

/// One `A: text` line per run of consecutive words with the same letter, across segments.
pub fn render_text_speakers(spoken: &Spoken) -> String {
    runs(spoken.segments.iter().flat_map(|s| s.words.iter()))
        .iter()
        .map(|r| format!("{}: {}", r.letter, r.text))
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

    #[test]
    fn language_names() {
        assert_eq!(language_name(Some("fr")), "french");
        assert_eq!(language_name(None), "");
        assert_eq!(language_name(Some("zz")), "");
    }
}
