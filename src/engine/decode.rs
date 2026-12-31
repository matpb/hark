//! One `full` call on a whisper state: parameters, prompt, segments and the loop repair.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

use whisper_rs::{FullParams, SamplingStrategy, WhisperError, WhisperState};

use super::DecodeOptions;
use super::whisper_backend::{Loaded, is_device_fault, is_transient};
use crate::pipeline::{self, PromptStyle, PromptTooLong, Segment, TokenInfo};
use crate::scheduler::ChunkOut;

pub(super) enum DecodeFailure {
    Aborted,
    Whisper(WhisperError),
    Prompt(PromptTooLong),
}

impl From<WhisperError> for DecodeFailure {
    fn from(e: WhisperError) -> Self {
        DecodeFailure::Whisper(e)
    }
}

/// Handed to whisper.cpp as the abort callback's user data; lives on the caller's stack for one `full`.
struct AbortCtx<'a> {
    flag: &'a AtomicBool,
    tripped: AtomicBool,
}

/// ggml aborts the graph step when this returns true (whisper.cpp:2463 and :2985).
unsafe extern "C" fn abort_trampoline(user_data: *mut std::ffi::c_void) -> bool {
    // SAFETY: user_data is the &AbortCtx we passed to whisper.cpp, alive for the whole `full` call.
    let ctx = unsafe { &*(user_data as *const AbortCtx) };
    let stop = ctx.flag.load(Ordering::SeqCst);
    if stop {
        ctx.tripped.store(true, Ordering::SeqCst);
    }
    stop
}

/// Start of a repair re-decode relative to the chunk start, 500 ms before a loop's first segment.
const REPAIR_LEAD_SECS: f64 = 0.5;
/// `entropy_thold` of the repair pass: widened so whisper's temperature fallback trips on a loop.
const REPAIR_ENTROPY_THOLD: f32 = 2.9;

/// Where a repetition or collapsed-timestamp run starts in `segments`, minus the lead.
/// The result is clamped to the chunk start.
pub(super) fn repair_start(segments: &[Segment], chunk_start_secs: f64) -> Option<f64> {
    let (_, reports) = pipeline::guard_repetitions(segments.to_vec());
    let repeats = reports.iter().map(|r| r.start);
    let collapsed = pipeline::collapsed_runs(segments, pipeline::COLLAPSED_REPAIR_MIN_WORDS)
        .into_iter()
        .map(|(start, _)| start);
    let earliest = repeats.chain(collapsed).reduce(f64::min)?;
    Some((earliest - REPAIR_LEAD_SECS).max(chunk_start_secs))
}

/// Originals before `from` trimmed to the cut, then `repaired` minus words repeated at the junction,
/// then originals starting after the repair when it stops over 1 s short of `chunk_end`.
pub(super) fn splice_repair(
    original: Vec<Segment>,
    repaired: Vec<Segment>,
    from: f64,
    chunk_end: f64,
) -> Vec<Segment> {
    if repaired.is_empty() {
        return original;
    }
    let cut = repaired
        .iter()
        .map(|s| s.start)
        .fold(f64::INFINITY, f64::min);
    let repair_end = repaired.iter().map(|s| s.end).fold(f64::MIN, f64::max);
    let tail: Vec<Segment> = if repair_end < chunk_end - 1.0 {
        original
            .iter()
            .filter(|s| s.start >= repair_end)
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    let mut out: Vec<Segment> = Vec::new();
    for mut s in original.into_iter().filter(|s| s.start < from) {
        if s.end > cut {
            let had_words = !s.words.is_empty();
            s.end = cut.max(s.start);
            s.words.retain(|w| w.start < cut);
            for w in &mut s.words {
                w.end = w.end.min(cut);
            }
            if had_words {
                if s.words.is_empty() {
                    continue;
                }
                let words = std::mem::take(&mut s.words);
                s = pipeline::with_words(s, words);
            }
        }
        out.push(s);
    }
    let kept_words: Vec<pipeline::Word> = out.iter().flat_map(|s| s.words.clone()).collect();
    let repaired_words: Vec<pipeline::Word> =
        repaired.iter().flat_map(|s| s.words.clone()).collect();
    let mut to_drop = pipeline::junction_overlap(&kept_words, &repaired_words);
    for mut s in repaired {
        let n = s.words.len();
        if to_drop == 0 || n == 0 {
            out.push(s);
        } else if n > to_drop {
            let words = s.words.split_off(to_drop);
            to_drop = 0;
            out.push(pipeline::with_words(s, words));
        } else {
            to_drop -= n;
        }
    }
    out.extend(tail);
    out
}

/// Segments of the last `full` call on `state`, on the absolute timeline.
fn collect_segments(
    loaded: &Loaded,
    state: &WhisperState,
    offset_samples: usize,
) -> Result<Vec<Segment>, DecodeFailure> {
    let offset_secs = offset_samples as f64 / f64::from(crate::audio::SAMPLE_RATE);
    let mut segments = Vec::new();
    for i in 0..state.full_n_segments() {
        let Some(seg) = state.get_segment(i) else {
            continue;
        };
        let text = seg.to_str_lossy()?.into_owned();
        let mut tokens = Vec::new();
        for j in 0..seg.n_tokens() {
            let Some(tok) = seg.get_token(j) else {
                continue;
            };
            let d = tok.token_data();
            tokens.push(TokenInfo {
                id: d.id,
                bytes: tok.to_bytes().map(<[u8]>::to_vec).unwrap_or_default(),
                t0: d.t0,
                t1: d.t1,
                t_dtw: d.t_dtw,
                plog: d.plog,
            });
        }
        segments.push(Segment {
            id: 0,
            seek_cs: (offset_samples / 160) as i64,
            start: offset_secs + seg.start_timestamp() as f64 * 0.01,
            end: offset_secs + seg.end_timestamp() as f64 * 0.01,
            text,
            tokens: tokens.iter().map(|t| t.id).collect(),
            avg_logprob: pipeline::mean_logprob(&tokens, loaded.eot),
            no_speech_prob: f64::from(seg.no_speech_probability()),
            words: pipeline::words_from_tokens(
                &tokens,
                loaded.eot,
                loaded.uses_dtw,
                offset_secs,
                offset_secs + seg.end_timestamp() as f64 * 0.01,
            ),
        });
    }
    Ok(segments)
}

/// Decode parameters shared by the main pass and the repair pass.
fn make_params<'a>(
    opts: &DecodeOptions,
    prompt: Option<&'a str>,
    threads: i32,
    abort_ctx: &'a AbortCtx<'_>,
    language: Option<&'a str>,
) -> FullParams<'a, 'a> {
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_token_timestamps(true);
    params.set_suppress_blank(true);
    params.set_no_context(true);
    params.set_temperature(opts.temperature);
    params.set_temperature_inc(0.2);
    params.set_entropy_thold(2.4);
    params.set_logprob_thold(-1.0);
    params.set_no_speech_thold(0.6);
    params.set_n_threads(threads);
    params.set_language(language);
    if let Some(p) = prompt {
        params.set_initial_prompt(p);
    }
    // SAFETY: abort_ctx outlives every `full` of the caller, and the callback only reads atomics.
    unsafe {
        params.set_abort_callback(Some(abort_trampoline));
        params.set_abort_callback_user_data(abort_ctx as *const AbortCtx as *mut std::ffi::c_void);
    }
    params
}

/// The initial prompt of a request: profile terms, keywords and the request prompt in `style`, without NUL prompts.
pub(super) fn initial_prompt(
    opts: &DecodeOptions,
    style: PromptStyle,
    limit: usize,
    count: &dyn Fn(&str) -> usize,
) -> Result<Option<String>, PromptTooLong> {
    pipeline::build_initial_prompt(
        &opts.vocabulary,
        &opts.keywords,
        opts.prompt.as_deref(),
        style,
        limit,
        count,
    )
    .map(|p| p.filter(|p| !p.contains('\0')))
}

/// Prompt tokens whisper.cpp keeps after the prev marker: max_prompt_ctx - 1 (whisper.cpp:7152).
pub(super) fn prompt_token_limit(n_text_ctx: i32) -> usize {
    ((n_text_ctx.max(2) / 2) as usize).saturating_sub(1)
}

/// Profile terms, keywords, then the terms of a list-style request prompt, exact duplicates removed.
pub(super) fn vocabulary_terms(opts: &DecodeOptions) -> Vec<String> {
    let mut terms = opts.vocabulary.clone();
    terms.extend(opts.keywords.iter().cloned());
    if let Some(p) = opts.prompt.as_deref() {
        terms.extend(pipeline::prompt_terms(p));
    }
    let mut seen = HashSet::new();
    terms.retain(|t| seen.insert(t.clone()));
    terms
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_chunk(
    loaded: &Loaded,
    state: &mut WhisperState,
    audio: &[f32],
    offset_samples: usize,
    opts: &DecodeOptions,
    language: Option<&str>,
    threads: i32,
    style: PromptStyle,
    abort: &AtomicBool,
) -> Result<ChunkOut, DecodeFailure> {
    let limit = prompt_token_limit(loaded.ctx.n_text_ctx());
    let count = |t: &str| {
        loaded
            .ctx
            .tokenize(t, t.len() + 8)
            .map_or(t.len(), |v| v.len())
    };
    let prompt = initial_prompt(opts, style, limit, &count).map_err(DecodeFailure::Prompt)?;
    let terms = vocabulary_terms(opts);
    let abort_ctx = AbortCtx {
        flag: abort,
        tripped: AtomicBool::new(false),
    };
    let ran = state.full(
        make_params(opts, prompt.as_deref(), threads, &abort_ctx, language),
        audio,
    );
    // A tripped callback means whisper stopped early, so even an Ok result may be truncated.
    if abort_ctx.tripped.load(Ordering::SeqCst) {
        return Err(DecodeFailure::Aborted);
    }
    ran?;

    let detected = whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_string);
    let mut segments = collect_segments(loaded, state, offset_samples)?;

    let chunk_start = offset_samples as f64 / f64::from(crate::audio::SAMPLE_RATE);
    let chunk_end = chunk_start + audio.len() as f64 / f64::from(crate::audio::SAMPLE_RATE);
    if let Some(from) = repair_start(&segments, chunk_start) {
        let rel = (((from - chunk_start) * f64::from(crate::audio::SAMPLE_RATE)) as usize)
            .min(audio.len());
        if audio.len() - rel >= pipeline::MIN_CHUNK {
            let pinned = language.map(str::to_string).or_else(|| detected.clone());
            let mut repair = make_params(
                opts,
                prompt.as_deref(),
                threads,
                &abort_ctx,
                pinned.as_deref(),
            );
            repair.set_n_max_text_ctx(0);
            repair.set_entropy_thold(REPAIR_ENTROPY_THOLD);
            let ran = state.full(repair, &audio[rel..]);
            if abort_ctx.tripped.load(Ordering::SeqCst) {
                return Err(DecodeFailure::Aborted);
            }
            match ran {
                Ok(()) => {
                    let repaired = collect_segments(loaded, state, offset_samples + rel)?;
                    let original_from: Vec<Segment> =
                        segments.iter().filter(|s| s.end > from).cloned().collect();
                    let before = pipeline::damage(&original_from);
                    let after = pipeline::damage(&repaired);
                    if after < before {
                        tracing::info!(
                            from = format_args!("{from:.1}"),
                            damage_before = before,
                            damage_after = after,
                            "re-decoded a looped span"
                        );
                        segments = splice_repair(segments, repaired, from, chunk_end);
                    } else {
                        tracing::warn!(
                            from = format_args!("{from:.1}"),
                            "repair pass looped too; keeping the original"
                        );
                    }
                }
                Err(e @ WhisperError::GenericError(-7)) => return Err(e.into()),
                Err(e) if is_device_fault(&e) || is_transient(&e) => return Err(e.into()),
                Err(e) => tracing::warn!(error = %e, "repair decode failed; keeping the original"),
            }
        }
    }
    let (mut segments, dropped) = pipeline::drop_collapsed_tail(segments, chunk_end);
    if dropped > 0 {
        tracing::info!("dropped collapsed tail words={dropped}");
    }
    if !terms.is_empty() {
        for seg in &mut segments {
            seg.text = pipeline::canonical_case(&seg.text, &terms);
            for w in &mut seg.words {
                w.word = pipeline::canonical_case(&w.word, &terms);
            }
        }
    }
    Ok(ChunkOut { segments, detected })
}
