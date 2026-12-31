//! Whole-word rewrites of the transcript: vocabulary casing and `[corrections]`.

use super::Segment;

/// Byte length of the prefix of `text` that equals `term` ignoring case, if any.
fn match_len(text: &str, term: &str) -> Option<usize> {
    let mut chars = text.char_indices();
    for t in term.chars() {
        let (_, c) = chars.next()?;
        if !c.to_lowercase().eq(t.to_lowercase()) {
            return None;
        }
    }
    Some(chars.next().map_or(text.len(), |(i, _)| i))
}

/// Rewrites whole-word, case-insensitive matches of `terms` to their spelling, only for terms with an
/// uppercase letter after the first ("OKAPI", "DataGrid"); "Laravel" or "tmux" stay as decoded.
pub fn canonical_case(text: &str, terms: &[String]) -> String {
    let mut mixed: Vec<&str> = terms
        .iter()
        .map(|t| t.trim())
        .filter(|t| t.chars().skip(1).any(char::is_uppercase))
        .collect();
    if mixed.is_empty() {
        return text.to_string();
    }
    mixed.sort_by_key(|t| std::cmp::Reverse(t.chars().count()));
    let pairs: Vec<(&str, &str)> = mixed.into_iter().map(|t| (t, t)).collect();
    scan_words(text, 0..text.len(), &pairs, false)
}

/// Replaces whole words equal to a rule's `from`, ignoring case, with its `to`; longest `from`
/// first. A word glued into a compound such as a URL, an address or a path stays.
pub fn replace_words(text: &str, rules: &[(String, String)]) -> String {
    if rules.is_empty() {
        return text.to_string();
    }
    scan_words(text, 0..text.len(), &correction_pairs(rules), true)
}

fn correction_pairs(rules: &[(String, String)]) -> Vec<(&str, &str)> {
    let mut pairs: Vec<(&str, &str)> = rules
        .iter()
        .map(|(from, to)| (from.as_str(), to.as_str()))
        .collect();
    pairs.sort_by_key(|(from, _)| std::cmp::Reverse(from.chars().count()));
    pairs
}

/// Applies the rules to the text and the words of every segment.
pub fn correct_segments(segments: &mut [Segment], rules: &[(String, String)]) {
    if rules.is_empty() {
        return;
    }
    let pairs = correction_pairs(rules);
    for seg in segments {
        // A word lost its edge punctuation, so what it is glued to shows only in the text.
        let mut from = 0;
        for w in &mut seg.words {
            let token = w.word.trim();
            let Some(at) = seg.text[from..].find(token) else {
                w.word = replace_words(&w.word, rules);
                continue;
            };
            let span = from + at..from + at + token.len();
            from = span.end;
            let lead = w.word.len() - w.word.trim_start().len();
            let corrected = scan_words(&seg.text, span.clone(), &pairs, true);
            w.word.replace_range(lead..lead + span.len(), &corrected);
        }
        seg.text = replace_words(&seg.text, rules);
    }
}

/// True when a joiner next to `text[start..end]` makes it part of a longer token.
fn is_glued(text: &str, start: usize, end: usize) -> bool {
    fn joins(mut side: impl Iterator<Item = char>) -> bool {
        match side.next() {
            Some('@' | '/' | '\\' | '_') => true,
            Some('-' | '.' | ':') => side.next().is_some_and(char::is_alphanumeric),
            _ => false,
        }
    }
    joins(text[..start].chars().rev()) || joins(text[end..].chars())
}

/// One left-to-right pass over `text[range]`: at each word start the first matching `from` is
/// written as its `to`. The whole text decides where a word starts and ends.
fn scan_words(
    text: &str,
    range: std::ops::Range<usize>,
    pairs: &[(&str, &str)],
    skip_glued: bool,
) -> String {
    let mut out = String::with_capacity(range.len());
    let mut i = range.start;
    let mut prev_alnum = text[..i]
        .chars()
        .next_back()
        .is_some_and(char::is_alphanumeric);
    while i < range.end {
        let rest = &text[i..range.end];
        let found = if prev_alnum {
            None
        } else {
            pairs.iter().find_map(|&(from, to)| {
                let n = match_len(rest, from)?;
                let after_ok = !text[i + n..]
                    .chars()
                    .next()
                    .is_some_and(char::is_alphanumeric);
                (after_ok && !(skip_glued && is_glued(text, i, i + n))).then_some((n, to))
            })
        };
        if let Some((n, to)) = found {
            out.push_str(to);
            i += n;
            prev_alnum = true;
            continue;
        }
        let Some(c) = rest.chars().next() else { break };
        out.push(c);
        prev_alnum = c.is_alphanumeric();
        i += c.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests;
