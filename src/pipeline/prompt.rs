//! Whisper's initial prompt from vocabulary terms, keywords and the request prompt.

/// How vocabulary terms are written into whisper's initial prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptStyle {
    #[default]
    Sentence,
    List,
}

/// "We talked about A, B and C." One term: "We talked about A." Two: "We talked about A and B." No terms: "".
pub fn sentence(terms: &[String]) -> String {
    let Some((last, head)) = terms.split_last() else {
        return String::new();
    };
    let mut out = String::from("We talked about ");
    if !head.is_empty() {
        out.push_str(&head.join(", "));
        out.push_str(" and ");
    }
    out.push_str(last);
    out.push('.');
    out
}

/// Request keywords and prompt that do not fit whisper's prompt window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptTooLong {
    pub needed: usize,
    pub limit: usize,
}

/// Profile terms, keywords, then the request prompt, in `style`. Over `limit` tokens (per `count`) profile
/// terms drop from the end; with keywords, a prompt over `limit` even without them is an error.
pub fn build_initial_prompt(
    terms: &[String],
    keywords: &[String],
    request: Option<&str>,
    style: PromptStyle,
    limit: usize,
    count: &dyn Fn(&str) -> usize,
) -> Result<Option<String>, PromptTooLong> {
    let request = request.map(str::trim).filter(|p| !p.is_empty());
    let prompt_list = match style {
        PromptStyle::Sentence => request
            .map(prompt_terms)
            .filter(|t| t.len() >= 2)
            .unwrap_or_default(),
        PromptStyle::List => Vec::new(),
    };
    let prose = if prompt_list.is_empty() {
        request
    } else {
        None
    };
    let keyword_keys: Vec<String> = keywords.iter().map(|k| k.to_lowercase()).collect();
    let request_terms: Vec<String> = keywords
        .iter()
        .cloned()
        .chain(
            prompt_list
                .into_iter()
                .filter(|t| !keyword_keys.contains(&t.to_lowercase())),
        )
        .collect();
    let profile: Vec<String> = if request_terms.is_empty() {
        terms.to_vec()
    } else {
        let lower: Vec<String> = request_terms.iter().map(|t| t.to_lowercase()).collect();
        terms
            .iter()
            .filter(|t| !lower.contains(&t.to_lowercase()))
            .cloned()
            .collect()
    };
    let compose = |n: usize| -> String {
        let all: Vec<String> = profile[..n].iter().chain(&request_terms).cloned().collect();
        let head = match style {
            PromptStyle::List => all.join(", "),
            PromptStyle::Sentence => sentence(&all),
        };
        [head.as_str(), prose.unwrap_or_default()]
            .into_iter()
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    };
    if !keywords.is_empty() {
        let needed = count(&compose(0));
        if needed > limit {
            return Err(PromptTooLong { needed, limit });
        }
    }
    let (mut lo, mut hi) = (0usize, profile.len());
    if hi > 0 && count(&compose(hi)) <= limit {
        lo = hi;
    }
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if count(&compose(mid)) <= limit {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let prompt = compose(lo);
    Ok((!prompt.is_empty()).then_some(prompt))
}

/// Terms of a prompt that is a plain list (items split on ',' and '\n', 1 to 4 words, at most 40
/// chars, not ending in '.', '?' or '!'); an empty Vec when any item fails that, as for prose.
pub fn prompt_terms(prompt: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for item in prompt.split([',', '\n']).map(str::trim) {
        if item.is_empty() {
            continue;
        }
        let words = item.split_whitespace().count();
        if words > 4 || item.chars().count() > 40 || item.ends_with(['.', '?', '!']) {
            return Vec::new();
        }
        terms.push(item.to_string());
    }
    terms
}

#[cfg(test)]
mod tests;
