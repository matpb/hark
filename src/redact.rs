//! Removes file system paths from log lines and client messages.

/// Replaces every path (a `C:` drive prefix, or a word with `/` or `\` that looks like a path, and the rest
/// of a spaced path) with `<path>`, so log lines and client messages never carry file system layout.
pub(crate) fn strip_paths(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        if is_path_word(words[i]) {
            out.push("<path>");
            i = path_end(&words, i) + 1;
        } else {
            out.push(words[i]);
            i += 1;
        }
    }
    out.join(" ")
}

/// `strip_paths` for text that holds a path; any other text comes back byte for byte.
pub(crate) fn strip_any_path(text: String) -> String {
    if text.split_whitespace().any(is_path_word) {
        strip_paths(&text)
    } else {
        text
    }
}

/// A word with one separator, such as `Input/output`, needs a path's start or an extension.
fn is_path_word(w: &str) -> bool {
    let separators = w.matches(['/', '\\']).count();
    has_drive(w.trim_start_matches(['(', '"', '\'', '[']))
        || (separators > 0 && (separators > 1 || starts_path(w) || has_extension(w)))
}

pub(crate) fn has_drive(w: &str) -> bool {
    let b = w.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

/// Last word of the path at `words[start]`: its closing quote, else the last word before punctuation or a new
/// path that has a separator or first gives the name an extension.
fn path_end(words: &[&str], start: usize) -> usize {
    let first = words[start].trim_start_matches(['(', '[']);
    if let Some(quote) = first.chars().next().filter(|c| matches!(c, '"' | '\'')) {
        let closes = |w: &&str| {
            w.trim_end_matches([':', ',', ';', '.', ')', ']'])
                .ends_with(quote)
        };
        if let Some(n) = words[start..].iter().position(closes) {
            return start + n;
        }
    }
    let mut end = start;
    for i in start + 1..words.len() {
        let w = words[i];
        if words[i - 1].ends_with([':', ',', ';', ')', ']', '"', '\'']) || starts_path(w) {
            break;
        }
        // Inside a path any separator continues it.
        if w.contains(['/', '\\']) || (!has_extension(words[end]) && has_extension(w)) {
            end = i;
        }
    }
    end
}

fn starts_path(w: &str) -> bool {
    let w = w.trim_start_matches(['(', '"', '\'', '[']);
    w.starts_with(['/', '\\', '~'])
        || ["./", "../", ".\\", "..\\"]
            .iter()
            .any(|p| w.starts_with(p))
        || has_drive(w)
}

fn has_extension(w: &str) -> bool {
    let w = w.trim_end_matches(['.', ':', ',', ';', ')', ']', '"', '\'']);
    let name = w.rsplit(['/', '\\']).next().unwrap_or(w);
    let name = name.split(':').next().unwrap_or(name);
    name.rsplit_once('.').is_some_and(|(stem, ext)| {
        !stem.is_empty()
            && (2..=8).contains(&ext.len())
            && ext.chars().all(|c| c.is_ascii_alphanumeric())
            && ext.chars().any(|c| c.is_ascii_alphabetic())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_like_words_are_stripped_from_error_text() {
        assert_eq!(
            strip_paths("failed at /home/user/x.rs:4 with oops"),
            "failed at <path> with oops"
        );
        assert_eq!(strip_paths("plain text"), "plain text");
        assert_eq!(
            strip_paths(r"failed at C:\Users\bob\x.rs:4 and (D:\tmp) or ..\up with oops"),
            "failed at <path> and <path> or <path> with oops"
        );
    }

    #[test]
    fn a_path_with_spaces_is_stripped_whole() {
        for (text, want) in [
            ("/home/you/My Models/x.gguf: not found", "<path> not found"),
            (
                "cannot load /srv/My Models Backup/x.gguf: bad magic",
                "cannot load <path> bad magic",
            ),
            (
                "cannot load /srv/models/My Model.gguf",
                "cannot load <path>",
            ),
            (
                r"load C:\Program Files (x86)\hark\x.dll failed",
                "load <path> failed",
            ),
            (
                "cannot open \"/srv/My Models\": denied",
                "cannot open <path> denied",
            ),
            (
                "remove '/srv/the model's old files' today",
                "remove <path> today",
            ),
            (
                "copy /srv/a to /srv/My Files/b failed",
                "copy <path> to <path> failed",
            ),
            (
                "open /etc/hosts failed, see the log",
                "open <path> failed, see the log",
            ),
            (
                "/srv/x.gguf is not a model.bin",
                "<path> is not a model.bin",
            ),
        ] {
            assert_eq!(strip_paths(text), want, "{text}");
        }
    }

    #[test]
    fn a_word_with_one_slash_is_a_path_only_when_it_looks_like_one() {
        for text in [
            "Input/output error (os error 5)",
            "audio/wav  is not supported",
            "(and/or) 24/7",
        ] {
            assert_eq!(strip_any_path(text.into()), text);
        }
        assert_eq!(
            strip_paths("Input/output error (os error 5)"),
            "Input/output error (os error 5)"
        );
        for word in [
            "models/base.bin",
            "a/b/c",
            r"a\b\c",
            "/tmp",
            "~/models",
            "./run",
            "../up",
            r".\run",
            r"\\server",
            "C:",
            "(/tmp)",
        ] {
            assert_eq!(
                strip_paths(&format!("open {word}")),
                "open <path>",
                "{word}"
            );
        }
        assert_eq!(
            strip_paths("cannot open /srv/My Models/old: Input/output error"),
            "cannot open <path> Input/output error"
        );
    }
}
