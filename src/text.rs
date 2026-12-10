//! Text helpers: markdown stripping for spoken replies and sanitising of outside text.

/// Strips the markdown models slip into: `**`/`__` emphasis, leading `#`/`-`/`*`/`•`/`1.`
/// markers and backticks. Ports hermes-wake's `plain`.
#[must_use]
pub fn plain(s: &str) -> String {
    let unemphasised = strip_emphasis(s);
    let lines: Vec<&str> = unemphasised.split('\n').map(strip_marker).collect();
    lines.join("\n").replace('`', "")
}

/// Drops `**x**` and `__x__` pairs on one line, keeping `x`.
fn strip_emphasis(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(c) = rest.chars().next() {
        let marker = ["**", "__"].into_iter().find(|m| rest.starts_with(m));
        if let Some(m) = marker {
            let body = &rest[m.len()..];
            // The shortest non-empty body that ends in the same marker, on this line.
            let first = body.chars().next().map_or(0, char::len_utf8);
            if first > 0
                && !body.starts_with('\n')
                && let Some(end) = body[first..].find(m)
                && !body[..first + end].contains('\n')
            {
                out.push_str(&body[..first + end]);
                rest = &body[first + end + m.len()..];
                continue;
            }
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

/// Removes one leading heading or list marker (and the space after it) from a line.
fn strip_marker(line: &str) -> &str {
    let indent = line
        .chars()
        .take(3)
        .take_while(|c| c.is_whitespace())
        .map(char::len_utf8)
        .sum::<usize>();
    let t = &line[indent..];
    let after = if let Some(r) = t.strip_prefix(['-', '*', '•']) {
        r
    } else if t.starts_with('#') {
        t.trim_start_matches('#')
    } else {
        let digits = t.trim_start_matches(|c: char| c.is_ascii_digit());
        match digits.strip_prefix('.') {
            Some(r) if digits.len() < t.len() => r,
            _ => return line,
        }
    };
    if after.starts_with(char::is_whitespace) {
        after.trim_start()
    } else {
        line
    }
}

/// One line, no angle brackets or control characters, whitespace collapsed, at most `max` chars.
pub(crate) fn single_line(s: &str, max: usize) -> String {
    s.chars()
        .map(|c| {
            if c.is_control() || c == '<' || c == '>' {
                ' '
            } else {
                c
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max)
        .collect::<String>()
        .trim_end()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_matches_brief() {
        assert_eq!(plain("**Timer** set:\n- one\n`x`"), "Timer set:\none\nx");
    }

    #[test]
    fn plain_more_markdown() {
        assert_eq!(plain("__hi__ there"), "hi there");
        assert_eq!(
            plain("# Title\n## Sub\n• dot\n* star\n1. a\n12. b"),
            "Title\nSub\ndot\nstar\na\nb"
        );
        assert_eq!(plain("  - indented"), "indented");
        assert_eq!(plain("`a` and `b`"), "a and b");
    }

    #[test]
    fn plain_leaves_ordinary_text() {
        let s = "It's a well-known 5-day thing, 3.5 miles, - not a list.";
        assert_eq!(plain(s), s);
        assert_eq!(
            plain("-5 degrees\n2024.\nnot **closed"),
            "-5 degrees\n2024.\nnot **closed"
        );
        assert_eq!(plain("****"), "****");
    }

    #[test]
    fn single_line_sanitises() {
        assert_eq!(single_line("a<b>\n\tc\u{7}d   e", 100), "a b c d e");
        assert_eq!(single_line("abcdef", 3), "abc");
    }
}
