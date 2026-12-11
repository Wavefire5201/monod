//! Secret filter (§11.2): facts that look like credentials are dropped before they are stored.

use std::sync::OnceLock;

use regex_lite::Regex;

const PATTERNS: &[&str] = &[
    r"(?:^|[^A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}",
    r"(?:^|[^A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}",
    r"(?:^|[^A-Za-z0-9])AKIA[0-9A-Z]{16}",
    r"xox[abprs]-[A-Za-z0-9-]{10,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY",
    r"eyJ[\w-]+\.[\w-]+\.[\w-]+",
    r"(?i)\b(password|passwd|pwd|passcode|passphrase|pin(?: number| code)?|token|secret|api[ _-]?key)\b[^\n]{0,20}?\s*(?:\bis\b|\bwas\b|:|=)\s*\S+",
];

/// `password <word>`, unless the word shows it is about passwords rather than a password.
const BARE_PASSWORD: &str = r"(?i)\bpassword\s+(\S+)";
const NOT_A_PASSWORD: &[&str] = &[
    "manager",
    "managers",
    "reset",
    "change",
    "changes",
    "protected",
    "to",
    "for",
    "on",
    "and",
    "in",
    "of",
    "with",
    "from",
    "that",
    "policy",
    "field",
    "file",
];

/// A run of digits with optional single space or dash separators.
const DIGIT_RUN: &str = r"[0-9](?:[ -]?[0-9])*";

struct Compiled {
    patterns: Vec<Regex>,
    bare_password: Regex,
    digit_run: Regex,
}

/// `None` when any pattern fails to compile: [`looks_secret`] then fails closed.
fn compiled() -> Option<&'static Compiled> {
    static RE: OnceLock<Option<Compiled>> = OnceLock::new();
    RE.get_or_init(|| {
        let patterns = PATTERNS
            .iter()
            .map(|p| Regex::new(p))
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        Some(Compiled {
            patterns,
            bare_password: Regex::new(BARE_PASSWORD).ok()?,
            digit_run: Regex::new(DIGIT_RUN).ok()?,
        })
    })
    .as_ref()
}

fn luhn(digits: &str) -> bool {
    let mut sum = 0;
    for (i, c) in digits
        .chars()
        .rev()
        .filter_map(|c| c.to_digit(10))
        .enumerate()
    {
        sum += if i % 2 == 1 {
            (c * 2).saturating_sub(if c > 4 { 9 } else { 0 })
        } else {
            c
        };
    }
    sum % 10 == 0
}

/// Any 13-19-digit window of a digit run passing Luhn, so a card next to other digits is caught.
fn card_number(c: &Compiled, s: &str) -> bool {
    c.digit_run.find_iter(s).any(|m| {
        let d: Vec<u8> = m.as_str().bytes().filter(u8::is_ascii_digit).collect();
        (13..=19).any(|n| d.windows(n).any(|w| std::str::from_utf8(w).is_ok_and(luhn)))
    })
}

fn bare_password(c: &Compiled, s: &str) -> bool {
    c.bare_password.captures_iter(s).any(|cap| {
        let w = cap[1]
            .trim_matches(|ch: char| !ch.is_alphanumeric())
            .to_lowercase();
        !w.is_empty() && !NOT_A_PASSWORD.contains(&w.as_str())
    })
}

fn long_mixed_token(s: &str) -> bool {
    s.split_whitespace().any(|t| {
        t.chars().count() >= 32
            && t.chars().any(|c| c.is_ascii_alphabetic())
            && t.chars().any(|c| c.is_ascii_digit())
    })
}

/// True when `s` contains something that looks like a credential, key or card number.
/// Fails closed if a pattern did not compile. Long letters+digits tokens are dropped wherever
/// they sit (URLs, paths, emails, UUIDs): a query string or filename can carry a key, so this
/// over-drops on purpose.
#[must_use]
pub fn looks_secret(s: &str) -> bool {
    let Some(c) = compiled() else { return true };
    c.patterns.iter().any(|r| r.is_match(s))
        || bare_password(c, s)
        || card_number(c, s)
        || long_mixed_token(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_pattern_is_caught() {
        let hits = [
            format!("key sk-{}", "a".repeat(40)),
            format!("tok ghp_{}", "B1".repeat(15)),
            format!("AKIA{}", "Q7".repeat(8)),
            format!("xoxb-{}", "1234567890-abc"),
            format!("-----BEGIN RSA {} KEY-----", "PRIVATE"),
            format!("eyJ{}.{}.{}", "abc", "def", "ghi"),
            "4111 1111 1111 1111".to_string(),
            "card 4111-1111-1111-1111 on file".to_string(),
            "my wifi password is hunter2".to_string(),
            "PIN: 4821".to_string(),
            "The API key = abc".to_string(),
            format!("blob {}", "a1".repeat(16)),
        ];
        for h in &hits {
            assert!(looks_secret(h), "should be secret: {}", h.len());
        }
    }

    #[test]
    fn ordinary_facts_pass() {
        for s in [
            "The user's sister is Mei.",
            "Prefers Celsius.",
            "Phone ends in 42",
            "Lives at 12 Rua Augusta",
            "Order number 1111 1111 1111 1111",
            "uses the password manager Bitwarden",
            "Has a pin on the map of Lisbon",
        ] {
            assert!(!looks_secret(s), "should pass: {s}");
        }
    }

    #[test]
    fn long_token_inside_url_is_still_dropped_by_design() {
        let url = format!("Bookmarked https://example.com/a?id={}", "x9".repeat(20));
        assert!(looks_secret(&url));
    }

    #[test]
    fn luhn_checks() {
        assert!(luhn("4111111111111111"));
        assert!(!luhn("4111111111111112"));
    }

    #[test]
    fn github_tokens_without_digits() {
        assert!(looks_secret(&format!("ghp_{}", "q".repeat(36))));
        assert!(looks_secret(&format!("gho_{}", "Q".repeat(36))));
    }

    #[test]
    fn cards_inside_longer_digit_runs() {
        for s in [
            "Paid 15 4111 1111 1111 1111",
            "2026-12-10 4111111111111111",
            "4111 1111 1111 1111 12/27",
            "5500 0000 0000 0004",
            "3782 822463 10005",
        ] {
            assert!(looks_secret(s), "card: {s}");
        }
    }

    #[test]
    fn patterns_all_compile() {
        let c = compiled().expect("patterns compile");
        assert_eq!(c.patterns.len(), PATTERNS.len());
    }

    #[test]
    fn keyword_rule_catches_variants() {
        for s in [
            "my password is x1",
            "passwd: abc",
            "pwd = abc",
            "the passcode was 9",
            "passphrase: correct horse",
            "PIN number is 4821",
            "pin code: 4821",
            "the token is abc",
            "secret = abc",
            "api key is abc",
            "apikey=abc",
            "api_key: abc",
            "api-key = abc",
            "the password for the wifi is hunter2",
            "password hunter2",
        ] {
            assert!(looks_secret(s), "keyword: {s}");
        }
    }

    #[test]
    fn keyword_rule_negatives() {
        for s in [
            "uses the password manager Bitwarden",
            "wants to reset my password",
            "password reset emails are slow",
            "Has a pin on the map of Lisbon",
        ] {
            assert!(!looks_secret(s), "negative: {s}");
        }
    }

    #[test]
    fn key_prefixes_need_a_left_boundary() {
        assert!(!looks_secret("disk-encryption-research"));
        assert!(looks_secret(&format!("key:sk-{}", "a".repeat(20))));
        assert!(looks_secret(&format!("(AKIA{})", "Q7".repeat(8))));
    }

    #[test]
    fn near_misses_pass() {
        assert!(!looks_secret(&"a".repeat(40)));
        assert!(!looks_secret(&"1".repeat(40)));
        assert!(!looks_secret(&format!("{}1", "a".repeat(30))));
    }

    #[test]
    fn paths_emails_and_uuids_with_long_mixed_tokens_are_dropped_by_design() {
        for s in [
            format!("file /home/sam/{}/notes.txt", "a1".repeat(16)),
            format!("mail {}@example.com", "a1".repeat(16)),
            "id 123e4567-e89b-12d3-a456-426614174000".to_string(),
        ] {
            assert!(looks_secret(&s), "{s}");
        }
    }
}
