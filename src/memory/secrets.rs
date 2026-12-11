//! Secret filter (§11.2): facts that look like credentials are dropped before they are stored.

use std::sync::OnceLock;

use regex_lite::Regex;

const PATTERNS: &[&str] = &[
    r"sk-[A-Za-z0-9_-]{16,}",
    r"gh[pousr]_[A-Za-z0-9]{20,}",
    r"AKIA[0-9A-Z]{16}",
    r"xox[abprs]-[A-Za-z0-9-]{10,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY",
    r"eyJ[\w-]+\.[\w-]+\.[\w-]+",
    r"(?i)\b(password|passcode|passphrase|pin|api key|token|secret)\b\s*(is|was|:|=)\s*\S+",
];

/// Digits with optional single space or dash separators, 13-19 digits in all.
const CARD: &str = r"[0-9](?:[ -]?[0-9]){12,18}";

fn compiled() -> &'static (Vec<Regex>, Option<Regex>) {
    static RE: OnceLock<(Vec<Regex>, Option<Regex>)> = OnceLock::new();
    RE.get_or_init(|| {
        let pats = PATTERNS.iter().filter_map(|p| Regex::new(p).ok()).collect();
        (pats, Regex::new(CARD).ok())
    })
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

fn long_mixed_token(s: &str) -> bool {
    s.split_whitespace().any(|t| {
        t.chars().count() >= 32
            && t.chars().any(|c| c.is_ascii_alphabetic())
            && t.chars().any(|c| c.is_ascii_digit())
    })
}

/// True when `s` contains something that looks like a credential, key or card number.
/// URLs get no exemption: a query string can carry a key.
#[must_use]
pub fn looks_secret(s: &str) -> bool {
    let (pats, card) = compiled();
    pats.iter().any(|r| r.is_match(s))
        || card
            .iter()
            .flat_map(|r| r.find_iter(s))
            .any(|m| luhn(m.as_str()))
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
            "Order number 4111 1111 1111 1112",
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
}
