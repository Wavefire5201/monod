//! The recall eval set (`evals/recall.toml`): a seed file plus questions, each naming the
//! facts that must be recalled in the top [`K`](crate::memory::recall::K) and the facts that
//! must not be. `tests/recall_eval.rs` scores recall alone; the `recall` subcommand of the
//! `eval` example asks a live model with the recalled facts in the context block.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Deserialize;

use crate::memory::embed::Embedder;
use crate::memory::seed::{Seed, load_seed};
use crate::memory::{MemoryError, Store};

/// `forbid` entry meaning every keyed fact.
pub const ANY: &str = "*";

/// The question categories, in report order.
pub const CATEGORIES: [&str; 11] = [
    "keyword",
    "paraphrase",
    "entity",
    "alias",
    "one_hop",
    "unlinked",
    "superseded",
    "past",
    "forgotten",
    "distractor",
    "noise",
];

/// Categories whose questions only forbid; every other one expects at least one fact.
const FORBID_ONLY: [&str; 2] = ["forgotten", "noise"];

/// One `[[question]]`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Question {
    /// What the user asks.
    pub text: String,
    /// One of [`CATEGORIES`].
    pub category: String,
    /// Fact keys that must all be recalled.
    #[serde(default)]
    pub expect: Vec<String>,
    /// Fact keys that must not be recalled; [`ANY`] means every keyed fact.
    #[serde(default)]
    pub forbid: Vec<String>,
    /// For the live eval: the answer must contain one of these, ignoring case.
    #[serde(default)]
    pub answer_contains: Vec<String>,
}

/// The whole file.
#[derive(Debug, Clone)]
pub struct RecallSet {
    /// Facts, entities, relations and filler.
    pub seed: Seed,
    /// The questions, in file order.
    pub questions: Vec<Question>,
}

impl RecallSet {
    /// Parses and checks the file: known categories, known keys, and an `expect` on every
    /// question outside [`FORBID_ONLY`].
    ///
    /// # Errors
    /// The TOML is malformed, has unknown fields or breaks one of those rules.
    pub fn parse(text: &str) -> Result<RecallSet, String> {
        let mut table: toml::Table = toml::from_str(text).map_err(|e| e.to_string())?;
        let questions: Vec<Question> = match table.remove("question") {
            Some(v) => v.try_into().map_err(|e: toml::de::Error| e.to_string())?,
            None => Vec::new(),
        };
        let seed: Seed = toml::Value::Table(table)
            .try_into()
            .map_err(|e: toml::de::Error| e.to_string())?;
        let keys: HashSet<&str> = seed.facts.iter().map(|f| f.key.as_str()).collect();
        for q in &questions {
            let at = || format!("question {:?}", q.text);
            if !CATEGORIES.contains(&q.category.as_str()) {
                return Err(format!("{}: unknown category {:?}", at(), q.category));
            }
            if q.expect.is_empty() != FORBID_ONLY.contains(&q.category.as_str()) {
                return Err(format!(
                    "{}: only {FORBID_ONLY:?} questions have no expect",
                    at()
                ));
            }
            for k in q.expect.iter().chain(&q.forbid) {
                if !(keys.contains(k.as_str()) || k == ANY && q.forbid.contains(k)) {
                    return Err(format!("{}: unknown fact key {k:?}", at()));
                }
            }
            if let Some(k) = q.expect.iter().find(|k| q.forbid.contains(k)) {
                return Err(format!("{}: {k:?} is both expected and forbidden", at()));
            }
        }
        Ok(RecallSet { seed, questions })
    }

    /// How many questions each category has.
    #[must_use]
    pub fn counts(&self) -> BTreeMap<&str, usize> {
        let mut out = BTreeMap::new();
        for q in &self.questions {
            *out.entry(q.category.as_str()).or_default() += 1;
        }
        out
    }
}

/// Loads `set` into `store` and, with `emb`, embeds every fact not forgotten, superseded
/// ones too, as the writer does when it stores a fact (so one superseded later keeps its
/// vector). Returns each keyed fact's key by id.
///
/// # Errors
/// The seed is invalid or SQLite fails.
pub fn load(
    set: &RecallSet,
    store: &mut Store,
    emb: Option<&dyn Embedder>,
) -> Result<HashMap<i64, String>, MemoryError> {
    let ids = load_seed(store, &set.seed)?;
    if let Some(emb) = emb {
        let facts: Vec<_> = store
            .list(true)?
            .into_iter()
            .filter(|f| !f.text.is_empty() && f.forgotten.is_none())
            .collect();
        for chunk in facts.chunks(256) {
            let texts: Vec<&str> = chunk.iter().map(|f| f.text.as_str()).collect();
            let rows: Vec<_> = chunk.iter().map(|f| f.id).zip(emb.embed(&texts)).collect();
            store.put_vecs(emb.name(), &rows)?;
        }
    }
    Ok(ids.into_iter().map(|(k, id)| (id, k)).collect())
}

/// How one question's recall went.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Verdict {
    /// Expected keys that weren't recalled.
    pub missing: Vec<String>,
    /// Forbidden keys that were.
    pub forbidden: Vec<String>,
}

impl Verdict {
    /// Every expected fact recalled and no forbidden one.
    #[must_use]
    pub fn pass(&self) -> bool {
        self.missing.is_empty() && self.forbidden.is_empty()
    }
}

/// Scores the recalled facts' keys (`None` for a fact without one, such as filler).
#[must_use]
pub fn judge(q: &Question, recalled: &[Option<&str>]) -> Verdict {
    let got: Vec<&str> = recalled.iter().flatten().copied().collect();
    let any = q.forbid.iter().any(|k| k == ANY);
    Verdict {
        missing: q
            .expect
            .iter()
            .filter(|k| !got.contains(&k.as_str()))
            .cloned()
            .collect(),
        forbidden: got
            .iter()
            .filter(|k| any || q.forbid.iter().any(|f| f == *k))
            .map(|k| (*k).to_owned())
            .collect(),
    }
}

/// Whether `answer` contains one of `words`, ignoring case; true when there are none.
#[must_use]
pub fn answer_matches(answer: &str, words: &[String]) -> bool {
    let answer = answer.to_lowercase();
    words.is_empty() || words.iter().any(|w| answer.contains(&w.to_lowercase()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SET: &str = r#"
[[fact]]
key = "tea"
text = "The user drinks green tea."
kind = "preference"
created = "2026-01-01"

[[fact]]
key = "cat"
text = "The user has a cat."
kind = "fact"
created = "2026-01-01"

[[question]]
text = "what do I drink"
category = "paraphrase"
expect = ["tea"]
answer_contains = ["green"]

[[question]]
text = "how many moons does Jupiter have"
category = "noise"
forbid = ["*"]
"#;

    fn q(category: &str, expect: &[&str], forbid: &[&str]) -> Question {
        let v = |s: &[&str]| s.iter().map(|x| (*x).to_owned()).collect();
        Question {
            text: "q".into(),
            category: category.into(),
            expect: v(expect),
            forbid: v(forbid),
            answer_contains: Vec::new(),
        }
    }

    #[test]
    fn parses_seed_and_questions() {
        let set = RecallSet::parse(SET).unwrap();
        assert_eq!(set.seed.facts.len(), 2);
        assert_eq!(set.questions.len(), 2);
        assert_eq!(set.questions[0].answer_contains, ["green"]);
        assert_eq!(set.counts()["noise"], 1);
    }

    #[test]
    fn bad_sets_are_refused() {
        let with = |extra: &str| RecallSet::parse(&format!("{SET}\n{extra}"));
        for (extra, why) in [
            (
                "[[question]]\ntext = \"x\"\ncategory = \"vibes\"\nexpect = [\"tea\"]",
                "category",
            ),
            (
                "[[question]]\ntext = \"x\"\ncategory = \"keyword\"\nexpect = [\"nope\"]",
                "key",
            ),
            (
                "[[question]]\ntext = \"x\"\ncategory = \"keyword\"",
                "expect",
            ),
            (
                "[[question]]\ntext = \"x\"\ncategory = \"noise\"\nexpect = [\"tea\"]",
                "expect",
            ),
            (
                "[[question]]\ntext = \"x\"\ncategory = \"keyword\"\nexpect = [\"*\"]",
                "key",
            ),
            (
                "[[question]]\ntext = \"x\"\ncategory = \"keyword\"\nexpect = [\"tea\"]\nforbid = [\"tea\"]",
                "both",
            ),
            (
                "[[question]]\ntext = \"x\"\ncategory = \"noise\"\nmood = 1",
                "unknown field",
            ),
        ] {
            let e = with(extra).unwrap_err();
            assert!(e.contains(why), "{extra}: {e}");
        }
        let e = RecallSet::parse(&format!("surprise = 1\n{SET}")).unwrap_err();
        assert!(e.contains("unknown field"), "{e}");
    }

    #[test]
    fn judge_scores_expect_and_forbid() {
        let tea = Some("tea");
        assert!(judge(&q("keyword", &["tea"], &[]), &[None, tea]).pass());
        let v = judge(&q("keyword", &["tea"], &["cat"]), &[Some("cat"), None]);
        assert_eq!(v.missing, ["tea"]);
        assert_eq!(v.forbidden, ["cat"]);
        // "*" forbids every keyed fact but not filler.
        assert!(judge(&q("noise", &[], &["*"]), &[None, None]).pass());
        assert_eq!(
            judge(&q("noise", &[], &["*"]), &[None, tea]).forbidden,
            ["tea"]
        );
    }

    #[test]
    fn load_embeds_every_fact_not_forgotten() {
        use crate::memory::embed::HashEmbedder;
        let text = SET.replacen(
            "[[question]]",
            "[[fact]]\nkey = \"old\"\ntext = \"The user drank coffee.\"\nkind = \"fact\"\n\
             created = \"2025-01-01\"\nsuperseded_by = \"tea\"\n\n\
             [[fact]]\nkey = \"gone\"\ntext = \"The user owes Joon money.\"\nkind = \"fact\"\n\
             created = \"2025-01-01\"\nforgotten = true\n\n[[question]]",
            1,
        );
        let set = RecallSet::parse(&text).unwrap();
        let mut store = Store::open_in_memory().unwrap();
        let keys = load(&set, &mut store, Some(&HashEmbedder)).unwrap();
        assert_eq!(keys.len(), 4);
        let by_key: HashMap<&str, i64> = keys.iter().map(|(id, k)| (k.as_str(), *id)).collect();
        // The superseded fact has a vector; the forgotten one has none.
        assert!(store.missing_vecs("hash-test", 10).unwrap().is_empty());
        let n: i64 = store
            .db()
            .query_row(
                "SELECT count(*) FROM facts_vec WHERE fact_id IN (?1, ?2)",
                [by_key["old"], by_key["gone"]],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(n, 1);
    }

    #[test]
    fn answers_match_any_word_ignoring_case() {
        let w = vec!["Pixel".to_owned(), "cat".to_owned()];
        assert!(answer_matches("Your CAT is grey.", &w));
        assert!(answer_matches("pixel", &w));
        assert!(!answer_matches("No idea.", &w));
        assert!(answer_matches("anything", &[]));
    }
}
