//! Recall (§11.3): no LLM. FTS5 BM25 top 20 and vector top 20, fused by reciprocal rank,
//! plus one hop of entity expansion, over the facts that are still valid (or, when the query
//! asks about the past, every fact not forgotten), with a small recency boost.

use std::collections::HashMap;

use jiff::Timestamp;
use jiff::tz::TimeZone;

use super::embed::Embedder;
use super::{Fact, MemoryError, Store};
use crate::prompt::count_tokens;

/// Facts recalled per turn.
pub const K: usize = 8;

/// Token cap on the rendered lines.
pub const TOKEN_CAP: usize = 400;

/// What a recall returns at most, and as of when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecallOpts {
    /// Most facts returned.
    pub k: usize,
    /// Most tokens the rendered lines may take.
    pub token_cap: usize,
    /// The current time, for the recency boost.
    pub now: Timestamp,
}

impl RecallOpts {
    /// [`K`] facts within [`TOKEN_CAP`] tokens, as of `now`.
    #[must_use]
    pub fn new(now: Timestamp) -> RecallOpts {
        RecallOpts {
            k: K,
            token_cap: TOKEN_CAP,
            now,
        }
    }
}

/// Which legs found a fact.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Via {
    /// The keyword search.
    pub fts: bool,
    /// The vector search.
    pub vec: bool,
    /// An entity named in the query, or one relation away from one.
    pub entity: bool,
}

/// One recalled fact.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// The fact.
    pub fact: Fact,
    /// Its fused score; higher is better.
    pub score: f32,
    /// Which legs found it.
    pub via: Via,
    /// Its cosine with the query (vectors are unit length, so the dot product), when the
    /// vector leg found it.
    pub cos: Option<f32>,
}

/// Results per leg.
pub const LEG: usize = 20;

/// The reciprocal-rank-fusion constant.
const RRF_K: f64 = 60.0;

/// Entities the query names that are expanded; the best matches win.
const MAX_ENTITIES: usize = 4;

/// Relations followed per named entity, newest first.
const MAX_EDGES: usize = 20;

/// A named entity's facts form a list ranked newest first, scored like a leg: the r-th gets
/// `1/(60 + r)`, so the newest gets 1/61. Facts one relation away form a second list that
/// starts this many places lower (1/66).
const HOP_OFFSET: f64 = 5.0;

/// The recency boost for a fact that became true just now.
const RECENCY: f64 = 0.003;

/// Taken off a fact that has ended (seen only when the query asks about the past), so a
/// current fact of similar strength ranks first. When the past is asked for only by a
/// [`WEAK_PAST`] word, which is often not about time ("before the trip"), it is the whole
/// recency boost. Otherwise it is small: the whole boost (about ten rank places) hid the
/// ended fact a real past question wants below unrelated keyword hits (Task 5 eval: past
/// 5/6 → 6/6).
const ENDED_PENALTY: f64 = 0.0005;

/// The recency boost halves every this many days.
const HALF_LIFE_DAYS: f64 = 90.0;

/// Query words looked at; the rest are ignored.
const MAX_WORDS: usize = 64;

/// Query bytes embedded.
const MAX_EMBED_BYTES: usize = 2000;

/// Lowest cosine (vectors are unit length, so the dot product) that enters the vector leg.
/// From the Task 5 eval with potion-base-8M: 0.30 recalls 9 of 14 paraphrases (0.35: 5)
/// and the unrelated questions recall the same 4 facts in all; 0.25 recalls 10 but 11.
const VEC_MIN: f32 = 0.30;

/// A fuzzy entity match needs a word of at least this many characters.
const FUZZY_MIN: usize = 5;

/// Words too common to search for.
#[rustfmt::skip]
const STOP: [&str; 82] = [
    "a", "about", "am", "an", "and", "any", "anything", "are", "as", "at", "be", "been", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "him",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "know", "me", "mine", "my", "of",
    "on", "or", "our", "please", "remember", "she", "should", "so", "some", "something", "tell",
    "that", "the", "their", "them", "there", "they", "this", "to", "us", "user", "was", "we",
    "were", "what", "whats", "when", "where", "which", "who", "whom", "whose", "why", "will",
    "with", "would", "you", "your", "yours", "ll", "re", "ve",
];

/// Phrases that ask about the past, as whole words.
const PAST: [&str; 12] = [
    "used to",
    "previously",
    "before",
    "formerly",
    "anymore",
    "no longer",
    "ago",
    "in the past",
    "earlier",
    "did i",
    "was i",
    "old",
];

/// Lowercase alphanumeric runs, at most [`MAX_WORDS`].
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .take(MAX_WORDS)
        .map(str::to_owned)
        .collect()
}

/// `text` as its lowercase alphanumeric runs, every one, each with a space either side, so
/// a name normalized the same way is found as whole words by `contains`.
fn spaced(text: &str) -> String {
    let mut out = String::from(" ");
    for w in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        out.push_str(w);
        out.push(' ');
    }
    out
}

/// Whether `w` is long enough to search for: two characters or more, or one non-ASCII
/// letter (a CJK character is a whole word).
fn long_enough(w: &str) -> bool {
    let mut chars = w.chars();
    match (chars.next(), chars.next()) {
        (Some(_), Some(_)) => true,
        (Some(c), None) => !c.is_ascii() && c.is_alphabetic(),
        _ => false,
    }
}

/// The words worth searching for: [`long_enough`], not in [`STOP`], each once.
fn search_terms(words: &[String]) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    for w in words {
        if long_enough(w) && !STOP.contains(&w.as_str()) && !out.contains(&w.as_str()) {
            out.push(w);
        }
    }
    out
}

/// An FTS5 query that ORs the terms as quoted strings, so no operator, column filter or
/// prefix syntax in the user's words reaches FTS5.
fn fts_query(terms: &[&str]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let quoted: Vec<String> = terms
        .iter()
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect();
    Some(quoted.join(" OR "))
}

/// Words that make a query about the user.
const FIRST_PERSON: [&str; 5] = ["i", "me", "my", "mine", "myself"];

/// [`PAST`] phrases that often aren't about time.
const WEAK_PAST: [&str; 3] = ["before", "earlier", "old"];

/// The [`PAST`] phrases in `query`.
fn past_phrases(query: &str) -> Vec<&'static str> {
    let text = format!(" {} ", words(query).join(" "));
    PAST.iter()
        .filter(|p| text.contains(&format!(" {p} ")))
        .copied()
        .collect()
}

/// Whether `query` asks about how things used to be.
#[must_use]
pub fn asks_past(query: &str) -> bool {
    !past_phrases(query).is_empty()
}

/// Whether `a` and `b` are at most one insertion, deletion or substitution apart.
fn within_one_edit(a: &[char], b: &[char]) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if long.len() - short.len() > 1 {
        return false;
    }
    let Some(i) = short.iter().zip(long).position(|(x, y)| x != y) else {
        return true;
    };
    if short.len() == long.len() {
        short[i + 1..] == long[i + 1..]
    } else {
        short[i..] == long[i + 1..]
    }
}

/// Whether query word `q` names entity word `name`: `Some(true)` exactly, `Some(false)`
/// within one edit when the query word has at least [`FUZZY_MIN`] characters and isn't a
/// stop word.
fn word_matches(q: &str, name: &str) -> Option<bool> {
    if q == name {
        return Some(true);
    }
    if STOP.contains(&q) {
        return None;
    }
    let (q, name): (Vec<char>, Vec<char>) = (q.chars().collect(), name.chars().collect());
    (q.len() >= FUZZY_MIN && within_one_edit(&q, &name)).then_some(false)
}

/// Where a name occurs in the query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NameAt {
    /// First query word.
    start: usize,
    /// Words in the name.
    len: usize,
    /// Every word matched exactly.
    exact: bool,
}

impl NameAt {
    /// Exact beats fuzzy, then longer, then earlier.
    fn better_than(self, other: NameAt) -> bool {
        (self.exact, self.len, std::cmp::Reverse(self.start))
            > (other.exact, other.len, std::cmp::Reverse(other.start))
    }
}

/// The best place where the query words contain `name`'s words in a row. A name made only
/// of stop words never matches.
fn find_name(query: &[String], name: &str) -> Option<NameAt> {
    let parts = words(name);
    if parts.is_empty()
        || parts.len() > query.len()
        || parts.iter().all(|p| STOP.contains(&p.as_str()))
    {
        return None;
    }
    let mut best: Option<NameAt> = None;
    for (start, w) in query.windows(parts.len()).enumerate() {
        let mut exact = true;
        let all = w.iter().zip(&parts).all(|(q, n)| match word_matches(q, n) {
            Some(e) => {
                exact &= e;
                true
            }
            None => false,
        });
        let at = NameAt {
            start,
            len: parts.len(),
            exact,
        };
        if all && best.is_none_or(|b| at.better_than(b)) {
            best = Some(at);
        }
    }
    best
}

#[cfg(test)]
fn names(query: &[String], name: &str) -> bool {
    find_name(query, name).is_some()
}

/// SQL that keeps a fact `f` recallable; `:past` lets ended facts through.
const ELIGIBLE: &str =
    "f.text IS NOT NULL AND f.forgotten IS NULL AND (:past OR f.valid_to IS NULL)";

fn eligible(f: &Fact, past: bool) -> bool {
    !f.text.is_empty() && f.forgotten.is_none() && (past || f.valid_to.is_none())
}

/// The FTS leg: fact ids by BM25, best first. With `mine` (the query is in the first
/// person), a fact that also says "user" ranks higher: facts about the user are stored as
/// "The user …". BM25 weighs the word by its rarity, so the lift fades when most facts are
/// the user's own, and matters when a keyword is shared with many facts about others.
fn fts_leg(store: &Store, terms: &[&str], past: bool, mine: bool) -> Result<Vec<i64>, MemoryError> {
    let Some(mut q) = fts_query(terms) else {
        return Ok(Vec::new());
    };
    if mine {
        q = format!("({q}) OR (({q}) AND \"user\")");
    }
    let mut st = store.db().prepare_cached(&format!(
        "SELECT f.id FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid
         WHERE facts_fts MATCH :q AND {ELIGIBLE}
         ORDER BY bm25(facts_fts), f.id DESC LIMIT {LEG}"
    ))?;
    let rows = st.query_map(rusqlite::named_params! {":q": q, ":past": past}, |r| {
        r.get(0)
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// A vector score with a total order: by score, then the newer (higher) id.
#[derive(PartialEq)]
struct Scored(f32, i64);

impl Eq for Scored {}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

/// The vector leg: fact ids with their dot product with the query, best first. Rows are streamed
/// into a [`LEG`]-entry heap; only vectors from `emb`'s model count, and a non-finite score
/// or one below [`VEC_MIN`] is skipped.
fn vec_leg(
    store: &Store,
    emb: &dyn Embedder,
    query: &str,
    past: bool,
) -> Result<Vec<(i64, f32)>, MemoryError> {
    let mut end = query.len().min(MAX_EMBED_BYTES);
    while !query.is_char_boundary(end) {
        end -= 1;
    }
    let Some(q) = emb.embed(&[&query[..end]]).into_iter().next() else {
        return Ok(Vec::new());
    };
    if !q.iter().all(|x| x.is_finite()) || q.iter().all(|x| *x == 0.0) {
        return Ok(Vec::new());
    }
    let mut st = store.db().prepare_cached(&format!(
        "SELECT f.id, v.vec FROM facts_vec v JOIN facts f ON f.id = v.fact_id
         WHERE v.model = :model AND {ELIGIBLE}"
    ))?;
    let mut rows = st.query(rusqlite::named_params! {":model": emb.name(), ":past": past})?;
    let mut heap = std::collections::BinaryHeap::with_capacity(LEG + 1);
    while let Some(r) = rows.next()? {
        let id: i64 = r.get(0)?;
        let blob = r.get_ref(1)?.as_blob().map_err(rusqlite::Error::from)?;
        if blob.len() != q.len() * 4 {
            continue;
        }
        let dot: f32 = blob
            .chunks_exact(4)
            .zip(&q)
            .map(|(c, y)| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * y)
            .sum();
        if !dot.is_finite() || dot < VEC_MIN {
            continue;
        }
        heap.push(std::cmp::Reverse(Scored(dot, id)));
        if heap.len() > LEG {
            heap.pop();
        }
    }
    let mut best: Vec<Scored> = heap.into_iter().map(|r| r.0).collect();
    best.sort_unstable_by(|a, b| b.cmp(a));
    Ok(best.into_iter().map(|s| (s.1, s.0)).collect())
}

/// Named entities with where each was named, and the user entity's id.
type Named = (Vec<(i64, NameAt)>, Option<i64>);

/// The entities the query names, best match first, at most [`MAX_ENTITIES`], each with where
/// it was named; and the user entity's id. Names and aliases come from one query, with
/// SQLite reading the alias lists. Skipped when every query word is a stop word.
fn named_entities(store: &Store, query: &[String]) -> Result<Named, MemoryError> {
    if query.iter().all(|w| STOP.contains(&w.as_str())) {
        return Ok((Vec::new(), None));
    }
    let db = store.db();
    let mut st = db.prepare_cached(
        "SELECT id, name, lower(name) = 'user' FROM entities
         UNION ALL SELECT e.id, j.value, 0 FROM entities e, json_each(e.aliases) j
             WHERE j.type = 'text'",
    )?;
    let mut rows = st.query([])?;
    let mut user = None;
    let mut best: HashMap<i64, NameAt> = HashMap::new();
    while let Some(r) = rows.next()? {
        let id: i64 = r.get(0)?;
        if r.get::<_, bool>(2)? {
            user = Some(id);
            continue;
        }
        let Some(at) = find_name(
            query,
            r.get_ref(1)?.as_str().map_err(rusqlite::Error::from)?,
        ) else {
            continue;
        };
        let slot = best.entry(id).or_insert(at);
        if at.better_than(*slot) {
            *slot = at;
        }
    }
    let mut named: Vec<(i64, NameAt)> = best
        .into_iter()
        .filter(|(id, _)| Some(*id) != user)
        .collect();
    named.sort_by(|a, b| {
        if a.1.better_than(b.1) {
            std::cmp::Ordering::Less
        } else if b.1.better_than(a.1) {
            std::cmp::Ordering::Greater
        } else {
            a.0.cmp(&b.0)
        }
    });
    named.truncate(MAX_ENTITIES);
    Ok((named, user))
}

/// Entity `e`'s names: an FTS5 query matching any of them as a phrase, and each name
/// [`spaced`]; `None` if no name has a word.
fn names_query(store: &Store, e: i64) -> Result<Option<(String, Vec<String>)>, MemoryError> {
    let mut st = store.db().prepare_cached(
        "SELECT name FROM entities WHERE id = :e
         UNION ALL SELECT j.value FROM entities x, json_each(x.aliases) j
             WHERE x.id = :e AND j.type = 'text'",
    )?;
    let mut phrases = Vec::new();
    for name in st.query_map(rusqlite::named_params! {":e": e}, |r| r.get::<_, String>(0))? {
        let w = words(&name?);
        if !w.is_empty() {
            phrases.push(w.join(" "));
        }
    }
    phrases.sort_unstable();
    phrases.dedup();
    let spaced = phrases.iter().map(|p| format!(" {p} ")).collect();
    let phrases: Vec<&str> = phrases.iter().map(String::as_str).collect();
    Ok(fts_query(&phrases).map(|q| (q, spaced)))
}

/// How many of the newest FTS matches for an entity's names the mention list looks at:
/// enough for [`LEG`] after the name check and the eligibility filter, and a bound when a
/// name is in thousands of facts.
const MENTION_SCAN: usize = 10 * LEG;

/// Entity expansion for one named entity, three lists each scored by rank:
/// - its [`LEG`] newest linked facts;
/// - up to [`LEG`] facts that name it in their text but aren't linked to it (an import or
///   a remember may store a fact without links), newest stored first among the
///   [`MENTION_SCAN`] newest name matches, one tier lower, like a hop: a mention may be
///   incidental;
/// - the [`LEG`] newest facts one relation away (over its [`MAX_EDGES`] newest relations,
///   skipping the user's own facts but keeping the relation's fact).
///
/// A fact counts once: one already in an earlier list is skipped.
fn entity_leg(
    store: &Store,
    entity: i64,
    user: Option<i64>,
    past: bool,
) -> Result<Vec<(i64, f64)>, MemoryError> {
    let db = store.db();
    let mut direct = db.prepare_cached(&format!(
        "SELECT f.id FROM fact_entities fe JOIN facts f ON f.id = fe.fact_id
         WHERE fe.entity_id = :e AND {ELIGIBLE}
         ORDER BY f.valid_from DESC, f.id DESC LIMIT {LEG}"
    ))?;
    let mut edges = db.prepare_cached(&format!(
        "SELECT CASE WHEN subj_id = :e THEN obj_id ELSE subj_id END, fact_id FROM relations
         WHERE (subj_id = :e OR obj_id = :e) AND (:past OR valid_to IS NULL)
         ORDER BY valid_from DESC, id DESC LIMIT {MAX_EDGES}"
    ))?;
    let mut hop = db.prepare_cached(&format!(
        "SELECT f.id FROM facts f
         WHERE (f.id IN (SELECT value FROM json_each(:rel))
                OR f.id IN (SELECT fact_id FROM fact_entities
                            WHERE entity_id IN (SELECT value FROM json_each(:near))))
             AND f.id NOT IN (SELECT fact_id FROM fact_entities WHERE entity_id = :e)
             AND {ELIGIBLE}
         ORDER BY f.valid_from DESC, f.id DESC LIMIT {LEG}"
    ))?;
    let p = rusqlite::named_params! {":e": entity, ":past": past};
    let mut out: Vec<(i64, f64)> = direct
        .query_map(p, |r| r.get::<_, i64>(0))?
        .zip(1u32..)
        .map(|(id, r)| Ok((id?, 1.0 / (RRF_K + f64::from(r)))))
        .collect::<rusqlite::Result<_>>()?;
    if let Some((names, spaced_names)) = names_query(store, entity)? {
        // FTS5 serves rowid order itself, so the scan stops after MENTION_SCAN matches.
        let mut mentions = db.prepare_cached(&format!(
            "SELECT f.id, f.text FROM
                 (SELECT rowid FROM facts_fts WHERE facts_fts MATCH :names
                  ORDER BY rowid DESC LIMIT {MENTION_SCAN}) m
             JOIN facts f ON f.id = m.rowid
             WHERE f.id NOT IN (SELECT fact_id FROM fact_entities WHERE entity_id = :e)
                 AND {ELIGIBLE}"
        ))?;
        let mut rows = mentions
            .query_map(
                rusqlite::named_params! {":e": entity, ":past": past, ":names": names},
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.sort_unstable_by_key(|(id, _)| std::cmp::Reverse(*id));
        // The stemmer can make a name match other words (Inês stems to "in"), so the text
        // must hold one of the names as whole words.
        let named = rows.into_iter().filter(|(_, text)| {
            let text = spaced(text);
            spaced_names.iter().any(|n| text.contains(n.as_str()))
        });
        for ((id, _), r) in named.take(LEG).zip(1u32..) {
            out.push((id, 1.0 / (RRF_K + HOP_OFFSET + f64::from(r))));
        }
    }
    let (mut rel, mut near) = (Vec::new(), Vec::new());
    for row in edges.query_map(p, |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, Option<i64>>(1)?))
    })? {
        let (other, fact) = row?;
        rel.extend(fact);
        if Some(other) != user {
            near.push(other);
        }
    }
    if !rel.is_empty() || !near.is_empty() {
        let json =
            |v: &[i64]| serde_json::to_string(v).map_err(|e| MemoryError::Invalid(e.to_string()));
        let (rel, near) = (json(&rel)?, json(&near)?);
        let rows = hop.query_map(
            rusqlite::named_params! {":e": entity, ":past": past, ":rel": rel, ":near": near},
            |r| r.get::<_, i64>(0),
        )?;
        let own: std::collections::HashSet<i64> = out.iter().map(|(id, _)| *id).collect();
        let mut r = 0u32;
        for id in rows {
            let id = id?;
            if !own.contains(&id) {
                r += 1;
                out.push((id, 1.0 / (RRF_K + HOP_OFFSET + f64::from(r))));
            }
        }
    }
    Ok(out)
}

/// The rendered line for `f`: its local date or date range, then its text.
fn line(f: &Fact, tz: &TimeZone) -> String {
    let date = |t: Timestamp| tz.to_datetime(t).date().to_string();
    match f.valid_to {
        None => format!("{}: {}", date(f.valid_from), f.text),
        Some(to) => format!("{} to {}: {}", date(f.valid_from), date(to), f.text),
    }
}

/// Fact id to fused score, the legs that found it and its cosine when the vector leg did.
type Candidates = HashMap<i64, (f64, Via, Option<f32>)>;

/// Every fact some leg found, with its fused score so far, the legs that found it and its
/// cosine when the vector leg did.
///
/// Entities go first: a query word that names an entity with facts is left to the entity
/// leg and not searched as a keyword too, so a much-mentioned entity can't count twice
/// and crowd out a strong keyword hit.
fn candidates(
    store: &Store,
    emb: Option<&dyn Embedder>,
    query: &str,
    past: bool,
) -> Result<Candidates, MemoryError> {
    let words = words(query);
    let mut cands = Candidates::new();
    let mut consumed = vec![false; words.len()];
    let (named, user) = named_entities(store, &words)?;
    for (e, at) in named {
        let found = entity_leg(store, e, user, past)?;
        if found.is_empty() {
            continue;
        }
        consumed[at.start..at.start + at.len].fill(true);
        for (id, s) in found {
            let c = cands.entry(id).or_default();
            c.0 += s;
            c.1.entity = true;
        }
    }
    let free: Vec<String> = words
        .iter()
        .zip(&consumed)
        .filter(|(_, c)| !**c)
        .map(|(w, _)| w.clone())
        .collect();
    let ranks = |ids: Vec<i64>| {
        ids.into_iter()
            .zip(1u32..)
            .map(|(id, rank)| (id, 1.0 / (RRF_K + f64::from(rank))))
    };
    let mine = words.iter().any(|w| FIRST_PERSON.contains(&w.as_str()));
    for (id, s) in ranks(fts_leg(store, &search_terms(&free), past, mine)?) {
        let c = cands.entry(id).or_default();
        c.0 += s;
        c.1.fts = true;
    }
    if let Some(emb) = emb {
        let leg = vec_leg(store, emb, query, past)?;
        let cos: Vec<f32> = leg.iter().map(|(_, c)| *c).collect();
        for ((id, s), cos) in ranks(leg.into_iter().map(|(id, _)| id).collect()).zip(cos) {
            let c = cands.entry(id).or_default();
            c.0 += s;
            c.1.vec = true;
            c.2 = Some(cos);
        }
    }
    Ok(cands)
}

/// The facts most relevant to `query`, best first: at most `opts.k`, and no more than fit
/// in `opts.token_cap` tokens once rendered.
///
/// # Errors
/// SQLite fails.
pub fn recall(
    store: &Store,
    emb: Option<&dyn Embedder>,
    query: &str,
    opts: &RecallOpts,
) -> Result<Vec<Hit>, MemoryError> {
    let phrases = past_phrases(query);
    let past = !phrases.is_empty();
    let penalty = if phrases.iter().all(|p| WEAK_PAST.contains(p)) {
        RECENCY
    } else {
        ENDED_PENALTY
    };
    let cands = candidates(store, emb, query, past)?;
    let ids: Vec<i64> = cands.keys().copied().collect();
    let mut hits: Vec<(f64, Fact, Via, Option<f32>)> = store
        .facts_in(&ids)?
        .into_iter()
        .filter(|f| eligible(f, past))
        .filter_map(|f| {
            let (fused, via, cos) = cands.get(&f.id).copied()?;
            #[allow(clippy::cast_precision_loss, reason = "days, far below 2^52")]
            let age_days =
                (opts.now.as_second() - f.valid_from.as_second()).max(0) as f64 / 86_400.0;
            let ended = if f.valid_to.is_some() { penalty } else { 0.0 };
            let total = fused + RECENCY * 0.5f64.powf(age_days / HALF_LIFE_DAYS) - ended;
            total.is_finite().then_some((total, f, via, cos))
        })
        .collect();
    hits.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then(b.1.valid_from.cmp(&a.1.valid_from))
            .then(b.1.id.cmp(&a.1.id))
    });
    let mut out = Vec::new();
    let mut joined = String::new();
    for (total, fact, via, cos) in hits.into_iter().take(opts.k) {
        // Dates have the same width in every zone.
        if !push_within(&mut joined, &line(&fact, &TimeZone::UTC), opts.token_cap) {
            break;
        }
        #[allow(clippy::cast_possible_truncation, reason = "scores are below 1")]
        out.push(Hit {
            fact,
            score: total as f32,
            via,
            cos,
        });
    }
    tracing::debug!(hits = out.len(), past, "memory: recall");
    Ok(out)
}

/// Appends `l` to the newline-joined `joined` if the result stays within `cap` tokens.
fn push_within(joined: &mut String, l: &str, cap: usize) -> bool {
    let before = joined.len();
    if before > 0 {
        joined.push('\n');
    }
    joined.push_str(l);
    if count_tokens(joined) > cap {
        joined.truncate(before);
        return false;
    }
    true
}

/// One line per hit, `"2026-03-01: …"` or `"2024-01-05 to 2026-02-01: …"` in `tz`, stopping
/// before the joined lines would pass `token_cap` tokens. Forgotten facts are skipped.
#[must_use]
pub fn render(hits: &[Hit], tz: &TimeZone, token_cap: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut joined = String::new();
    for h in hits {
        if h.fact.text.is_empty() || h.fact.forgotten.is_some() {
            continue;
        }
        let l = line(&h.fact, tz);
        if !push_within(&mut joined, &l, token_cap) {
            break;
        }
        out.push(l);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::memory::embed::{HashEmbedder, Vector, backfill, to_blob};
    use crate::memory::seed::{Seed, load_seed};
    use crate::memory::{FactKind, NewFact};

    const SEED: &str = r#"
[[fact]]
key = "sister"
text = "The user's sister is Mei."
kind = "fact"
created = "2026-03-01"

[[fact]]
key = "mei_job"
text = "Mei works as a nurse at the children's hospital."
kind = "fact"
created = "2026-03-02"

[[fact]]
key = "married"
text = "Mei is married to Tom."
kind = "fact"
created = "2026-04-10"

[[fact]]
key = "tom_job"
text = "Tom repairs boats at the harbour."
kind = "fact"
created = "2026-04-11"

[[fact]]
key = "tom_sailing"
text = "Tom goes sailing on weekends."
kind = "fact"
created = "2026-04-12"

[[fact]]
key = "home"
text = "The user lives in Lisbon."
kind = "fact"
created = "2026-02-01"

[[fact]]
key = "old_home"
text = "The user lived in Porto."
kind = "fact"
created = "2024-01-05"
superseded_by = "home"

[[fact]]
key = "debt"
text = "Sam owes the user fifty euros."
kind = "fact"
created = "2026-01-10"
forgotten = true

[[fact]]
key = "old_debt"
text = "Sam used to owe the user twenty euros."
kind = "fact"
created = "2025-06-01"
valid_to = "2025-12-01"
forgotten = true

[[fact]]
key = "photo"
text = "Mei is a keen photographer."
kind = "fact"
created = "2026-05-01"

[[fact]]
key = "tea"
text = "The user prefers green tea in the morning."
kind = "preference"
created = "2026-05-02"

[[entity]]
name = "Mei"
kind = "person"
aliases = ["Meimei"]
facts = ["sister", "mei_job", "married"]

[[entity]]
name = "Tom"
kind = "person"
facts = ["married", "tom_job", "tom_sailing"]

[[entity]]
name = "Lisbon"
kind = "place"
facts = ["home"]

[[entity]]
name = "Porto"
kind = "place"
facts = ["old_home"]

[[entity]]
name = "Sam"
kind = "person"
facts = ["debt", "old_debt"]

[[entity]]
name = "user"
kind = "person"
facts = ["home", "tea"]

[[relation]]
subj = "Mei"
pred = "married_to"
obj = "Tom"
fact = "married"

[[relation]]
subj = "Mei"
pred = "sister_of"
obj = "user"
fact = "sister"
"#;

    fn now() -> Timestamp {
        "2026-06-01T12:00:00Z".parse().unwrap()
    }

    fn opts() -> RecallOpts {
        RecallOpts::new(now())
    }

    fn seeded() -> (Store, HashMap<String, i64>) {
        let mut s = Store::open_in_memory().unwrap();
        let ids = load_seed(&mut s, &Seed::parse(SEED).unwrap()).unwrap();
        (s, ids)
    }

    fn ids(hits: &[Hit]) -> Vec<i64> {
        hits.iter().map(|h| h.fact.id).collect()
    }

    fn hit(hits: &[Hit], id: i64) -> Option<&Hit> {
        hits.iter().find(|h| h.fact.id == id)
    }

    #[test]
    fn keyword_hit() {
        let (s, k) = seeded();
        let hits = recall(&s, None, "what's my sister's name", &opts()).unwrap();
        assert_eq!(ids(&hits).first(), Some(&k["sister"]), "{hits:#?}");
        assert!(hits[0].via.fts);
    }

    #[test]
    fn entity_alias() {
        let (s, k) = seeded();
        let hits = recall(&s, None, "what does Meimei do", &opts()).unwrap();
        let job = hit(&hits, k["mei_job"]).expect("Mei's job");
        assert!(job.via.entity && !job.via.fts, "{job:?}");
    }

    #[test]
    fn one_hop() {
        let (s, k) = seeded();
        let hits = recall(&s, None, "what's Tom like", &opts()).unwrap();
        for key in ["tom_job", "tom_sailing", "married"] {
            assert!(hit(&hits, k[key]).is_some_and(|h| h.via.entity), "{key}");
        }
        let hits = recall(&s, None, "who is Mei's husband", &opts()).unwrap();
        assert_eq!(ids(&hits).first(), Some(&k["married"]), "{hits:#?}");
        // Tom's facts come in one hop from Mei, below Mei's own.
        let boats = hit(&hits, k["tom_job"]).expect("one hop");
        let nurse = hit(&hits, k["mei_job"]).unwrap();
        assert!(boats.via.entity && boats.score < nurse.score);
    }

    /// A fact that names an entity in its text but was never linked to it (an import, or a
    /// remember without entities) is that entity's fact, counted once.
    #[test]
    fn unlinked_mentions_are_entity_facts() {
        use crate::memory::EntityKind;
        let (mut s, k) = seeded();
        let add = |s: &mut Store, text: &str| {
            s.insert_fact(
                &NewFact {
                    text: text.into(),
                    kind: FactKind::Fact,
                    valid_from: Some(now()),
                    source_conv: None,
                },
                now(),
            )
            .unwrap()
        };
        let gift = add(&mut s, "Mei gave the user a cast-iron teapot.");
        let hits = recall(&s, None, "what did Mei give me", &opts()).unwrap();
        let h = hit(&hits, gift).expect("unlinked mention");
        assert!(h.via.entity && !h.via.fts, "{h:?}");
        // By an alias too: Meimei names Mei, whose name the fact uses.
        let hits = recall(&s, None, "what did Meimei give me", &opts()).unwrap();
        assert!(hit(&hits, gift).is_some(), "{hits:#?}");
        // The stemmer turns "Inês" into "in"; facts that merely say "in" don't name her.
        let teacher = s.upsert_entity("Inês", EntityKind::Person, &[]).unwrap();
        let lesson = add(&mut s, "Inês teaches the user guitar in Lisbon.");
        s.link(lesson, teacher).unwrap();
        let swim = add(&mut s, "The user swims in the sea.");
        let cands = candidates(&s, None, "who is Inês", false).unwrap();
        assert!(
            cands.contains_key(&lesson) && !cands.contains_key(&swim),
            "{cands:?}"
        );
        // Each fact is scored once. Mei's newest linked fact (the marriage, which also names
        // her) gets the first rank's 1/61; the facts that only name her form a list one tier
        // lower, newest first: the gift 1/66, the photo fact 1/67.
        let cands = candidates(&s, None, "Mei", false).unwrap();
        for (id, rank) in [(k["married"], 61.0), (gift, 66.0), (k["photo"], 67.0)] {
            assert!(
                (cands[&id].0 - 1.0 / rank).abs() < 1e-12,
                "{:?}",
                cands[&id]
            );
        }
    }

    fn fact(s: &mut Store, text: &str) -> i64 {
        s.insert_fact(
            &NewFact {
                text: text.into(),
                kind: FactKind::Fact,
                valid_from: Some(now()),
                source_conv: None,
            },
            now(),
        )
        .unwrap()
    }

    /// The ids `entity_leg` found for `e` that aren't linked to it, in order.
    fn mentioned(s: &Store, e: i64, past: bool) -> Vec<i64> {
        let linked: Vec<i64> = s
            .db()
            .prepare("SELECT fact_id FROM fact_entities WHERE entity_id = ?1")
            .unwrap()
            .query_map([e], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        entity_leg(s, e, None, past)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .filter(|id| !linked.contains(id))
            .collect()
    }

    /// The name guard folds case beyond ASCII, reads names word by word whatever the
    /// punctuation, and wants whole words.
    #[test]
    fn mentions_match_whole_names_in_any_case() {
        use crate::memory::EntityKind;
        let mut s = Store::open_in_memory().unwrap();
        let entity = |s: &mut Store, name: &str| {
            let e = s.upsert_entity(name, EntityKind::Person, &[]).unwrap();
            let own = fact(s, &format!("The user met {name} in Lisbon."));
            s.link(own, e).unwrap();
            e
        };
        let etienne = entity(&mut s, "Étienne");
        let chess = fact(&mut s, "Étienne teaches the user chess.");
        let shout = fact(&mut s, "ÉTIENNE shouted at the user.");
        assert_eq!(mentioned(&s, etienne, false), [shout, chess]);
        let mary = entity(&mut s, "Mary-Jane");
        let ladder = fact(&mut s, "Mary Jane lent the user a ladder.");
        assert_eq!(mentioned(&s, mary, false), [ladder]);
        let brien = entity(&mut s, "O'Brien");
        let boiler = fact(&mut s, "O\u{2019}Brien fixed the user's boiler.");
        assert_eq!(mentioned(&s, brien, false), [boiler]);
        let mei = entity(&mut s, "Mei");
        let tea = fact(&mut s, "Mei and the user drink tea.");
        fact(&mut s, "The user visited the Meis gallery.");
        fact(&mut s, "The user collects Meissen porcelain.");
        assert_eq!(mentioned(&s, mei, false), [tea]);
    }

    /// Forgotten facts never come through a mention; ended ones only when asked about the
    /// past.
    #[test]
    fn mentions_skip_forgotten_and_ended_facts() {
        let seed = Seed::parse(
            r#"
[[fact]]
key = "own"
text = "Joon is the user's friend."
kind = "fact"
created = "2025-01-01"

[[fact]]
key = "tent"
text = "Joon lent the user a tent."
kind = "fact"
created = "2025-02-01"

[[fact]]
key = "owed"
text = "Joon owed the user ten euros."
kind = "fact"
created = "2025-03-01"
forgotten = true

[[fact]]
key = "door"
text = "Joon lived next door to the user."
kind = "fact"
created = "2025-04-01"
valid_to = "2025-06-01"

[[entity]]
name = "Joon"
kind = "person"
facts = ["own"]
"#,
        )
        .unwrap();
        let mut s = Store::open_in_memory().unwrap();
        let k = load_seed(&mut s, &seed).unwrap();
        let joon: i64 = s
            .db()
            .query_row("SELECT id FROM entities WHERE name = 'Joon'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(mentioned(&s, joon, false), [k["tent"]]);
        assert_eq!(mentioned(&s, joon, true), [k["door"], k["tent"]]);
    }

    /// A name in thousands of facts: the mention list stays at [`LEG`] and its cost doesn't
    /// grow with them.
    #[test]
    fn mentions_are_capped_and_cost_flat() {
        use crate::memory::EntityKind;
        let time = |n: usize| {
            let mut s = Store::open_in_memory().unwrap();
            let sam = s
                .upsert_entity("Sam", EntityKind::Person, &["Sammy".into()])
                .unwrap();
            let own = fact(&mut s, "Sam is the user's cousin.");
            s.link(own, sam).unwrap();
            for i in 0..n {
                fact(
                    &mut s,
                    &format!("Sammy washed car number {i} for the user."),
                );
            }
            assert_eq!(mentioned(&s, sam, false).len(), LEG);
            let mut t: Vec<_> = (0..7)
                .map(|_| {
                    let start = Instant::now();
                    entity_leg(&s, sam, None, false).unwrap();
                    start.elapsed()
                })
                .collect();
            t.sort();
            t[3]
        };
        let (small, big) = (time(300), time(3000));
        assert!(
            big < small * 3 + std::time::Duration::from_millis(2),
            "{small:?} for 300, {big:?} for 3000"
        );
    }

    /// Facts are stored as "The user …". Asked in the first person, a keyword shared with
    /// many facts about other people ranks the user's own fact first; asked about someone
    /// else, it doesn't.
    #[test]
    fn first_person_prefers_the_users_facts() {
        let mut s = Store::open_in_memory().unwrap();
        let add = |s: &mut Store, text: String| {
            s.insert_fact(
                &NewFact {
                    text,
                    kind: FactKind::Fact,
                    valid_from: Some(now()),
                    source_conv: None,
                },
                now(),
            )
            .unwrap()
        };
        let mine = add(
            &mut s,
            "The user works as a backend developer at Lumen Labs.".into(),
        );
        for i in 0..40 {
            add(
                &mut s,
                format!("Person{i:02} works as a welder in Talcross."),
            );
        }
        let hits = recall(&s, None, "where do I work", &opts()).unwrap();
        assert_eq!(ids(&hits).first(), Some(&mine), "{hits:#?}");
        let hits = recall(&s, None, "where does Person07 work", &opts()).unwrap();
        assert_ne!(ids(&hits).first(), Some(&mine), "{hits:#?}");
        // First person with no other term searches nothing.
        assert!(
            recall(&s, None, "what about me", &opts())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn hop_skips_the_user() {
        let (s, k) = seeded();
        // Mei relates to the user; the user's own facts must not ride along.
        let hits = recall(&s, None, "tell me about Mei", &opts()).unwrap();
        assert!(hit(&hits, k["sister"]).is_some());
        for key in ["home", "tea"] {
            assert!(hit(&hits, k[key]).is_none(), "{key}");
        }
    }

    #[test]
    fn multi_word_names_match_as_phrases() {
        let q = words("did you hear from The Hague office or new  york?");
        assert!(names(&q, "The Hague"));
        assert!(names(&q, "New York"));
        assert!(!names(&q, "York New"));
        assert!(!names(&q, "The"), "a stop word alone");
        assert!(
            names(&words("the hagye office"), "The Hague"),
            "one edit per word"
        );
        assert!(!names(&words("there"), "Thera"), "no fuzzy stop words");
        assert!(names(&words("Mei's"), "Mei"));
        assert!(!names(&words("Mai"), "Mei"));
    }

    /// A hub: Lisbon with 60 residents, each with one more fact, plus a strong keyword fact
    /// about no entity. Returns the store, the keyword fact and each resident's chess fact.
    fn hub() -> (Store, i64, Vec<i64>) {
        use crate::memory::EntityKind;
        let mut s = Store::open_in_memory().unwrap();
        let base: Timestamp = "2026-05-01T00:00:00Z".parse().unwrap();
        let at = |h: i64| base + jiff::SignedDuration::from_hours(h);
        let fact = |text: String, from: Timestamp| NewFact {
            text,
            kind: FactKind::Fact,
            valid_from: Some(from),
            source_conv: None,
        };
        let cello = s
            .insert_fact(
                &fact("Sam plays the cello every Sunday.".into(), at(0)),
                at(0),
            )
            .unwrap();
        let lisbon = s.upsert_entity("Lisbon", EntityKind::Place, &[]).unwrap();
        let mut chess = Vec::new();
        for i in 0..60 {
            let p = s
                .upsert_entity(&format!("Resident{i:02}"), EntityKind::Person, &[])
                .unwrap();
            let lives = s
                .insert_fact(
                    &fact(format!("Resident{i:02} lives in Lisbon."), at(i)),
                    at(i),
                )
                .unwrap();
            s.link(lives, p).unwrap();
            s.link(lives, lisbon).unwrap();
            s.relate(p, "lives_in", lisbon, lives, at(i)).unwrap();
            let c = s
                .insert_fact(&fact(format!("Resident{i:02} likes chess."), at(-i)), at(i))
                .unwrap();
            s.link(c, p).unwrap();
            chess.push(c);
        }
        (s, cello, chess)
    }

    #[test]
    fn hub_entity_expansion_is_bounded() {
        let (s, cello, chess) = hub();
        let q = "who in Lisbon plays the cello";
        let cands = candidates(&s, None, q, false).unwrap();
        let from_entities = cands.values().filter(|c| c.1.entity).count();
        assert!(from_entities <= 2 * LEG, "{from_entities}");
        // Hop facts come from the 20 newest edges only, though older residents have the
        // newer chess facts.
        let hopped: Vec<usize> = chess
            .iter()
            .enumerate()
            .filter(|(_, id)| cands.get(id).is_some_and(|c| c.1.entity))
            .map(|(i, _)| i)
            .collect();
        assert!(
            !hopped.is_empty() && hopped.iter().all(|&i| i >= 40),
            "{hopped:?}"
        );
        let hits = recall(&s, None, q, &opts()).unwrap();
        assert!(ids(&hits).contains(&cello), "{hits:#?}");
    }

    #[test]
    fn at_most_four_entities_expand() {
        use crate::memory::EntityKind;
        let mut s = Store::open_in_memory().unwrap();
        let names = ["Arvel", "Brisa", "Codrin", "Dalvi", "Esmon", "Fenna"];
        for n in names {
            let id = s
                .insert_fact(
                    &NewFact {
                        text: format!("{n} keeps bees."),
                        kind: FactKind::Fact,
                        valid_from: None,
                        source_conv: None,
                    },
                    now(),
                )
                .unwrap();
            let e = s.upsert_entity(n, EntityKind::Person, &[]).unwrap();
            s.link(id, e).unwrap();
        }
        let cands = candidates(&s, None, &names.join(" "), false).unwrap();
        assert_eq!(cands.values().filter(|c| c.1.entity).count(), 4);
    }

    #[test]
    fn entity_leg_skipped_without_candidate_words() {
        let (mut s, _) = seeded();
        s.conn()
            .execute_batch("DROP TABLE relations; DROP TABLE fact_entities; DROP TABLE entities;")
            .unwrap();
        recall(&s, None, "what is it about?", &opts()).unwrap();
        assert!(
            recall(&s, None, "Mei", &opts()).is_err(),
            "sanity: the leg needs the table"
        );
    }

    #[test]
    fn fuzzy_name() {
        let (s, k) = seeded();
        let hits = recall(&s, None, "where is Mai", &opts()).unwrap();
        assert!(hits.iter().all(|h| !h.via.entity), "{hits:#?}");
        let hits = recall(&s, None, "is Lisbonn nice", &opts()).unwrap();
        let h = hit(&hits, k["home"]).expect("fuzzy Lisbon");
        assert!(h.via.entity && !h.via.fts);
        // Two edits is too many.
        let hits = recall(&s, None, "is Lisbonnn nice", &opts()).unwrap();
        assert!(hit(&hits, k["home"]).is_none());
    }

    #[test]
    fn superseded_hidden_unless_past() {
        let (s, k) = seeded();
        let hits = recall(&s, None, "where do I live", &opts()).unwrap();
        assert_eq!(ids(&hits).first(), Some(&k["home"]));
        assert!(hit(&hits, k["old_home"]).is_none());
        let hits = recall(&s, None, "where did I used to live", &opts()).unwrap();
        assert!(hit(&hits, k["old_home"]).is_some(), "{hits:#?}");
        let lines = render(&hits, &TimeZone::UTC, TOKEN_CAP);
        assert!(
            lines.contains(&"2024-01-05 to 2026-02-01: The user lived in Porto.".to_owned()),
            "{lines:#?}"
        );
        assert!(lines.contains(&"2026-02-01: The user lives in Lisbon.".to_owned()));
        // Past entity matches too: Porto's fact only through the past.
        assert!(hit(&recall(&s, None, "Porto", &opts()).unwrap(), k["old_home"]).is_none());
        let hits = recall(&s, None, "Porto previously", &opts()).unwrap();
        assert!(hit(&hits, k["old_home"]).is_some_and(|h| h.via.entity));
    }

    #[test]
    fn past_queries_rank_ended_facts_below_current_ones() {
        let seed = Seed::parse(
            r#"
[[fact]]
key = "now"
text = "Before the trip, the user must renew the passport at the Lisbon office."
kind = "instruction"
created = "2026-01-01"

[[fact]]
key = "ended"
text = "Pack light before the trip."
kind = "instruction"
created = "2026-04-01"
valid_to = "2026-05-01"
"#,
        )
        .unwrap();
        let mut s = Store::open_in_memory().unwrap();
        let k = load_seed(&mut s, &seed).unwrap();
        let q = "what should I do before the trip";
        assert!(asks_past(q));
        let hits = recall(&s, None, q, &opts()).unwrap();
        assert_eq!(ids(&hits), [k["now"], k["ended"]], "{hits:#?}");
        // "Before" alone is often a preposition; "used to" really asks about the past, so the
        // ended fact keeps its stronger keyword match.
        let hits = recall(&s, None, "what did I use to do before the trip", &opts()).unwrap();
        assert_eq!(ids(&hits), [k["ended"], k["now"]], "{hits:#?}");
    }

    #[test]
    fn forgotten_never() {
        let (mut s, k) = seeded();
        backfill(&mut s, &HashEmbedder).unwrap();
        for q in [
            "how much does Sam owe me",
            "what did Sam owe me before",
            "Sam used to owe euros",
            "fifty euros",
        ] {
            let hits = recall(&s, Some(&HashEmbedder), q, &opts()).unwrap();
            for key in ["debt", "old_debt"] {
                assert!(hit(&hits, k[key]).is_none(), "{q}: {key}");
            }
            assert!(hits.iter().all(|h| !h.fact.text.is_empty()), "{q}");
            let lines = render(&hits, &TimeZone::UTC, TOKEN_CAP);
            assert!(lines.iter().all(|l| !l.ends_with(": ")), "{lines:?}");
        }
    }

    #[test]
    fn vector_leg_with_hash_embedder() {
        let (mut s, k) = seeded();
        backfill(&mut s, &HashEmbedder).unwrap();
        let q = "photography";
        assert!(
            hit(&recall(&s, None, q, &opts()).unwrap(), k["photo"]).is_none(),
            "no keyword or entity in common"
        );
        let hits = recall(&s, Some(&HashEmbedder), q, &opts()).unwrap();
        assert_eq!(ids(&hits).first(), Some(&k["photo"]), "{hits:#?}");
        assert_eq!(
            hits[0].via,
            Via {
                fts: false,
                vec: true,
                entity: false
            }
        );
        // The cosine is reported for vector hits, and only for them.
        let photo = hash_dot(q, &hits[0].fact.text);
        assert!(
            hits[0].cos.is_some_and(|c| (c - photo).abs() < 1e-5),
            "{:?} vs {photo}",
            hits[0].cos
        );
        for emb in [Some(&HashEmbedder as &dyn Embedder), None] {
            let hits = recall(&s, emb, "nurse at the hospital", &opts()).unwrap();
            assert!(!hits.is_empty());
            assert!(
                hits.iter().all(|h| h.via.vec == h.cos.is_some()),
                "{hits:#?}"
            );
        }
    }

    /// The hash embedder's cosine of `a` and `b`.
    fn hash_dot(a: &str, b: &str) -> f32 {
        let v = HashEmbedder.embed(&[a, b]);
        v[0].iter().zip(&v[1]).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn unrelated_query_gets_no_vector_only_facts() {
        let (mut s, k) = seeded();
        backfill(&mut s, &HashEmbedder).unwrap();
        for q in [
            "quantum chromodynamics lecture",
            "zzz qqq xxx",
            "photography",
        ] {
            let hits = recall(&s, Some(&HashEmbedder), q, &opts()).unwrap();
            let vec_only: Vec<&Hit> = hits
                .iter()
                .filter(|h| h.via.vec && !h.via.fts && !h.via.entity)
                .collect();
            let want: Vec<i64> = if q.starts_with("photo") {
                vec![k["photo"]]
            } else {
                vec![]
            };
            assert_eq!(
                vec_only.iter().map(|h| h.fact.id).collect::<Vec<_>>(),
                want,
                "{q}"
            );
        }
        // The floor is a cosine.
        let v = |t: &str| HashEmbedder.embed(&[t])[0];
        let dot = |a: &Vector, b: &Vector| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let photo = dot(&v("photography"), &v("Mei is a keen photographer."));
        assert!(photo >= VEC_MIN, "{photo}");
    }

    #[test]
    fn vector_leg_uses_only_this_model_and_finite_scores() {
        let (mut s, k) = seeded();
        let v = HashEmbedder.embed(&["Mei is a keen photographer."])[0];
        s.put_vec(k["photo"], "other-model", &v).unwrap();
        let q = "photography";
        assert!(
            hit(
                &recall(&s, Some(&HashEmbedder), q, &opts()).unwrap(),
                k["photo"]
            )
            .is_none()
        );
        // A corrupt NaN vector under the right model is skipped, not ranked.
        let mut bad = v;
        bad[0] = f32::NAN;
        s.conn()
            .execute(
                "UPDATE facts_vec SET model = 'hash-test', vec = ?2 WHERE fact_id = ?1",
                rusqlite::params![k["photo"], to_blob(&bad)],
            )
            .unwrap();
        let hits = recall(&s, Some(&HashEmbedder), q, &opts()).unwrap();
        assert!(hit(&hits, k["photo"]).is_none());
        assert!(hits.iter().all(|h| h.score.is_finite()));
    }

    #[test]
    fn both_legs_fuse() {
        let (mut s, k) = seeded();
        backfill(&mut s, &HashEmbedder).unwrap();
        let hits = recall(&s, Some(&HashEmbedder), "green tea", &opts()).unwrap();
        let tea = &hits[0];
        assert_eq!(tea.fact.id, k["tea"]);
        assert!(tea.via.fts && tea.via.vec);
        // Two first places plus the recency boost.
        assert!(tea.score > 2.0 / 61.0, "{}", tea.score);
        assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
    }

    #[test]
    fn newer_wins_a_tie() {
        let mut s = Store::open_in_memory().unwrap();
        let fact = |text: &str, from: &str| NewFact {
            text: text.into(),
            kind: FactKind::Fact,
            valid_from: Some(from.parse().unwrap()),
            source_conv: None,
        };
        let old = s
            .insert_fact(&fact("Sam plays chess", "2025-01-01T00:00:00Z"), now())
            .unwrap();
        let new = s
            .insert_fact(&fact("Sam plays chess well", "2026-05-01T00:00:00Z"), now())
            .unwrap();
        let sam = s
            .upsert_entity("Sam", crate::memory::store::EntityKind::Person, &[])
            .unwrap();
        s.link(old, sam).unwrap();
        s.link(new, sam).unwrap();
        let hits = recall(&s, None, "Sam", &opts()).unwrap();
        assert_eq!(ids(&hits), [new, old]);
        let age_boost = hits[0].score - hits[1].score;
        assert!(age_boost > 0.0 && age_boost < 0.003, "{age_boost}");
    }

    #[test]
    fn k_and_token_cap() {
        let (s, _) = seeded();
        let q = "Mei Tom Lisbon user tea keen";
        let hits = recall(&s, None, q, &opts()).unwrap();
        assert_eq!(hits.len(), K);
        let few = recall(&s, None, q, &RecallOpts { k: 3, ..opts() }).unwrap();
        assert_eq!(few, hits[..3]);
        let tight = recall(
            &s,
            None,
            q,
            &RecallOpts {
                token_cap: 20,
                ..opts()
            },
        )
        .unwrap();
        assert!(!tight.is_empty() && tight.len() < 3, "{}", tight.len());
        let lines = render(&tight, &TimeZone::UTC, 20);
        assert!(count_tokens(&lines.join("\n")) <= 20);
        assert_eq!(lines.len(), tight.len());
    }

    #[test]
    fn render_caps_tokens_and_dates() {
        let from: Timestamp = "2026-03-01T23:30:00Z".parse().unwrap();
        let hits: Vec<Hit> = (0..30)
            .map(|i| Hit {
                fact: Fact {
                    id: i,
                    text: format!("Fact {i}: {}", "Mei likes long walks in Lisbon. ".repeat(5))
                        .trim()
                        .to_owned(),
                    kind: FactKind::Fact,
                    created: from,
                    valid_from: from,
                    valid_to: (i % 2 == 1).then(|| "2026-04-01T00:00:00Z".parse().unwrap()),
                    superseded_by: None,
                    forgotten: None,
                    source_conv: None,
                },
                score: 1.0,
                via: Via::default(),
                cos: None,
            })
            .collect();
        let lines = render(&hits, &TimeZone::UTC, TOKEN_CAP);
        assert!(!lines.is_empty() && lines.len() < 30, "{}", lines.len());
        assert!(count_tokens(&lines.join("\n")) <= TOKEN_CAP);
        let date =
            regex_lite::Regex::new(r"^\d{4}-\d{2}-\d{2}(: | to \d{4}-\d{2}-\d{2}: )Fact ").unwrap();
        for l in &lines {
            assert!(date.is_match(l), "{l}");
        }
        assert!(lines[0].starts_with("2026-03-01: Fact 0:"));
        assert!(lines[1].starts_with("2026-03-01 to 2026-04-01: Fact 1:"));
        // The local date, not UTC.
        let tokyo = TimeZone::fixed(jiff::tz::offset(9));
        assert!(render(&hits[..1], &tokyo, TOKEN_CAP)[0].starts_with("2026-03-02: "));
        // A tombstone never renders.
        let mut tomb = hits[0].clone();
        tomb.fact.text = String::new();
        tomb.fact.forgotten = Some(from);
        assert!(render(&[tomb], &TimeZone::UTC, TOKEN_CAP).is_empty());
    }

    #[test]
    fn fts_query_safe() {
        let (mut s, k) = seeded();
        backfill(&mut s, &HashEmbedder).unwrap();
        let long = "Mei ".repeat(5000);
        for q in [
            "\"",
            "\"\"\"",
            "Mei\" OR \"Tom",
            "*",
            "Mei*",
            "NEAR(Mei Tom)",
            "NEAR(Mei Tom, 2)",
            "Mei NOT Tom",
            "AND OR NOT",
            "-Mei",
            "Mei - Tom",
            "text:Mei",
            "{text}: Mei",
            "text : \"Mei\"",
            "^Mei",
            "Mei + Tom",
            "(Mei",
            "Mei)",
            "東京に住んでいる妹",
            "Ἀθῆναι Ελλάδα",
            "Москва",
            "²³ ½",
            "👩‍👧 🎉",
            "e\u{301}",
            "",
            "   ",
            long.as_str(),
        ] {
            for emb in [None, Some(&HashEmbedder as &dyn Embedder)] {
                let r = recall(&s, emb, q, &opts());
                assert!(r.is_ok(), "{q:?}: {r:?}");
            }
        }
        // Operators are plain words: the quote and the column filter still find Mei.
        for q in ["text:Mei", "\"Mei", "NEAR(Mei"] {
            let hits = recall(&s, None, q, &opts()).unwrap();
            assert!(hit(&hits, k["sister"]).is_some(), "{q}");
        }
    }

    #[test]
    fn fts_query_quotes_every_term() {
        assert_eq!(fts_query(&[]), None);
        assert_eq!(
            fts_query(&["mei", "near", "x\"y"]).as_deref(),
            Some(r#""mei" OR "near" OR "x""y""#)
        );
        // Even terms the tokenizer never makes stay plain strings inside MATCH.
        let (s, k) = seeded();
        let hostile = [
            "text:mei",
            "NEAR(mei",
            "mei*",
            "\"",
            "-mei",
            "^mei",
            "AND",
            "OR",
            "NOT",
            "{text}",
            ")",
            "mei\" OR \"tom",
        ];
        for t in hostile {
            let r = fts_leg(&s, &[t], false, true);
            assert!(r.is_ok(), "{t:?}: {r:?}");
        }
        assert!(
            fts_leg(&s, &["text:mei"], false, true).unwrap().is_empty(),
            "a phrase, not a filter"
        );
        assert!(
            fts_leg(&s, &["mei"], false, false)
                .unwrap()
                .contains(&k["sister"])
        );
    }

    #[test]
    fn single_cjk_characters_are_terms() {
        let mut s = Store::open_in_memory().unwrap();
        let fact = NewFact {
            text: "Mei's name is written 美 in Chinese.".into(),
            kind: FactKind::Fact,
            valid_from: None,
            source_conv: None,
        };
        let id = s.insert_fact(&fact, now()).unwrap();
        let hits = recall(&s, None, "美?", &opts()).unwrap();
        assert_eq!(ids(&hits), [id]);
        assert_eq!(search_terms(&words("美 a b x 1 é ß")), ["美", "é", "ß"]);
    }

    #[test]
    fn asks_past_markers() {
        for q in [
            "where did I used to live",
            "what was my previous job, previously",
            "where did I live before",
            "who did I date formerly",
            "do I still like tea anymore",
            "I no longer work there",
            "two years ago",
            "in the past",
            "earlier this year",
            "did I tell you",
            "was I in Porto",
            "my old flat",
            "WAS I THERE",
        ] {
            assert!(asks_past(q), "{q}");
        }
        for q in [
            "where do I live",
            "what's my sister's name",
            "Chicago weather",
            "golden retriever",
            "beforehand",
            "how is Mei",
        ] {
            assert!(!asks_past(q), "{q}");
        }
    }

    #[test]
    fn about_1k_facts_is_fast() {
        let mut s = Store::open_in_memory().unwrap();
        let mut seed = Seed::parse(SEED).unwrap();
        seed.filler = 1000;
        let k = load_seed(&mut s, &seed).unwrap();
        backfill(&mut s, &HashEmbedder).unwrap();
        let queries = [
            "what's my sister's name",
            "who is Mei's husband",
            "photography",
        ];
        let t0 = Instant::now();
        let mut n = 0;
        for _ in 0..10 {
            for q in queries {
                n += recall(&s, Some(&HashEmbedder), q, &opts()).unwrap().len();
            }
        }
        let each = t0.elapsed() / 30;
        eprintln!(
            "recall over {} facts: {each:?} per query",
            s.count_valid().unwrap()
        );
        assert!(n > 0);
        let hits = recall(&s, Some(&HashEmbedder), queries[0], &opts()).unwrap();
        assert_eq!(hits[0].fact.id, k["sister"]);
        assert!(each.as_millis() < 250, "{each:?}");
    }
}
