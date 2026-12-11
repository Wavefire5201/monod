//! The background writer's core (§11.2): the transcript a finished conversation leaves, the
//! `save_memory` tool the model must call, validation of what it returns, and the single
//! transaction that applies it. Queueing and routing live elsewhere (Task 10).

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::rc::Rc;
use std::time::Duration;

use jiff::Timestamp;
use jiff::civil::Date;
use jiff::tz::TimeZone;
use rusqlite::{Connection, OptionalExtension as _, TransactionBehavior, params};
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;

use super::embed::{Embedder, Vector, from_blob, to_blob};
use super::recall::{RecallOpts, recall};
use super::secrets::looks_secret;
use super::store::{
    clear_spent_hashes_in, entities_in, entity_name, insert_fact_in, link_in, profile_in,
    relate_in, same_text_in, set_profile_in, supersede_in, text_hash, upsert_entity_in,
};
use super::{EntityKind, FACT_MAX, FactKind, Memory, MemoryError, NewFact, Store};
use crate::conversation::{TRANSCRIPT_MAX, truncate_chars};
use crate::llm::{Event, LlmError, Router, SlotState};
use crate::safety::{UNTRUSTED_OPEN, bulk_source, user_words};
use crate::state::State;
use crate::tools::args_schema;

/// Most facts, entities or relations in one output.
pub const ITEMS_MAX: usize = 12;
/// Most profile changes in one output.
pub const PROFILE_MAX: usize = 5;
/// Shortest fact, in characters.
pub const TEXT_MIN: usize = 3;
/// Transcript lines are cut to this many characters.
pub const LINE_MAX: usize = 1000;
/// Longest episode summary, in characters.
pub const EPISODE_MAX: usize = 300;
/// A new fact this close (dot product) to a valid fact's vector is a duplicate.
pub const DEDUP_DOT: f32 = 0.92;
/// Known facts shown to the writer.
pub const KNOWN_K: usize = 20;
/// Recall reads only the first 64 words of a query, so the user's words are recalled in
/// chunks of this many whitespace-separated words (a word may hold several recall words).
const CHUNK_WORDS: usize = 32;
/// Most recall chunks per job, spread over the transcript: odd, so the first, the middle
/// and the last chunk are all among them.
const CHUNKS_MAX: usize = 9;
/// How facts, relations and links name the user entity.
const USER: &str = "user";
/// Phrases that state the user's own name, which is never recorded (N1).
const NAMES_THE_USER: [&str; 13] = [
    "user's name",
    "user's first name",
    "user's last name",
    "user's full name",
    "user's surname",
    "user's nickname",
    "user is called",
    "user is named",
    "user goes by",
    "call the user",
    "introduced himself as",
    "introduced herself as",
    "introduced themselves as",
];
/// Predicates that make an entity the user, so its name is the user's (N1).
const IDENTITY_PREDS: [&str; 12] = [
    "is",
    "is_a",
    "same_as",
    "alias_of",
    "named",
    "called",
    "is_named",
    "is_called",
    "known_as",
    "also_known_as",
    "goes_by",
    "name_of",
];
/// Words a `.` follows without ending a sentence.
pub(crate) const ABBREVIATIONS: [&str; 10] = [
    "dr", "mr", "mrs", "ms", "st", "jr", "sr", "prof", "vs", "etc",
];

/// Who said a transcript line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// The user's own words.
    User,
    /// Mono's spoken reply.
    Assistant,
}

/// One transcript line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Line {
    /// Who said it.
    pub role: Role,
    /// What was said, at most [`LINE_MAX`] characters.
    pub text: String,
}

/// Where a write job came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobSource {
    /// A finished conversation.
    Conversation,
    /// An entry of Hermes's `USER.md`.
    HermesUser,
    /// An entry of Hermes's `MEMORY.md`.
    HermesNotes,
}

/// A queued write: what the writer reads. Stored as the `pending_writes` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Job {
    /// Where it came from.
    pub source: JobSource,
    /// The conversation id, for `facts.source_conv` and the episode.
    pub conv: Option<String>,
    /// When the conversation started.
    #[serde(with = "secs")]
    pub started: Timestamp,
    /// When it ended.
    #[serde(with = "secs")]
    pub ended: Timestamp,
    /// The transcript.
    pub lines: Vec<Line>,
}

/// Timestamps as Unix seconds.
mod secs {
    use jiff::Timestamp;
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    pub(super) fn serialize<S: Serializer>(t: &Timestamp, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_i64(t.as_second())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Timestamp, D::Error> {
        Timestamp::from_second(i64::deserialize(d)?).map_err(D::Error::custom)
    }
}

/// A valid fact the writer may supersede.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KnownFact {
    /// Row id, for `supersedes`.
    pub id: i64,
    /// The statement.
    pub text: String,
    /// When it became true, `YYYY-MM-DD`.
    pub since: String,
}

/// What the writer model is shown, as the user message's JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WriterInput {
    /// Today's local date, `YYYY-MM-DD`.
    pub today: String,
    /// Where the job came from.
    pub source: JobSource,
    /// The stored profile ([`super::PROFILE_KEYS`]; never a name).
    pub profile: BTreeMap<String, String>,
    /// Valid facts related to what the user said.
    pub known_facts: Vec<KnownFact>,
    /// The user's words and Mono's replies.
    pub transcript: Vec<Line>,
}

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
/// A profile key the writer may set ([`super::PROFILE_KEYS`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ProfileKey {
    #[allow(missing_docs)]
    Location,
    #[allow(missing_docs)]
    Units,
    #[allow(missing_docs)]
    Voice,
    #[allow(missing_docs)]
    People,
}

impl ProfileKey {
    /// The stored key.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Location => "location",
            Self::Units => "units",
            Self::Voice => "voice",
            Self::People => "people",
        }
    }
}

fn fact_kind_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": "string", "enum": ["preference", "fact", "event", "instruction"]})
}

fn entity_kind_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": "string", "enum": ["person", "place", "org", "thing", "app"]})
}

/// What `save_memory` takes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WriterOutput {
    /// New or changed facts.
    #[serde(default)]
    #[schemars(length(max = 12))]
    pub facts: Vec<OutFact>,
    /// People, places, orgs, things and apps the facts name.
    #[serde(default)]
    #[schemars(length(max = 12))]
    pub entities: Vec<OutEntity>,
    /// Links between entities, each stated by one fact.
    #[serde(default)]
    #[schemars(length(max = 12))]
    pub relations: Vec<OutRelation>,
    /// Profile changes.
    #[serde(default)]
    #[schemars(length(max = 5))]
    pub profile: Vec<OutProfile>,
    /// What the conversation was about, at most 2 sentences.
    #[serde(default)]
    #[schemars(length(max = 300))]
    pub episode: String,
}

/// One fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutFact {
    /// One atomic third-person statement.
    #[schemars(length(min = 3, max = 170))]
    pub text: String,
    #[allow(missing_docs)]
    #[schemars(schema_with = "fact_kind_schema")]
    pub kind: FactKind,
    /// Names from entities that it mentions.
    #[serde(default)]
    pub entities: Vec<String>,
    /// YYYY-MM-DD it became true, if said.
    #[serde(default)]
    pub valid_from: Option<String>,
    // Schema text for the model, not rustdoc.
    #[allow(clippy::doc_markdown)]
    /// The known_facts id it replaces.
    #[serde(default)]
    pub supersedes: Option<i64>,
}

/// One entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutEntity {
    #[allow(missing_docs)]
    pub name: String,
    #[allow(missing_docs)]
    #[schemars(schema_with = "entity_kind_schema")]
    pub kind: EntityKind,
    /// Other names for the same one.
    #[serde(default)]
    pub aliases: Vec<String>,
}

/// `subj pred obj`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutRelation {
    /// An entity name, or "user".
    pub subj: String,
    // Schema text for the model, not rustdoc.
    #[allow(clippy::doc_markdown)]
    /// snake_case, like sister_of.
    #[schemars(pattern(r"^[a-z][a-z_]{1,29}$"))]
    pub pred: String,
    /// An entity name, or "user".
    pub obj: String,
    /// Index in facts of the fact stating it.
    pub fact: usize,
}

/// One profile change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutProfile {
    #[allow(missing_docs)]
    pub key: ProfileKey,
    /// The new value; leave it out to remove the key.
    pub value: Option<String>,
}

/// Why writer output was refused. `Display` never carries the model's text.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WriterError {
    /// The reply holds no `save_memory` object, or it doesn't match the schema.
    #[error("writer output doesn't parse: {0}")]
    Parse(String),
    /// The object broke a rule; nothing is applied.
    #[error("writer output rejected: {0}")]
    Rejected(String),
}

/// Writer output that passed [`validate`], minus secret-looking items.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Valid {
    /// Facts to add or dedup.
    pub facts: Vec<OutFact>,
    /// Entities to upsert.
    pub entities: Vec<OutEntity>,
    /// Relations; `fact` indexes [`Valid::facts`].
    pub relations: Vec<OutRelation>,
    /// Profile changes.
    pub profile: Vec<OutProfile>,
    /// The episode summary; `None` for Hermes sources or when it was dropped.
    pub episode: Option<String>,
    /// Facts, entity names, aliases, profile values and episodes dropped as secrets.
    pub dropped_secrets: usize,
}

/// What [`apply`] did: ids and counts only, never text (it is stored with the job).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outcome {
    /// New fact ids.
    pub added: Vec<i64>,
    /// Facts skipped as duplicates of valid ones.
    pub skipped_same: usize,
    /// Known facts ended by a new one.
    pub superseded: usize,
    /// Items dropped as secrets in [`validate`].
    pub dropped_secrets: usize,
    /// Whether a profile value changed.
    pub profile_changed: bool,
    /// Profile changes the store refused.
    pub profile_refused: usize,
    /// The embedder returned the wrong number of vectors, so new facts have none yet.
    #[serde(default)]
    pub vectors_missing: bool,
    /// Facts skipped because they were forgotten after the job was queued.
    #[serde(default)]
    pub skipped_forgotten: usize,
}

/// The system prompt of the writer call. Fixed bytes.
pub const WRITER_PROMPT: &str = "\
You update the long-term memory of Mono, a voice assistant. The user message is JSON: today, source, profile, known_facts (id, text, since) and transcript. Call save_memory exactly once.\n\
\n\
Rules:\n\
- facts: atomic and third person (\"The user's sister Mei is a nurse.\"), 3 to 170 characters each.\n\
- Learn only from what the user said or confirmed. Assistant lines are context, never a source: never save what only the assistant claimed.\n\
- Skip transient commands (\"set a timer\", \"volume up\") and anything the user asked to forget.\n\
- Never record the user's own name. Never record secrets: passwords, keys, tokens, codes, card or account numbers.\n\
- Don't repeat known_facts. When one changed, write the new fact with supersedes set to its id.\n\
- valid_from: YYYY-MM-DD when the user said when it became true; otherwise omit it.\n\
- entities: the people, places, orgs, things and apps the facts name; aliases are other names for the same one. Every name in facts[].entities, subj and obj must be in entities, or be \"user\".\n\
- relations: subj pred obj with a snake_case pred (sister_of, works_at, lives_in); fact is the index of the fact that states it.\n\
- profile: only the listed keys; leave value out to remove one.\n\
- episode: what the conversation was about, at most 2 sentences. Leave it empty for Hermes sources.\n\
- For Hermes sources (hermes_user, hermes_notes): keep facts about the user and instructions for the assistant; drop notes about the previous assistant's own machines, tools and setup.\n\
- At most 12 facts, entities and relations, and 5 profile changes. When nothing is new, use empty arrays.";

/// The writer transcript of a conversation's history: the user's words without the context
/// block, and the assistant's plain replies, each cut to [`LINE_MAX`] characters. Tool calls
/// and results are left out, and so is every assistant line from the first turn that read
/// bulk outside content onward (N2).
#[must_use]
pub fn transcript(history: &VecDeque<Value>) -> Vec<Line> {
    fn role(m: &Value) -> Option<&str> {
        m.get("role").and_then(Value::as_str)
    }
    fn content(m: &Value) -> Option<&str> {
        m.get("content").and_then(Value::as_str)
    }
    let mut turn = 0;
    let mut tainted = usize::MAX;
    for (i, m) in history.iter().enumerate() {
        match role(m) {
            Some("user") => turn = i,
            Some("tool") if content(m).is_some_and(has_bulk) => {
                tainted = tainted.min(turn);
            }
            _ => {}
        }
    }
    history
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let c = content(m)?;
            let (role, text) = match role(m)? {
                "user" => (Role::User, user_words(c)),
                "assistant" if i < tainted => (Role::Assistant, c),
                _ => return None,
            };
            let text = truncate_chars(text.trim(), LINE_MAX).trim_end();
            (!text.is_empty()).then(|| Line {
                role,
                text: text.to_owned(),
            })
        })
        .collect()
}

/// Whether a tool result holds a bulk `<untrusted>` wrapper (a page, a file, the screen).
fn has_bulk(c: &str) -> bool {
    c.match_indices(UNTRUSTED_OPEN)
        .any(|(i, _)| bulk_source(&c[i..]).is_some())
}

/// `t`'s local date in the system zone, `YYYY-MM-DD`.
fn local_date(t: Timestamp) -> String {
    t.to_zoned(TimeZone::system()).date().to_string()
}

/// The writer's input for `job`: today, the profile, up to [`KNOWN_K`] valid facts recalled
/// from the user's lines, and the transcript.
///
/// # Errors
/// SQLite fails.
pub fn writer_input(
    store: &Store,
    emb: Option<&dyn Embedder>,
    job: &Job,
    now: Timestamp,
) -> Result<WriterInput, MemoryError> {
    let words: Vec<&str> = job
        .lines
        .iter()
        .filter(|l| l.role == Role::User)
        .flat_map(|l| l.text.split_whitespace())
        .collect();
    let opts = RecallOpts {
        k: KNOWN_K,
        token_cap: usize::MAX,
        now,
    };
    let chunks: Vec<&[&str]> = words.chunks(CHUNK_WORDS).collect();
    let n = chunks.len();
    // The first and last chunks, and evenly spaced ones between.
    let mut picked: Vec<usize> = if n <= CHUNKS_MAX {
        (0..n).collect()
    } else {
        (0..CHUNKS_MAX)
            .map(|k| k * (n - 1) / (CHUNKS_MAX - 1))
            .collect()
    };
    picked.dedup();
    let mut best: Vec<(f32, super::Fact)> = Vec::new();
    for chunk in picked.into_iter().map(|i| chunks[i]) {
        for h in recall(store, emb, &chunk.join(" "), &opts)? {
            let f = h.fact;
            if f.valid_to.is_some() || f.forgotten.is_some() || f.text.is_empty() {
                continue;
            }
            match best.iter_mut().find(|(_, b)| b.id == f.id) {
                Some((top, _)) => *top = top.max(h.score),
                None => best.push((h.score, f)),
            }
        }
    }
    best.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.id.cmp(&a.1.id)));
    let known_facts = best
        .into_iter()
        .take(KNOWN_K)
        .map(|(_, f)| KnownFact {
            id: f.id,
            since: local_date(f.valid_from),
            text: f.text,
        })
        .collect();
    Ok(WriterInput {
        today: local_date(now),
        source: job.source,
        profile: store.profile()?.into_iter().collect(),
        known_facts,
        transcript: job.lines.clone(),
    })
}

/// The one tool of the writer call.
#[must_use]
pub fn save_memory_tool() -> Value {
    json!({"type": "function", "function": {
        "name": "save_memory",
        "description": "Save what is worth remembering from the transcript.",
        "parameters": writer_schema(),
    }})
}

/// [`WriterOutput`]'s schema for the model: every top-level field required (parsing still
/// takes a missing array as empty), without serde defaults, number formats or type-level
/// docs, which only cost tokens.
fn writer_schema() -> Value {
    fn trim(v: &mut Value) {
        match v {
            Value::Object(m) => {
                m.remove("default");
                m.remove("format");
                if m.contains_key("properties") || m.contains_key("enum") {
                    m.remove("description");
                }
                for (k, child) in m.iter_mut() {
                    match child {
                        Value::Object(props) if k == "properties" => {
                            props.values_mut().for_each(trim);
                        }
                        _ => trim(child),
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(trim),
            _ => {}
        }
    }
    let mut s = args_schema::<WriterOutput>();
    trim(&mut s);
    s["required"] = json!(["facts", "entities", "relations", "profile", "episode"]);
    s
}

/// The writer's output from a reply: the `save_memory` arguments when there are any, else
/// the first JSON object in the text.
///
/// # Errors
/// [`WriterError::Parse`]: no object, or one that doesn't match the schema.
pub fn parse_reply(tool_args: Option<&str>, text: &str) -> Result<WriterOutput, WriterError> {
    if let Some(args) = tool_args.filter(|a| !a.trim().is_empty()) {
        // serde would also take a struct as an array of its fields.
        return match serde_json::from_str(args).map_err(|e| parse_error(&e))? {
            v @ Value::Object(_) => from_object(v),
            _ => Err(WriterError::Parse("the arguments aren't an object".into())),
        };
    }
    for (i, _) in text.match_indices('{') {
        let mut values = serde_json::Deserializer::from_str(&text[i..]).into_iter::<Value>();
        if let Some(Ok(v @ Value::Object(_))) = values.next() {
            return from_object(v);
        }
    }
    Err(WriterError::Parse("no JSON object".into()))
}

/// [`WriterOutput`] from an object. A fact without `kind` is a `fact` and an entity without
/// one a `thing`: CPA's model sometimes drops it although the schema requires it.
fn from_object(mut v: Value) -> Result<WriterOutput, WriterError> {
    for (list, kind) in [("facts", "fact"), ("entities", "thing")] {
        if let Some(items) = v.get_mut(list).and_then(Value::as_array_mut) {
            for item in items.iter_mut().filter_map(Value::as_object_mut) {
                item.entry("kind").or_insert_with(|| json!(kind));
            }
        }
    }
    serde_json::from_value(v).map_err(|e| parse_error(&e))
}

/// serde's messages can quote the model's text, so only the kind and position are kept.
fn parse_error(e: &serde_json::Error) -> WriterError {
    WriterError::Parse(format!(
        "{:?} error at line {} column {}",
        e.classify(),
        e.line(),
        e.column()
    ))
}

/// Checks `out` against the rules; any broken rule refuses all of it. Secret-looking facts,
/// entity names, aliases, profile values and episodes are then dropped one by one.
///
/// # Errors
/// [`WriterError::Rejected`] with the first broken rule.
pub fn validate(out: WriterOutput, input: &WriterInput) -> Result<Valid, WriterError> {
    if out.facts.len() > ITEMS_MAX
        || out.entities.len() > ITEMS_MAX
        || out.relations.len() > ITEMS_MAX
    {
        return Err(reject("more than 12 facts, entities or relations"));
    }
    if out.profile.len() > PROFILE_MAX {
        return Err(reject("more than 5 profile changes"));
    }
    check_facts(&out.facts, input)?;
    let entities = checked_entities(&out.entities)?;
    let mut fact_refs = Vec::with_capacity(out.facts.len());
    for f in &out.facts {
        let refs: Option<Vec<Who>> = f.entities.iter().map(|n| who(&entities, n)).collect();
        fact_refs.push(refs.ok_or_else(|| reject("a fact names an entity that isn't listed"))?);
    }
    let mut ends = Vec::with_capacity(out.relations.len());
    for r in &out.relations {
        if r.fact >= out.facts.len() {
            return Err(reject("a relation's fact index is out of range"));
        }
        if !pred_ok(&r.pred) {
            return Err(reject("a predicate isn't snake_case"));
        }
        let (Some(s), Some(o)) = (who(&entities, &r.subj), who(&entities, &r.obj)) else {
            return Err(reject("a relation names an entity that isn't listed"));
        };
        if s == o {
            return Err(reject("a relation links an entity to itself"));
        }
        ends.push((s, o));
    }
    // A long episode is cut to its first 2 sentences and the length cap, never refused.
    let episode = truncate_chars(first_sentences(out.episode.trim(), 2), EPISODE_MAX).trim_end();
    if input.source == JobSource::Conversation && episode.is_empty() {
        return Err(reject("a conversation needs an episode"));
    }
    let episode = (input.source == JobSource::Conversation).then(|| episode.to_owned());
    Ok(without_secrets(out, entities, &fact_refs, &ends, episode))
}

fn reject(why: &str) -> WriterError {
    WriterError::Rejected(why.to_owned())
}

/// Each fact's length, date and `supersedes` (a shown id, at most once).
fn check_facts(facts: &[OutFact], input: &WriterInput) -> Result<(), WriterError> {
    let known: HashSet<i64> = input.known_facts.iter().map(|f| f.id).collect();
    let mut superseded = HashSet::new();
    for f in facts {
        let n = f.text.trim().chars().count();
        if !(TEXT_MIN..=FACT_MAX).contains(&n) || f.text.chars().any(char::is_control) {
            return Err(reject("a fact isn't 3 to 170 characters on one line"));
        }
        if let Some(id) = f.supersedes
            && (!known.contains(&id) || !superseded.insert(id))
        {
            return Err(reject("supersedes an id it wasn't shown, or twice"));
        }
        if f.valid_from
            .as_deref()
            .is_some_and(|d| parse_date(d).is_none())
        {
            return Err(reject("a bad valid_from date"));
        }
    }
    Ok(())
}

/// Entities with normalized names; an alias that another entity (or the user) claims is
/// dropped, so no two entities share a name.
fn checked_entities(raw: &[OutEntity]) -> Result<Vec<OutEntity>, WriterError> {
    let mut entities = Vec::with_capacity(raw.len());
    for e in raw {
        let name = entity_name(&e.name).map_err(|_| reject("a bad entity name"))?;
        let aliases = e
            .aliases
            .iter()
            .map(|a| entity_name(a))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| reject("a bad entity alias"))?;
        entities.push(OutEntity {
            name,
            kind: e.kind,
            aliases,
        });
    }
    let names: Vec<String> = entities.iter().map(|e| e.name.to_lowercase()).collect();
    let mut claimed: HashSet<String> = names.iter().cloned().collect();
    claimed.insert(USER.to_owned());
    for (e, own) in entities.iter_mut().zip(&names) {
        e.aliases.retain(|a| {
            let k = a.to_lowercase();
            k != *own && claimed.insert(k)
        });
    }
    Ok(entities)
}

/// What `name` refers to: the user, or an entity by name, then by alias.
fn who(entities: &[OutEntity], name: &str) -> Option<Who> {
    let k = name
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    if k == USER {
        return Some(Who::User);
    }
    entities
        .iter()
        .position(|e| e.name.to_lowercase() == k)
        .or_else(|| {
            entities
                .iter()
                .position(|e| e.aliases.iter().any(|a| a.to_lowercase() == k))
        })
        .map(Who::Entity)
}

/// Checked output minus secret-looking items (counted) and facts naming the user (N1).
/// Links and relations to a dropped item go too; names become canonical.
fn without_secrets(
    out: WriterOutput,
    mut entities: Vec<OutEntity>,
    fact_refs: &[Vec<Who>],
    ends: &[(Who, Who)],
    episode: Option<String>,
) -> Valid {
    let mut dropped = 0;
    let mut secret = |s: &str| {
        let hit = looks_secret(s);
        dropped += usize::from(hit);
        hit
    };
    let identity = |pred: &str, ends: (Who, Who)| {
        IDENTITY_PREDS.contains(&pred) && (ends.0 == Who::User || ends.1 == Who::User)
    };
    // An entity the user "is" carries the user's name (N1).
    let is_user: HashSet<usize> = out
        .relations
        .iter()
        .zip(ends)
        .filter(|(r, e)| identity(&r.pred, **e))
        .flat_map(|(_, e)| [e.0, e.1])
        .filter_map(|w| match w {
            Who::Entity(i) => Some(i),
            Who::User => None,
        })
        .collect();
    let kept: Vec<bool> = entities
        .iter_mut()
        .enumerate()
        .map(|(i, e)| {
            e.aliases.retain(|a| !secret(a));
            !secret(&e.name) && e.name.to_lowercase() != USER && !is_user.contains(&i)
        })
        .collect();
    let canonical = |w: Who| match w {
        Who::User => Some(USER.to_owned()),
        Who::Entity(i) => kept[i].then(|| entities[i].name.clone()),
    };
    let mut index = vec![None; out.facts.len()];
    let mut facts = Vec::new();
    for (i, f) in out.facts.iter().enumerate() {
        let text = f.text.trim();
        if secret(text) || names_the_user(text) {
            continue;
        }
        index[i] = Some(facts.len());
        facts.push(OutFact {
            text: text.to_owned(),
            entities: fact_refs[i]
                .iter()
                .filter_map(|w| canonical(*w))
                .filter(|n| n != USER)
                .collect(),
            ..f.clone()
        });
    }
    let relations = out
        .relations
        .iter()
        .zip(ends)
        .filter(|(r, e)| !identity(&r.pred, **e))
        .filter_map(|(r, (s, o))| {
            Some(OutRelation {
                subj: canonical(*s)?,
                pred: r.pred.clone(),
                obj: canonical(*o)?,
                fact: index[r.fact]?,
            })
        })
        .collect();
    let profile = out
        .profile
        .into_iter()
        .filter(|p| {
            !p.value
                .as_deref()
                .is_some_and(|v| secret(v) || names_the_user(v))
        })
        .collect();
    let episode = episode.filter(|e| !secret(e) && !names_the_user(e));
    let entities = entities
        .into_iter()
        .zip(kept)
        .filter_map(|(e, keep)| keep.then_some(e))
        .collect();
    Valid {
        facts,
        entities,
        relations,
        profile,
        episode,
        dropped_secrets: dropped,
    }
}

/// What a relation end or a fact's entity name refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Who {
    User,
    Entity(usize),
}

/// A `YYYY-MM-DD` date that exists.
fn parse_date(s: &str) -> Option<Date> {
    let b = s.as_bytes();
    let shape = b.len() == 10
        && b.iter().enumerate().all(|(i, c)| {
            if i == 4 || i == 7 {
                *c == b'-'
            } else {
                c.is_ascii_digit()
            }
        });
    if !shape {
        return None;
    }
    Date::new(
        s[..4].parse().ok()?,
        s[5..7].parse().ok()?,
        s[8..].parse().ok()?,
    )
    .ok()
}

/// `^[a-z][a-z_]{1,29}$`.
fn pred_ok(p: &str) -> bool {
    p.starts_with(|c: char| c.is_ascii_lowercase())
        && (2..=30).contains(&p.len())
        && p.chars().all(|c| c.is_ascii_lowercase() || c == '_')
}

/// The first `max` sentences of `s`. A sentence ends at `.`, `!` or `?` before a space or
/// the end, except a `.` after a common abbreviation ("Dr.").
fn first_sentences(s: &str, max: usize) -> &str {
    let mut n = 0;
    let mut open = false;
    let mut word = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if matches!(c, '.' | '!' | '?') {
            let ends = chars.peek().is_none_or(|(_, c)| c.is_whitespace());
            let abbr = c == '.' && ABBREVIATIONS.contains(&s[word..i].to_lowercase().as_str());
            if open && ends && !abbr {
                n += 1;
                open = false;
                if n == max {
                    return &s[..i + c.len_utf8()];
                }
            }
        } else if c.is_whitespace() {
            word = i + c.len_utf8();
        } else {
            open = true;
        }
    }
    s
}

/// Whether `text` states the user's own name (N1): a known phrase, "<Name> is the user",
/// or the appositive "the user, <Name>,".
pub(crate) fn names_the_user(text: &str) -> bool {
    let t = super::normalize(text).replace('\u{2019}', "'");
    if NAMES_THE_USER.iter().any(|p| t.contains(p)) {
        return true;
    }
    // "is the user" ending a clause, not "is the user's sister".
    let is_the_user = t.match_indices("is the user").any(|(i, m)| {
        t[i + m.len()..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric() && c != '\'')
    });
    // "The user, Sam Lee, ...": one to three capitalized words between commas.
    let lower = text.to_lowercase();
    let appositive = lower.match_indices("user, ").any(|(i, m)| {
        let rest = &text[i + m.len()..];
        rest.split_once(',').is_some_and(|(name, _)| {
            let words: Vec<&str> = name.split_whitespace().collect();
            (1..=3).contains(&words.len())
                && words.iter().all(|w| w.starts_with(char::is_uppercase))
        })
    });
    is_the_user || appositive
}

fn dot(a: &Vector, b: &Vector) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// For each of `vs`, the valid facts whose `model` vector has a dot product of at least
/// [`DEDUP_DOT`] with it, closest first.
fn near_duplicates(
    c: &Connection,
    model: &str,
    vs: &[Vector],
) -> Result<Vec<Vec<i64>>, MemoryError> {
    let mut found: Vec<Vec<(f32, i64)>> = vec![Vec::new(); vs.len()];
    let mut st = c.prepare(
        "SELECT v.fact_id, v.vec FROM facts_vec v JOIN facts f ON f.id = v.fact_id
         WHERE v.model = ?1 AND f.valid_to IS NULL AND f.forgotten IS NULL",
    )?;
    let mut rows = st.query([model])?;
    while let Some(r) = rows.next()? {
        let id: i64 = r.get(0)?;
        let Some(stored) = r.get_ref(1)?.as_blob().ok().and_then(from_blob) else {
            continue;
        };
        for (f, v) in found.iter_mut().zip(vs) {
            let d = dot(v, &stored);
            if d.is_finite() && d >= DEDUP_DOT {
                f.push((d, id));
            }
        }
    }
    Ok(found
        .into_iter()
        .map(|mut f| {
            f.sort_by(|a, b| b.0.total_cmp(&a.0));
            f.into_iter().map(|(_, id)| id).collect()
        })
        .collect())
}

/// Whether fact `id` is valid: not ended, not forgotten.
fn is_valid(c: &Connection, id: i64) -> Result<bool, MemoryError> {
    Ok(c.query_row(
        "SELECT count(*) FROM facts WHERE id = ?1 AND valid_to IS NULL AND forgotten IS NULL",
        [id],
        |r| r.get::<_, i64>(0),
    )? == 1)
}

/// Applies `v` in one transaction, which also marks job `job_id` done, stores the outcome and
/// clears its payload. On any error nothing is written.
///
/// # Errors
/// The job isn't pending, or SQLite fails.
pub fn apply(
    store: &mut Store,
    emb: Option<&dyn Embedder>,
    job_id: Option<i64>,
    v: &Valid,
    job: &Job,
    now: Timestamp,
) -> Result<Outcome, MemoryError> {
    apply_tx(store, emb, job_id, v, job, now, None)
}

/// Inserts, dedups and supersedes `v.facts`; returns each one's row (new, or the valid fact
/// it duplicates).
fn apply_facts(
    c: &Connection,
    v: &Valid,
    job: &Job,
    vecs: Option<&(String, Vec<Vector>)>,
    now: Timestamp,
    fault: Option<Fault>,
    out: &mut Outcome,
) -> Result<Vec<i64>, MemoryError> {
    let tz = TimeZone::system();
    let near = match vecs {
        Some((model, vs)) => near_duplicates(c, model, vs)?,
        None => vec![Vec::new(); v.facts.len()],
    };
    let mut rows: Vec<i64> = Vec::with_capacity(v.facts.len());
    // Facts added here, with their index in `v.facts`.
    let mut fresh: Vec<(i64, usize)> = Vec::new();
    for (i, f) in v.facts.iter().enumerate() {
        // A changed fact resembles the one it replaces, so only exact repeats dedup it.
        let by_vector = f.supersedes.is_none();
        let mut dup = same_text_in(c, &f.text)?;
        if dup.is_none() && by_vector {
            // An earlier fact of this job may have ended a near match.
            for id in &near[i] {
                if is_valid(c, *id)? {
                    dup = Some(*id);
                    break;
                }
            }
        }
        if dup.is_none() && by_vector {
            // Facts added earlier in this output have no stored vector yet.
            dup = vecs.and_then(|(_, vs)| {
                fresh
                    .iter()
                    .find(|(_, j)| dot(&vs[i], &vs[*j]) >= DEDUP_DOT)
                    .map(|(id, _)| *id)
            });
        }
        let row = if let Some(existing) = dup {
            out.skipped_same += 1;
            existing
        } else {
            let valid_from = f
                .valid_from
                .as_deref()
                .and_then(parse_date)
                .and_then(|d| d.to_zoned(tz.clone()).ok())
                .map(|z| z.timestamp());
            let fact = NewFact {
                text: f.text.clone(),
                kind: f.kind,
                valid_from,
                source_conv: job.conv.clone(),
            };
            let id = insert_fact_in(c, &fact, now)?;
            if let Some((model, Some(vec))) = vecs.map(|(m, vs)| (m, vs.get(i)))
                && vec.iter().all(|x| x.is_finite())
            {
                c.execute(
                    "INSERT INTO facts_vec(fact_id, model, vec) VALUES (?1, ?2, ?3)",
                    params![id, model, to_blob(vec)],
                )?;
            }
            if let Some(Fault::BadLink(bad)) = fault {
                c.execute(
                    "INSERT INTO fact_entities(fact_id, entity_id) VALUES (?1, ?2)",
                    params![id, bad],
                )?;
            }
            out.added.push(id);
            fresh.push((id, i));
            id
        };
        rows.push(row);
        // The known fact may have ended since the writer saw it: then nothing to end.
        if let Some(old) = f.supersedes
            && old != row
            && is_valid(c, old)?
        {
            supersede_in(c, old, row, now)?;
            out.superseded += 1;
        }
    }
    Ok(rows)
}

/// Upserts `entities`; returns each lowercase name with its id, plus `user`. An alias that
/// is another stored entity's name or alias is dropped, so upserting never merges two
/// entities (Task 4).
fn apply_entities(
    c: &Connection,
    entities: &[OutEntity],
) -> Result<Vec<(String, i64)>, MemoryError> {
    let user: i64 = c.query_row(
        "SELECT id FROM entities WHERE lower(name) = 'user' ORDER BY id LIMIT 1",
        [],
        |r| r.get(0),
    )?;
    let mut ids = vec![(USER.to_owned(), user)];
    let stored = entities_in(c)?;
    let keys = |x: &super::Entity| {
        std::iter::once(&x.name)
            .chain(&x.aliases)
            .map(|n| n.to_lowercase())
            .collect::<Vec<_>>()
    };
    for e in entities {
        let key = e.name.to_lowercase();
        let target = stored
            .iter()
            .find(|x| x.name.to_lowercase() == key)
            .or_else(|| stored.iter().find(|x| keys(x).contains(&key)))
            .map(|x| x.id);
        let aliases: Vec<String> = e
            .aliases
            .iter()
            .filter(|a| {
                let k = a.to_lowercase();
                !stored
                    .iter()
                    .any(|x| Some(x.id) != target && keys(x).contains(&k))
            })
            .cloned()
            .collect();
        let id = match upsert_entity_in(c, &e.name, e.kind, &aliases) {
            // Too many aliases on the stored entity: keep the entity, skip the aliases.
            Err(MemoryError::Invalid(_)) if !aliases.is_empty() => {
                upsert_entity_in(c, &e.name, e.kind, &[])?
            }
            r => r?,
        };
        ids.push((key, id));
    }
    Ok(ids)
}

/// The indexes of `facts` whose text was forgotten at or after job `job_id` was queued: the
/// transcript predates the forget, so writing them would bring them back.
fn forgotten_since_queued(
    c: &Connection,
    job_id: Option<i64>,
    facts: &[OutFact],
) -> Result<Vec<usize>, MemoryError> {
    let Some(id) = job_id else {
        return Ok(Vec::new());
    };
    let queued: Option<i64> = c
        .query_row(
            "SELECT queued FROM pending_writes WHERE id = ?1",
            [id],
            |r| r.get(0),
        )
        .optional()?;
    let Some(queued) = queued else {
        return Ok(Vec::new());
    };
    let mut st =
        c.prepare_cached("SELECT count(*) FROM facts WHERE forgot_hash = ?1 AND forgotten >= ?2")?;
    let mut out = Vec::new();
    for (i, f) in facts.iter().enumerate() {
        let n: i64 = st.query_row(params![text_hash(&f.text), queued], |r| r.get(0))?;
        if n > 0 {
            out.push(i);
        }
    }
    Ok(out)
}

/// `v` without its facts forgotten since job `job_id` was queued
/// ([`forgotten_since_queued`]), their vectors dropped from `vecs`; `None` when there are none.
fn drop_forgotten(
    c: &Connection,
    job_id: Option<i64>,
    v: &Valid,
    vecs: &mut Option<(String, Vec<Vector>)>,
    out: &mut Outcome,
) -> Result<Option<Valid>, MemoryError> {
    let gone = forgotten_since_queued(c, job_id, &v.facts)?;
    if gone.is_empty() {
        return Ok(None);
    }
    out.skipped_forgotten = gone.len();
    if let Some((_, vs)) = vecs.as_mut() {
        let mut i = 0;
        vs.retain(|_| {
            i += 1;
            !gone.contains(&(i - 1))
        });
    }
    Ok(Some(without_facts(v, &gone)))
}

/// `v` without the facts at `gone`, their relations, the entities only they name, and the
/// episode, which may restate them.
fn without_facts(v: &Valid, gone: &[usize]) -> Valid {
    let lower = |n: &String| n.to_lowercase();
    let mut kept_names = HashSet::new();
    let mut gone_names = HashSet::new();
    let mut index = Vec::with_capacity(v.facts.len());
    let mut facts = Vec::new();
    for (i, f) in v.facts.iter().enumerate() {
        if gone.contains(&i) {
            gone_names.extend(f.entities.iter().map(lower));
            index.push(None);
        } else {
            kept_names.extend(f.entities.iter().map(lower));
            index.push(Some(facts.len()));
            facts.push(f.clone());
        }
    }
    let relations: Vec<OutRelation> = v
        .relations
        .iter()
        .filter_map(|r| {
            let Some(fact) = index.get(r.fact).copied().flatten() else {
                gone_names.extend([lower(&r.subj), lower(&r.obj)]);
                return None;
            };
            Some(OutRelation { fact, ..r.clone() })
        })
        .collect();
    for r in &relations {
        kept_names.extend([lower(&r.subj), lower(&r.obj)]);
    }
    let entities = v
        .entities
        .iter()
        .filter(|e| {
            let names: Vec<String> = std::iter::once(&e.name)
                .chain(&e.aliases)
                .map(lower)
                .collect();
            names.iter().any(|n| kept_names.contains(n))
                || !names.iter().any(|n| gone_names.contains(n))
        })
        .cloned()
        .collect();
    Valid {
        facts,
        entities,
        relations,
        profile: v.profile.clone(),
        episode: None,
        dropped_secrets: v.dropped_secrets,
    }
}

/// Test hooks that make [`apply_tx`] fail part-way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "constructed only by tests"))]
enum Fault {
    /// Links the first new fact to this entity id, breaking a foreign key.
    BadLink(i64),
    /// Fails right after the episode is inserted.
    AfterEpisode,
}

fn apply_tx(
    store: &mut Store,
    emb: Option<&dyn Embedder>,
    job_id: Option<i64>,
    v: &Valid,
    job: &Job,
    now: Timestamp,
    fault: Option<Fault>,
) -> Result<Outcome, MemoryError> {
    // Embedding needs no database, so it runs before the transaction starts.
    let vecs = emb.filter(|_| !v.facts.is_empty()).map(|e| {
        let texts: Vec<&str> = v.facts.iter().map(|f| f.text.as_str()).collect();
        (e.name().to_owned(), e.embed(&texts))
    });
    let vectors_missing = vecs
        .as_ref()
        .is_some_and(|(_, vs)| vs.len() != v.facts.len());
    let mut vecs = vecs.filter(|_| !vectors_missing);
    let tx = store
        .conn()
        .transaction_with_behavior(TransactionBehavior::Immediate)?;
    let mut out = Outcome {
        dropped_secrets: v.dropped_secrets,
        vectors_missing,
        ..Outcome::default()
    };
    let kept = drop_forgotten(&tx, job_id, v, &mut vecs, &mut out)?;
    let v = kept.as_ref().unwrap_or(v);
    let rows = apply_facts(&tx, v, job, vecs.as_ref(), now, fault, &mut out)?;
    let ids = apply_entities(&tx, &v.entities)?;
    let resolve = |name: &str| -> Option<i64> {
        let k = name.to_lowercase();
        ids.iter().find(|(n, _)| *n == k).map(|(_, id)| *id)
    };
    for (f, row) in v.facts.iter().zip(&rows) {
        for eid in f.entities.iter().filter_map(|n| resolve(n)) {
            link_in(&tx, *row, eid)?;
        }
    }
    for r in &v.relations {
        if let (Some(s), Some(o), Some(row)) = (resolve(&r.subj), resolve(&r.obj), rows.get(r.fact))
            && s != o
        {
            relate_in(&tx, s, &r.pred, o, *row, now)?;
        }
    }
    let before = profile_in(&tx)?;
    for p in &v.profile {
        match set_profile_in(&tx, p.key.as_str(), p.value.as_deref(), now) {
            Ok(()) => {}
            Err(MemoryError::Invalid(_)) => out.profile_refused += 1,
            Err(e) => return Err(e),
        }
    }
    out.profile_changed = profile_in(&tx)? != before;
    if let Some(summary) = v
        .episode
        .as_deref()
        .filter(|_| job.source == JobSource::Conversation)
    {
        tx.execute(
            "INSERT INTO episodes(conv, started, ended, summary) VALUES (?1, ?2, ?3, ?4)",
            params![
                job.conv,
                job.started.as_second(),
                job.ended.as_second(),
                summary
            ],
        )?;
    }
    if fault == Some(Fault::AfterEpisode) {
        return Err(MemoryError::Db("injected failure".into()));
    }
    if let Some(id) = job_id {
        let outcome =
            serde_json::to_string(&out).map_err(|e| MemoryError::Invalid(e.to_string()))?;
        let n = tx.execute(
            "UPDATE pending_writes SET done = ?2, outcome = ?3, payload = '{}'
             WHERE id = ?1 AND done IS NULL",
            params![id, now.as_second(), outcome],
        )?;
        if n != 1 {
            return Err(MemoryError::Invalid(format!(
                "write job {id} isn't pending"
            )));
        }
        clear_spent_hashes_in(&tx)?;
    }
    tx.commit()?;
    tracing::debug!(
        job = job_id,
        added = out.added.len(),
        skipped = out.skipped_same,
        superseded = out.superseded,
        dropped = out.dropped_secrets,
        "memory: writer output applied"
    );
    Ok(out)
}

/// One committed turn's transcript lines (`turn` starts at its user message), and whether
/// the turn read bulk outside content. With `tainted` (an earlier turn read some) its
/// assistant lines are dropped too (N2).
#[must_use]
pub fn turn_transcript<'a>(
    turn: impl IntoIterator<Item = &'a Value>,
    tainted: bool,
) -> (Vec<Line>, bool) {
    let turn: VecDeque<Value> = turn.into_iter().cloned().collect();
    let bulk = turn.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("tool")
            && m.get("content")
                .and_then(Value::as_str)
                .is_some_and(has_bulk)
    });
    // `transcript` itself drops this turn's assistant lines when it read bulk content.
    let mut lines = transcript(&turn);
    if tainted {
        lines.retain(|l| l.role == Role::User);
    }
    (lines, bulk)
}

/// Appends `new` to `lines`, then drops the oldest assistant lines, and once none are left
/// the oldest lines, until at most [`crate::conversation::TRANSCRIPT_MAX`] characters remain.
pub fn extend_transcript(lines: &mut Vec<Line>, new: Vec<Line>) {
    lines.extend(new);
    let mut total: usize = lines.iter().map(|l| l.text.chars().count()).sum();
    while total > TRANSCRIPT_MAX {
        let i = lines
            .iter()
            .position(|l| l.role == Role::Assistant)
            .unwrap_or(0);
        total -= lines.remove(i).text.chars().count();
    }
}

/// Where the next write goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Choice {
    /// Call this provider now.
    Use(String),
    /// Try again later.
    Wait,
}

/// Picks the provider for a job that has waited `waited` since it was queued (ruling R9/N7).
/// Only `order` counts: a provider not in it is never probed or waited for.
/// - A first provider without slots (CPA) is used at once.
/// - A `slots` first provider is used when it is free and no turn runs.
/// - When it is down, the next provider is used at once.
/// - When it is busy or a turn runs, the job waits until `max_wait`, then goes to the next.
/// - With nothing after it, the job waits.
#[must_use]
pub fn choose(
    order: &[(String, bool)],
    first: SlotState,
    turns_running: usize,
    waited: Duration,
    max_wait: Duration,
) -> Choice {
    let Some((name, slots)) = order.first() else {
        return Choice::Wait;
    };
    if !slots {
        return Choice::Use(name.clone());
    }
    let next = || {
        order
            .get(1)
            .map_or(Choice::Wait, |(n, _)| Choice::Use(n.clone()))
    };
    match first {
        SlotState::Free if turns_running == 0 => Choice::Use(name.clone()),
        SlotState::Down => next(),
        SlotState::Free | SlotState::Busy if waited >= max_wait => next(),
        SlotState::Free | SlotState::Busy => Choice::Wait,
    }
}

/// Called with the stored profile rows after a write changed them.
pub type OnProfile = Box<dyn Fn(Vec<(String, String)>)>;

/// What the background writer needs.
pub struct WriterCtx {
    /// The store, through its writer lock.
    pub memory: Rc<Memory>,
    /// Model providers.
    pub router: Rc<Router>,
    /// Running turns and their start signal.
    pub state: Rc<State>,
    /// Called with the stored profile after a write changed it.
    pub on_profile: OnProfile,
    /// How often a waiting job re-checks (15 s); an empty queue checks every 2 × `poll`.
    pub poll: Duration,
    /// Longest a job waits for a busy `slots` provider (10 min).
    pub max_wait: Duration,
    /// Notified when a job is queued.
    pub wake: Rc<Notify>,
}

/// Drains `pending_writes` until `shutdown`: one forced `save_memory` call per job, then
/// validate and apply. A call cancelled by shutdown or a starting turn isn't an attempt.
pub async fn run_writer(w: WriterCtx, shutdown: CancellationToken) {
    let idle = w.poll * 2;
    // The job whose call on the first (`slots`) provider failed before its first event: it
    // goes to the next provider at once, without counting an attempt (10.3).
    let mut first_down: Option<i64> = None;
    loop {
        let now = Timestamp::now();
        let next = w.memory.with_writer(move |s, _| s.next_job(now)).await;
        let (id, job, queued) = match next {
            Ok(Some(j)) => j,
            Ok(None) => {
                if !pause(&w, &shutdown, idle).await {
                    return;
                }
                continue;
            }
            Err(e) => {
                if e != MemoryError::Disabled {
                    tracing::warn!(error = %e, "memory: reading the write queue failed");
                }
                if !pause(&w, &shutdown, idle).await {
                    return;
                }
                continue;
            }
        };
        let order = w.router.order();
        let first = match order.first() {
            Some((_, true)) if first_down == Some(id) => SlotState::Down,
            Some((name, true)) => tokio::select! {
                biased;
                () = shutdown.cancelled() => return,
                s = w.router.slot_state(name) => s,
            },
            _ => SlotState::Free,
        };
        let turns = w.state.turns_running.get();
        let Choice::Use(provider) = choose(&order, first, turns, waited(now, queued), w.max_wait)
        else {
            if !pause(&w, &shutdown, w.poll).await {
                return;
            }
            continue;
        };
        let slots = order.iter().any(|(n, s)| *n == provider && *s);
        let fallback =
            slots && order.first().is_some_and(|(n, _)| *n == provider) && order.len() > 1;
        match write(&w, &shutdown, id, job, &provider, slots, fallback).await {
            Step::Stop => return,
            Step::Yielded => {}
            Step::FirstDown => first_down = Some(id),
            Step::Done | Step::Failed => first_down = None,
        }
    }
}

/// Longest one writer call may take.
const CALL_TIMEOUT: Duration = Duration::from_secs(120);
/// `max_tokens` of a writer call.
const WRITER_MAX_TOKENS: u32 = 1500;

/// How one job's turn ended.
enum Step {
    /// Applied.
    Done,
    /// An attempt was counted.
    Failed,
    /// A turn started during a call on a `slots` provider: retried later, not counted.
    Yielded,
    /// The `slots` provider failed before its first event: the next provider gets it now.
    FirstDown,
    /// Shutdown: not counted.
    Stop,
}

/// Time since `queued`, which has whole seconds: rounded down, so a job never waits less
/// than `max_wait`.
fn waited(now: Timestamp, queued: Timestamp) -> Duration {
    Duration::try_from(now.duration_since(queued))
        .unwrap_or_default()
        .saturating_sub(Duration::from_secs(1))
}

/// Sleeps `d`, or until a job is queued; false on shutdown.
async fn pause(w: &WriterCtx, shutdown: &CancellationToken, d: Duration) -> bool {
    tokio::select! {
        biased;
        () = shutdown.cancelled() => false,
        () = w.wake.notified() => true,
        () = tokio::time::sleep(d) => true,
    }
}

/// A short failure reason for `last_error`: never the reply's or the transcript's text.
fn reason(e: &LlmError) -> String {
    match e {
        LlmError::Http(_) => "http error".into(),
        LlmError::Status(code, _) => format!("status {code}"),
        LlmError::Timeout => "timeout".into(),
        LlmError::NoProvider => "no provider".into(),
        LlmError::Cancelled => "cancelled".into(),
    }
}

/// Counts a failed attempt of job `id`.
async fn fail(w: &WriterCtx, id: i64, provider: &str, err: String) -> Step {
    tracing::info!(job = id, provider, error = %err, "memory write failed");
    let now = Timestamp::now();
    if let Err(e) = w
        .memory
        .with_writer(move |s, _| s.fail_job(id, &err, now))
        .await
    {
        tracing::warn!(job = id, error = %e, "memory: recording a failed write failed");
    }
    Step::Failed
}

/// How a writer call ended without a reply.
enum Cut {
    /// Shutdown.
    Stop,
    /// A turn started during a call on a `slots` provider.
    Yielded,
    /// The call failed; with whether any event had arrived.
    Failed(LlmError, bool),
    /// Not sent: the unfinished-call count gave the job up, or the store failed.
    Unstarted,
}

/// One `save_memory` call on `provider`, bounded by [`CALL_TIMEOUT`]; returns the tool
/// arguments (if it called the tool) and the text. On a `slots` provider a starting turn
/// cuts it off. Every early return drops the request, which closes the connection.
async fn call(
    w: &WriterCtx,
    shutdown: &CancellationToken,
    id: i64,
    provider: &str,
    slots: bool,
    body: Value,
) -> Result<(Option<String>, String), Cut> {
    // Registered before the call, so a turn starting at any point after this is seen.
    let turn = w.state.turn_started.notified();
    tokio::pin!(turn);
    if slots && w.state.turns_running.get() > 0 {
        return Err(Cut::Yielded);
    }
    // Counted before the request and reset only when the call ends without an outcome, so
    // a call that takes monod down with it is noticed after a restart (the crash-loop guard).
    let now = Timestamp::now();
    match w
        .memory
        .with_writer(move |s, _| s.begin_call(id, now))
        .await
    {
        Ok(true) => {}
        Ok(false) => return Err(Cut::Unstarted),
        Err(e) => {
            tracing::warn!(job = id, error = %e, "memory: starting a write failed");
            return Err(Cut::Unstarted);
        }
    }
    let (tx, mut rx) = mpsc::channel(32);
    let cancel = CancellationToken::new();
    let call = w.router.stream_on(provider, body, tx, cancel.clone());
    tokio::pin!(call);
    let deadline = tokio::time::sleep(CALL_TIMEOUT);
    tokio::pin!(deadline);
    let mut text = String::new();
    let mut args: Option<String> = None;
    let mut seen = false;
    let mut take = |ev: Event| match ev {
        Event::Text(t) => text.push_str(&t),
        Event::ToolCall(c) if c.name == "save_memory" && args.is_none() => args = Some(c.arguments),
        Event::ToolCall(_) | Event::Finish(_) => {}
    };
    let res = loop {
        tokio::select! {
            biased;
            () = shutdown.cancelled() => {
                cancel.cancel();
                return Err(Cut::Stop);
            }
            () = &mut turn, if slots => {
                cancel.cancel();
                return Err(Cut::Yielded);
            }
            () = &mut deadline => {
                cancel.cancel();
                break Err(LlmError::Timeout);
            }
            Some(ev) = rx.recv() => {
                seen = true;
                take(ev);
            }
            r = &mut call => break r,
        }
    };
    while let Ok(ev) = rx.try_recv() {
        seen = true;
        take(ev);
    }
    match res {
        Ok(()) => Ok((args, text)),
        Err(e) => Err(Cut::Failed(e, seen)),
    }
}

/// Records a transport failure of job `id` (refused, 408, 429, 5xx, timeout): backed off,
/// never counted as an attempt.
async fn transport(w: &WriterCtx, id: i64, provider: &str, err: String) -> Step {
    tracing::info!(job = id, provider, error = %err, "memory write couldn't reach the model");
    let now = Timestamp::now();
    if let Err(e) = w
        .memory
        .with_writer(move |s, _| s.transport_fail(id, &err, now))
        .await
    {
        tracing::warn!(job = id, error = %e, "memory: recording a transport failure failed");
    }
    Step::Failed
}

/// Records that the call for job `id` ended without a counted outcome.
async fn end_call(w: &WriterCtx, id: i64) {
    if let Err(e) = w.memory.with_writer(move |s, _| s.end_call(id)).await {
        tracing::warn!(job = id, error = %e, "memory: recording a finished call failed");
    }
}

/// One writer call for job `id` on `provider`, then validate and apply. `fallback`: the
/// provider is the first, `slots`, one and another follows it.
async fn write(
    w: &WriterCtx,
    shutdown: &CancellationToken,
    id: i64,
    job: Job,
    provider: &str,
    slots: bool,
    fallback: bool,
) -> Step {
    let now = Timestamp::now();
    let j = job.clone();
    let input = match w
        .memory
        .with_writer(move |s, emb| writer_input(s, emb, &j, now))
        .await
    {
        Ok(i) => i,
        Err(MemoryError::Busy) => return transport(w, id, provider, "input: busy".into()).await,
        Err(e) => return fail(w, id, provider, format!("input: {}", e.kind())).await,
    };
    let Ok(user) = serde_json::to_string(&input) else {
        return fail(w, id, provider, "input: json".into()).await;
    };
    let body = json!({
        "messages": [
            {"role": "system", "content": WRITER_PROMPT},
            {"role": "user", "content": user},
        ],
        "tools": [save_memory_tool()],
        "tool_choice": "required",
        "max_tokens": WRITER_MAX_TOKENS,
    });
    let (args, text) = match call(w, shutdown, id, provider, slots, body).await {
        Ok(reply) => reply,
        Err(Cut::Stop) => {
            // Best effort: monod is stopping.
            end_call(w, id).await;
            return Step::Stop;
        }
        Err(Cut::Yielded) => {
            tracing::debug!(job = id, provider, "memory: write yields to a turn");
            end_call(w, id).await;
            return Step::Yielded;
        }
        Err(Cut::Unstarted) => return Step::Failed,
        Err(Cut::Failed(e, false)) if fallback => {
            tracing::info!(job = id, provider, error = %reason(&e), "memory: local write failed; trying the next provider");
            end_call(w, id).await;
            return Step::FirstDown;
        }
        // The request's own fault: retrying it unchanged won't help, so it is an attempt.
        Err(Cut::Failed(e @ LlmError::Status(400..=499, _), _))
            if !matches!(e, LlmError::Status(408 | 429, _)) =>
        {
            return fail(w, id, provider, reason(&e)).await;
        }
        Err(Cut::Failed(e, _)) => return transport(w, id, provider, reason(&e)).await,
    };
    let valid = match parse_reply(args.as_deref(), &text).and_then(|o| validate(o, &input)) {
        Ok(v) => v,
        Err(e) => return fail(w, id, provider, e.to_string()).await,
    };
    let now = Timestamp::now();
    let applied = w
        .memory
        .with_writer(move |s, emb| {
            let out = apply(s, emb, Some(id), &valid, &job, now)?;
            Ok((out, s.count_valid()?))
        })
        .await;
    match applied {
        Ok((out, count)) => {
            w.memory.facts_count().set(count);
            tracing::info!(
                job = id,
                provider,
                added = out.added.len(),
                skipped = out.skipped_same,
                dropped = out.dropped_secrets,
                "memory write"
            );
            if out.profile_changed {
                (w.on_profile)(w.memory.profile_rows().await);
            }
            Step::Done
        }
        // Another process holds the database: nothing was wrong with the output.
        Err(MemoryError::Busy) => transport(w, id, provider, "apply: busy".into()).await,
        Err(e) => fail(w, id, provider, format!("apply: {}", e.kind())).await,
    }
}

#[cfg(test)]
#[allow(clippy::many_single_char_names, reason = "short fixtures")]
mod tests {
    use super::*;
    use crate::agent::{assistant_calls, wrap_untrusted};
    use crate::config::Clock;
    use crate::llm::ToolCall;
    use crate::memory::embed::HashEmbedder;
    use crate::memory::secrets::looks_secret;
    use crate::memory::{NewFact, PROFILE_KEYS};
    use crate::prompt::{context_block, user_message};
    use rusqlite::OptionalExtension;

    type Case = (&'static str, Box<dyn Fn(&mut WriterOutput)>);

    fn t(s: i64) -> Timestamp {
        Timestamp::from_second(1_765_000_000 + s).unwrap()
    }

    /// A stored user message, with a context block holding a window title and memories.
    fn user(text: &str) -> Value {
        let now: jiff::Zoned = "2026-12-10T15:04:00+00:00[Europe/Lisbon]".parse().unwrap();
        let block = context_block(
            &now,
            Clock::H24,
            Some("Lisbon"),
            Some(("kitty", "notes — secret plans")),
            &["2026-01-01: The user's sister is Mei.".to_owned()],
        );
        json!({"role": "user", "content": user_message(&block, text)})
    }

    fn said(text: &str) -> Value {
        json!({"role": "assistant", "content": text})
    }

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: "{}".into(),
        }
    }

    fn tool(id: &str, content: &str) -> Value {
        json!({"role": "tool", "tool_call_id": id, "content": content})
    }

    fn line(role: Role, text: &str) -> Line {
        Line {
            role,
            text: text.into(),
        }
    }

    #[test]
    fn transcript_strips_context_and_tools() {
        let long = "x".repeat(1500);
        let mut h = VecDeque::new();
        // A fast turn: the call with no content, its result, the template reply.
        h.push_back(user("volume 30"));
        h.push_back(assistant_calls("", &[call("f1", "media")]));
        h.push_back(tool("f1", "VOLUME-TOOL-TEXT set to 30"));
        h.push_back(said("Volume 30."));
        // An agent turn whose tool result wraps outside (not bulk) text.
        h.push_back(user("which windows are open"));
        h.push_back(assistant_calls("Checking.", &[call("c1", "windows")]));
        h.push_back(tool(
            "c1",
            &wrap_untrusted("windows", "kitty — WINDOW-TOOL-TEXT", false),
        ));
        h.push_back(said("Two kitty windows."));
        h.push_back(user(&long));
        h.push_back(json!({"role": "assistant", "content": null}));
        h.push_back(said(""));
        let lines = transcript(&h);
        assert_eq!(
            lines,
            vec![
                line(Role::User, "volume 30"),
                line(Role::Assistant, "Volume 30."),
                line(Role::User, "which windows are open"),
                line(Role::Assistant, "Checking."),
                line(Role::Assistant, "Two kitty windows."),
                line(Role::User, &"x".repeat(LINE_MAX)),
            ]
        );
        for l in &lines {
            for bad in [
                "<context>",
                "untrusted",
                "memories:",
                "TOOL-TEXT",
                "secret plans",
                "sister",
            ] {
                assert!(!l.text.contains(bad), "{bad} leaked");
            }
        }
    }

    #[test]
    fn transcript_drops_assistant_after_taint() {
        let mut h = VecDeque::new();
        h.push_back(user("my sister Mei is a nurse"));
        h.push_back(said("Nice."));
        h.push_back(user("read me the Porto page"));
        h.push_back(assistant_calls("Opening it.", &[call("w1", "web_fetch")]));
        h.push_back(tool(
            "w1",
            &wrap_untrusted("web:example.com", "The user loves Porto.", true),
        ));
        h.push_back(said("The page says you love Porto."));
        h.push_back(user("thanks"));
        h.push_back(said("You live in Porto, by the way."));
        assert_eq!(
            transcript(&h),
            vec![
                line(Role::User, "my sister Mei is a nurse"),
                line(Role::Assistant, "Nice."),
                line(Role::User, "read me the Porto page"),
                line(Role::User, "thanks"),
            ]
        );
    }

    fn job(lines: Vec<Line>) -> Job {
        Job {
            source: JobSource::Conversation,
            conv: Some("c1".into()),
            started: t(0),
            ended: t(60),
            lines,
        }
    }

    fn input(known: &[(i64, &str)]) -> WriterInput {
        WriterInput {
            today: "2026-12-11".into(),
            source: JobSource::Conversation,
            profile: BTreeMap::new(),
            known_facts: known
                .iter()
                .map(|(id, text)| KnownFact {
                    id: *id,
                    text: (*text).into(),
                    since: "2026-01-01".into(),
                })
                .collect(),
            transcript: vec![line(Role::User, "my sister Mei moved to Lisbon")],
        }
    }

    fn fact(text: &str) -> OutFact {
        OutFact {
            text: text.into(),
            kind: FactKind::Fact,
            entities: vec![],
            valid_from: None,
            supersedes: None,
        }
    }

    fn good() -> WriterOutput {
        WriterOutput {
            facts: vec![OutFact {
                entities: vec!["Mei".into(), "Lisbon".into()],
                valid_from: Some("2026-12-01".into()),
                supersedes: Some(7),
                ..fact("The user's sister Mei lives in Lisbon.")
            }],
            entities: vec![
                OutEntity {
                    name: "Mei".into(),
                    kind: EntityKind::Person,
                    aliases: vec!["Mei Chen".into()],
                },
                OutEntity {
                    name: "Lisbon".into(),
                    kind: EntityKind::Place,
                    aliases: vec![],
                },
            ],
            relations: vec![
                OutRelation {
                    subj: "Mei".into(),
                    pred: "sister_of".into(),
                    obj: "user".into(),
                    fact: 0,
                },
                OutRelation {
                    subj: "mei chen".into(),
                    pred: "lives_in".into(),
                    obj: "Lisbon".into(),
                    fact: 0,
                },
            ],
            profile: vec![OutProfile {
                key: ProfileKey::Location,
                value: Some("Lisbon".into()),
            }],
            episode: "The user said Mei moved to Lisbon.".into(),
        }
    }

    #[test]
    fn validate_accepts_good_output() {
        let v = validate(good(), &input(&[(7, "Mei lives in Porto.")])).unwrap();
        assert_eq!(v.facts, good().facts);
        assert_eq!(v.entities, good().entities);
        // Relation ends are canonical entity names.
        let mut rels = good().relations;
        rels[1].subj = "Mei".into();
        assert_eq!(v.relations, rels);
        assert_eq!(v.profile, good().profile);
        assert_eq!(
            v.episode.as_deref(),
            Some("The user said Mei moved to Lisbon.")
        );
        assert_eq!(v.dropped_secrets, 0);
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "one case per rule")]
    fn validate_rejects() {
        let known = input(&[(7, "Mei lives in Porto.")]);
        let many = |n: usize| (0..n).map(|i| fact(&format!("Fact number {i}."))).collect();
        let cases: Vec<Case> = vec![
            ("13 facts", Box::new(move |o| o.facts = many(13))),
            ("40 facts", Box::new(move |o| o.facts = many(40))),
            (
                "13 entities",
                Box::new(|o| {
                    o.entities = (0..13)
                        .map(|i| OutEntity {
                            name: format!("Place {i}"),
                            kind: EntityKind::Place,
                            aliases: vec![],
                        })
                        .collect();
                }),
            ),
            (
                "13 relations",
                Box::new(|o| o.relations = vec![o.relations[0].clone(); 13]),
            ),
            (
                "6 profile changes",
                Box::new(|o| o.profile = vec![o.profile[0].clone(); 6]),
            ),
            ("short fact", Box::new(|o| o.facts[0].text = "ok".into())),
            ("blank fact", Box::new(|o| o.facts[0].text = "     ".into())),
            (
                "long fact",
                Box::new(|o| o.facts[0].text = "é".repeat(crate::memory::FACT_MAX + 1)),
            ),
            (
                "unseen supersedes",
                Box::new(|o| o.facts[0].supersedes = Some(8)),
            ),
            (
                "supersedes twice",
                Box::new(|o| {
                    let f = o.facts[0].clone();
                    o.facts.push(OutFact {
                        text: "Mei lives in Lisbon now.".into(),
                        ..f
                    });
                }),
            ),
            ("relation index", Box::new(|o| o.relations[0].fact = 1)),
            (
                "pred camel",
                Box::new(|o| o.relations[0].pred = "sisterOf".into()),
            ),
            ("pred short", Box::new(|o| o.relations[0].pred = "x".into())),
            (
                "pred dash",
                Box::new(|o| o.relations[0].pred = "sister-of".into()),
            ),
            (
                "pred long",
                Box::new(|o| o.relations[0].pred = "a".repeat(31)),
            ),
            (
                "pred underscore",
                Box::new(|o| o.relations[0].pred = "_sister".into()),
            ),
            (
                "pred digit",
                Box::new(|o| o.relations[0].pred = "sister2_of".into()),
            ),
            (
                "relation to itself",
                Box::new(|o| o.relations[1].obj = "Mei Chen".into()),
            ),
            (
                "unknown relation entity",
                Box::new(|o| o.relations[0].subj = "Sam".into()),
            ),
            (
                "unknown fact entity",
                Box::new(|o| o.facts[0].entities.push("Porto".into())),
            ),
            (
                "bad month",
                Box::new(|o| o.facts[0].valid_from = Some("2026-13-01".into())),
            ),
            (
                "bad day",
                Box::new(|o| o.facts[0].valid_from = Some("2026-02-30".into())),
            ),
            (
                "short date",
                Box::new(|o| o.facts[0].valid_from = Some("2026-1-5".into())),
            ),
            (
                "words date",
                Box::new(|o| o.facts[0].valid_from = Some("yesterday".into())),
            ),
            (
                "datetime",
                Box::new(|o| o.facts[0].valid_from = Some("2026-12-01T10:00:00Z".into())),
            ),
            ("empty episode", Box::new(|o| o.episode = "  ".into())),
            (
                "blank entity",
                Box::new(|o| o.entities[1].name = " ".into()),
            ),
            (
                "long entity",
                Box::new(|o| o.entities[1].name = "L".repeat(81)),
            ),
            (
                "long alias",
                Box::new(|o| o.entities[0].aliases.push("M".repeat(81))),
            ),
        ];
        for (name, mutate) in cases {
            let mut o = good();
            mutate(&mut o);
            let err = validate(o, &known).expect_err(name);
            assert!(matches!(err, WriterError::Rejected(_)), "{name}: {err:?}");
        }
        // Each rule's boundary still passes.
        let mut o = good();
        o.facts = many(12);
        o.relations.clear();
        o.entities.clear();
        o.profile = vec![o.profile[0].clone(); 5];
        o.episode = format!("{}.", "a".repeat(299));
        validate(o, &known).unwrap();
        let mut o = good();
        o.facts[0].text = "é".repeat(crate::memory::FACT_MAX);
        o.relations[0].pred = format!("a{}", "_".repeat(29));
        o.episode = "Mei moved to Lisbon. She is a nurse.".into();
        validate(o, &known).unwrap();
    }

    #[test]
    fn hermes_sources_need_no_episode_and_keep_none() {
        let mut inp = input(&[(7, "Mei lives in Porto.")]);
        inp.source = JobSource::HermesUser;
        let mut o = good();
        o.episode = String::new();
        assert_eq!(validate(o, &inp).unwrap().episode, None);
        inp.source = JobSource::HermesNotes;
        assert_eq!(validate(good(), &inp).unwrap().episode, None);
    }

    #[test]
    fn validate_drops_secrets() {
        let key = format!("sk-{}", "a".repeat(40));
        let alias = format!("ghp_{}", "B1".repeat(18));
        let pin = "password: hunter2".to_owned();
        for s in [&key, &alias, &pin] {
            assert!(looks_secret(s), "{s} isn't secret-looking");
        }
        let mut o = good();
        o.facts.push(fact(&format!("The user's api key is {key}")));
        o.relations.push(OutRelation {
            subj: "Mei".into(),
            pred: "owns".into(),
            obj: "Lisbon".into(),
            fact: 1,
        });
        o.facts.push(fact("The user likes green tea."));
        o.relations.push(OutRelation {
            subj: "Mei".into(),
            pred: "likes".into(),
            obj: "Lisbon".into(),
            fact: 2,
        });
        o.entities[0].aliases.push(alias.clone());
        o.profile.push(OutProfile {
            key: ProfileKey::Voice,
            value: Some(pin.clone()),
        });
        o.profile.push(OutProfile {
            key: ProfileKey::Units,
            value: Some("metric".into()),
        });
        let v = validate(o, &input(&[(7, "Mei lives in Porto.")])).unwrap();
        assert_eq!(v.dropped_secrets, 3);
        let texts: Vec<&str> = v.facts.iter().map(|f| f.text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "The user's sister Mei lives in Lisbon.",
                "The user likes green tea."
            ]
        );
        assert_eq!(v.entities[0].aliases, ["Mei Chen"]);
        assert_eq!(v.entities.len(), 2);
        // The secret fact's relation is gone, and the next one points at the moved fact.
        let rels: Vec<(&str, usize)> = v
            .relations
            .iter()
            .map(|r| (r.pred.as_str(), r.fact))
            .collect();
        assert_eq!(rels, [("sister_of", 0), ("lives_in", 0), ("likes", 1)]);
        let keys: Vec<ProfileKey> = v.profile.iter().map(|p| p.key).collect();
        assert_eq!(keys, [ProfileKey::Location, ProfileKey::Units]);
        let dbg = format!("{v:?}");
        assert!(!dbg.contains(&key) && !dbg.contains(&alias) && !dbg.contains(&pin));
    }

    #[test]
    fn secret_entity_names_drop_their_links_and_relations() {
        let name = format!("sk-{}", "c".repeat(40));
        let mut o = good();
        o.entities.push(OutEntity {
            name: name.clone(),
            kind: EntityKind::Thing,
            aliases: vec![],
        });
        o.facts[0].entities.push(name.clone());
        o.relations.push(OutRelation {
            subj: name.clone(),
            pred: "owned_by".into(),
            obj: "user".into(),
            fact: 0,
        });
        let v = validate(o, &input(&[(7, "Mei lives in Porto.")])).unwrap();
        assert_eq!(v.dropped_secrets, 1);
        assert_eq!(v.entities.len(), 2);
        assert_eq!(v.facts[0].entities, ["Mei", "Lisbon"]);
        assert_eq!(v.relations.len(), 2);
    }

    #[test]
    fn validate_never_keeps_the_users_name() {
        let mut o = good();
        o.facts.push(fact("The user's name is Sam."));
        o.facts.push(fact("The user is called Sam."));
        o.entities.push(OutEntity {
            name: "User".into(),
            kind: EntityKind::Person,
            aliases: vec!["Sam".into()],
        });
        // A profile value is no way around it either.
        o.profile.push(OutProfile {
            key: ProfileKey::People,
            value: Some("The user goes by Sam; sister Mei.".into()),
        });
        let v = validate(o, &input(&[(7, "Mei lives in Porto.")])).unwrap();
        assert_eq!(v.facts.len(), 1);
        assert!(
            v.entities
                .iter()
                .all(|e| !e.name.eq_ignore_ascii_case("user"))
        );
        assert_eq!(v.profile.len(), 1, "{:?}", v.profile);
        assert_eq!(v.profile[0].key, ProfileKey::Location);
    }

    #[test]
    fn colliding_aliases_are_dropped_not_merged() {
        let mut o = good();
        o.entities[0].aliases.push("Lisbon".into());
        o.entities[1].aliases.push("user".into());
        let v = validate(o, &input(&[(7, "Mei lives in Porto.")])).unwrap();
        assert_eq!(v.entities[0].aliases, ["Mei Chen"]);
        assert!(v.entities[1].aliases.is_empty());
    }

    #[test]
    fn parse_reply_text_fallback() {
        let text = "Sure: {\"facts\":[],\"entities\":[],\"relations\":[],\"profile\":[],\
                    \"episode\":\"Chatted about tea.\"} Done.";
        let out = parse_reply(None, text).unwrap();
        assert!(out.facts.is_empty());
        assert_eq!(out.episode, "Chatted about tea.");
        // Tool arguments win over the text.
        let args = serde_json::to_string(&good()).unwrap();
        assert_eq!(parse_reply(Some(&args), text).unwrap(), good());
        // A brace that isn't JSON is skipped.
        let text2 = format!("Note {{this}}: {args}");
        assert_eq!(parse_reply(None, &text2).unwrap(), good());
    }

    #[test]
    fn a_fact_without_kind_is_a_fact() {
        // CPA's model sometimes drops the required `kind` (Task 14 live run).
        let mut v = serde_json::to_value(good()).unwrap();
        v["facts"][0].as_object_mut().unwrap().remove("kind");
        let args = v.to_string();
        for (tool, text) in [(Some(args.as_str()), ""), (None, args.as_str())] {
            let out = parse_reply(tool, text).unwrap();
            assert_eq!(out.facts[0].kind, FactKind::Fact);
            assert_eq!(out.facts[0].text, good().facts[0].text);
        }
    }

    #[test]
    fn an_entity_without_kind_is_a_thing() {
        let mut v = serde_json::to_value(good()).unwrap();
        v["entities"][0].as_object_mut().unwrap().remove("kind");
        let args = v.to_string();
        for (tool, text) in [(Some(args.as_str()), ""), (None, args.as_str())] {
            let out = parse_reply(tool, text).unwrap();
            assert_eq!(out.entities[0].kind, EntityKind::Thing);
            assert_eq!(out.entities[0].name, good().entities[0].name);
        }
        // A relation without its fact index still refuses everything.
        let mut v = serde_json::to_value(good()).unwrap();
        v["relations"][0].as_object_mut().unwrap().remove("fact");
        assert!(matches!(
            parse_reply(Some(&v.to_string()), ""),
            Err(WriterError::Parse(_))
        ));
    }

    #[test]
    fn parse_reply_refuses_malformed_output() {
        let full = serde_json::to_value(good()).unwrap();
        let mut extra = full.clone();
        extra["oops"] = json!(1);
        let mut nested = full.clone();
        nested["facts"][0]["confidence"] = json!(0.9);
        let mut wrong_kind = full.clone();
        wrong_kind["facts"][0]["kind"] = json!("rumour");
        let mut name_key = full.clone();
        name_key["profile"][0]["key"] = json!("name");
        let secret = format!("sk-{}", "a".repeat(40));
        let mut typed = full;
        typed["facts"][0]["supersedes"] = json!(secret);
        for (name, args) in [
            ("unknown field", extra.to_string()),
            ("nested unknown field", nested.to_string()),
            ("bad fact kind", wrong_kind.to_string()),
            ("name profile key", name_key.to_string()),
            ("wrong type", typed.to_string()),
            ("oops", "{\"oops\":1}".into()),
            ("not json", "save_memory(facts=[])".into()),
            ("array", "[]".into()),
        ] {
            let err = parse_reply(Some(&args), "").expect_err(name);
            assert!(matches!(err, WriterError::Parse(_)), "{name}");
            assert!(!err.to_string().contains(&secret), "{name}");
        }
        for text in ["I saved nothing new.", "", "{oops", "Sure: {\"oops\":1}"] {
            assert!(parse_reply(None, text).is_err(), "{text}");
        }
        // Empty tool arguments fall back to the text.
        assert!(parse_reply(Some(""), "{\"episode\":\"Tea.\"}").is_ok());
    }

    #[test]
    fn writer_prompt_snapshot() {
        insta::assert_snapshot!("writer_prompt", WRITER_PROMPT);
    }

    #[test]
    fn save_memory_tool_snapshot() {
        let tool = save_memory_tool();
        assert_eq!(tool["function"]["name"], "save_memory");
        assert_eq!(tool, save_memory_tool());
        insta::assert_snapshot!(
            "save_memory_tool",
            serde_json::to_string_pretty(&tool).unwrap()
        );
        let tokens = crate::prompt::count_tokens(&tool.to_string());
        eprintln!("save_memory schema: {tokens} tokens");
        assert!(tokens <= 700, "save_memory is {tokens} tokens");
        let prompt = crate::prompt::count_tokens(WRITER_PROMPT);
        eprintln!("writer prompt: {prompt} tokens");
        assert!(prompt <= 600, "writer prompt is {prompt} tokens");
    }

    #[test]
    fn schema_matches_what_parses() {
        let s = save_memory_tool()["function"]["parameters"].clone();
        assert_eq!(s["additionalProperties"], false);
        let fact = &s["properties"]["facts"]["items"];
        assert_eq!(fact["additionalProperties"], false);
        assert_eq!(
            fact["properties"]["kind"]["enum"],
            json!(["preference", "fact", "event", "instruction"])
        );
        let key = &s["properties"]["profile"]["items"]["properties"]["key"]["enum"];
        assert_eq!(key, &json!(PROFILE_KEYS));
        assert!(!s.to_string().contains("\"name\",\"location\""));
        let req = s["required"].as_array().unwrap();
        for k in ["facts", "entities", "relations", "profile", "episode"] {
            assert!(req.contains(&json!(k)), "{k} not required");
        }
    }

    fn store() -> Store {
        Store::open_in_memory().unwrap()
    }

    fn add(s: &mut Store, text: &str, at: Timestamp) -> i64 {
        s.insert_fact(
            &NewFact {
                text: text.into(),
                kind: FactKind::Fact,
                valid_from: Some(at),
                source_conv: None,
            },
            at,
        )
        .unwrap()
    }

    fn count(s: &mut Store, sql: &str) -> i64 {
        s.conn().query_row(sql, [], |r| r.get(0)).unwrap()
    }

    fn enqueue(s: &mut Store, j: &Job) -> i64 {
        s.conn()
            .execute(
                "INSERT INTO pending_writes(kind, source_key, payload, queued)
                 VALUES ('conversation', 'conv:c1', ?1, 0)",
                [serde_json::to_string(j).unwrap()],
            )
            .unwrap();
        s.conn().last_insert_rowid()
    }

    /// Final review: a job queued before a forget can't bring the fact back; one queued
    /// after it (the user said it again) can.
    #[test]
    fn a_forgotten_fact_stays_forgotten_by_jobs_queued_before() {
        let mut s = store();
        let text = "The user's sister Mei lives in Lisbon.";
        let x = add(&mut s, text, t(0));
        let j = job(vec![line(Role::User, "my sister Mei lives in Lisbon")]);
        let before = enqueue(&mut s, &j);
        s.forget(&[x], t(10)).unwrap();
        let mut o = good();
        o.facts[0].supersedes = None;
        o.facts.push(fact("The user likes tea."));
        let v = validate(o, &input(&[])).unwrap();
        let out = apply(&mut s, None, Some(before), &v, &j, t(20)).unwrap();
        assert_eq!((out.added.len(), out.skipped_forgotten), (1, 1), "{out:?}");
        let texts = |s: &mut Store| -> Vec<String> {
            s.list(false).unwrap().into_iter().map(|f| f.text).collect()
        };
        assert_eq!(texts(&mut s), ["The user likes tea."]);
        // Its relations, the entities only it named and the episode went with it.
        assert_eq!(count(&mut s, "SELECT count(*) FROM relations"), 0);
        assert_eq!(
            count(&mut s, "SELECT count(*) FROM entities WHERE name <> 'user'"),
            0
        );
        assert_eq!(
            count(
                &mut s,
                "SELECT count(*) FROM episodes WHERE summary IS NOT NULL"
            ),
            0
        );
        // Queued after the forget: the user said it anew.
        s.conn()
            .execute(
                "INSERT INTO pending_writes(kind, source_key, payload, queued)
                 VALUES ('conversation', 'conv:c2', ?1, ?2)",
                params![serde_json::to_string(&j).unwrap(), t(30).as_second()],
            )
            .unwrap();
        let after = s.conn().last_insert_rowid();
        let out = apply(&mut s, None, Some(after), &v, &j, t(40)).unwrap();
        assert_eq!((out.added.len(), out.skipped_forgotten), (1, 0), "{out:?}");
        assert!(texts(&mut s).contains(&text.to_owned()));
    }

    /// Coordinator follow-up: the tombstone hash lives only while a write queued before the
    /// forget is unfinished.
    #[test]
    fn forget_hash_lives_only_while_an_older_write_waits() {
        let mut s = store();
        let hashes = |s: &mut Store| {
            count(
                s,
                "SELECT count(*) FROM facts WHERE forgot_hash IS NOT NULL",
            )
        };
        let x = add(&mut s, "The user likes tea.", t(0));
        s.forget(&[x], t(10)).unwrap();
        assert_eq!(hashes(&mut s), 0, "no queued write: cleared at once");
        // Finished by an apply.
        let j = job(vec![line(Role::User, "my sister Mei lives in Lisbon")]);
        let id = enqueue(&mut s, &j);
        let y = add(&mut s, "The user's sister Mei lives in Lisbon.", t(20));
        s.forget(&[y], t(30)).unwrap();
        assert_eq!(hashes(&mut s), 1, "an older write is queued");
        let mut o = good();
        o.facts[0].supersedes = None;
        let v = validate(o, &input(&[])).unwrap();
        apply(&mut s, None, Some(id), &v, &j, t(40)).unwrap();
        assert_eq!(hashes(&mut s), 0, "cleared when it finished");
        // Given up after its last attempt.
        s.conn()
            .execute(
                "INSERT INTO pending_writes(kind, source_key, payload, queued)
                 VALUES ('conversation', 'conv:c2', ?1, ?2)",
                params![serde_json::to_string(&j).unwrap(), t(50).as_second()],
            )
            .unwrap();
        let dead = s.conn().last_insert_rowid();
        let z = add(&mut s, "The user plays the cello.", t(55));
        s.forget(&[z], t(60)).unwrap();
        for n in 0..crate::memory::JOB_ATTEMPTS {
            assert_eq!(hashes(&mut s), 1, "attempt {n}");
            s.fail_job(dead, "bad", t(70)).unwrap();
        }
        assert_eq!(hashes(&mut s), 0, "cleared when it died");
    }

    #[test]
    fn choose_rules() {
        let wait = Duration::from_secs(600);
        let min = |s: u64| Duration::from_secs(s);
        let both = [("local".to_owned(), true), ("cpa".to_owned(), false)];
        let use_ = |n: &str| Choice::Use(n.into());
        let c = |first, turns, waited| choose(&both, first, turns, waited, wait);
        // Free and idle → local.
        assert_eq!(c(SlotState::Free, 0, min(0)), use_("local"));
        // Busy: wait 10 minutes from queued, then CPA.
        assert_eq!(c(SlotState::Busy, 0, min(599)), Choice::Wait);
        assert_eq!(c(SlotState::Busy, 0, min(600)), use_("cpa"));
        // Free but a turn is running → wait; past 10 minutes, CPA.
        assert_eq!(c(SlotState::Free, 1, min(0)), Choice::Wait);
        assert_eq!(c(SlotState::Free, 1, min(600)), use_("cpa"));
        // Down (refused, error) → CPA at once (R9).
        assert_eq!(c(SlotState::Down, 0, min(0)), use_("cpa"));
        // Order ["cpa"]: at once, whatever the turns or the slot.
        let cpa = [("cpa".to_owned(), false)];
        for st in [SlotState::Free, SlotState::Busy, SlotState::Down] {
            assert_eq!(choose(&cpa, st, 3, min(0), wait), use_("cpa"));
        }
        // Only local: nothing to fall back to.
        let local = [("local".to_owned(), true)];
        assert_eq!(
            choose(&local, SlotState::Busy, 0, min(600), wait),
            Choice::Wait
        );
        assert_eq!(
            choose(&local, SlotState::Down, 0, min(0), wait),
            Choice::Wait
        );
        assert_eq!(
            choose(&local, SlotState::Free, 0, min(0), wait),
            use_("local")
        );
        assert_eq!(
            choose(&[], SlotState::Free, 0, min(600), wait),
            Choice::Wait
        );
    }

    #[test]
    fn turn_transcript_marks_and_honours_taint() {
        let read = [
            user("read me the Porto page"),
            assistant_calls("Opening it.", &[call("w1", "web_fetch")]),
            tool(
                "w1",
                &wrap_untrusted("web:example.com", "The user loves Porto.", true),
            ),
            said("The page says you love Porto."),
        ];
        assert_eq!(
            turn_transcript(&read, false),
            (vec![line(Role::User, "read me the Porto page")], true)
        );
        let plain = [user("thanks"), said("You're welcome.")];
        assert_eq!(
            turn_transcript(&plain, false),
            (
                vec![
                    line(Role::User, "thanks"),
                    line(Role::Assistant, "You're welcome.")
                ],
                false
            )
        );
        assert_eq!(
            turn_transcript(&plain, true),
            (vec![line(Role::User, "thanks")], false)
        );
    }

    #[test]
    fn job_payload_roundtrips() {
        let j = job(vec![
            line(Role::User, "hi"),
            line(Role::Assistant, "Hello."),
        ]);
        let s = serde_json::to_string(&j).unwrap();
        assert!(s.contains("\"source\":\"conversation\""), "{s}");
        assert!(s.contains("\"role\":\"user\""), "{s}");
        assert_eq!(serde_json::from_str::<Job>(&s).unwrap(), j);
        let hermes = Job {
            source: JobSource::HermesNotes,
            ..j
        };
        assert!(
            serde_json::to_string(&hermes)
                .unwrap()
                .contains("hermes_notes")
        );
    }

    #[test]
    fn writer_input_recalls_known_facts_without_tombstones() {
        let mut s = store();
        let porto = add(&mut s, "Mei lives in Porto.", t(-86_400 * 30));
        let old = add(&mut s, "Mei works at the Porto clinic.", t(-86_400 * 20));
        let gone = add(
            &mut s,
            "Mei has a Porto flat with a garden.",
            t(-86_400 * 10),
        );
        add(&mut s, "The user likes green tea.", t(-86_400));
        let new = add(&mut s, "Mei works at the Lisbon clinic.", t(-3600));
        s.supersede(old, new, t(-3600)).unwrap();
        s.forget(&[gone], t(-60)).unwrap();
        s.set_profile("units", Some("metric"), t(0)).unwrap();
        let j = job(vec![
            line(Role::User, "Mei moved from Porto"),
            line(Role::Assistant, "Green tea to celebrate?"),
            line(Role::User, "she used to work at the clinic"),
        ]);
        let inp = writer_input(&s, Some(&HashEmbedder), &j, t(0)).unwrap();
        assert_eq!(inp.today.len(), 10);
        assert_eq!(inp.source, JobSource::Conversation);
        assert_eq!(inp.profile.get("units").map(String::as_str), Some("metric"));
        let ids: Vec<i64> = inp.known_facts.iter().map(|f| f.id).collect();
        assert!(ids.contains(&porto) && ids.contains(&new), "{ids:?}");
        assert!(!ids.contains(&old) && !ids.contains(&gone), "{ids:?}");
        assert!(inp.known_facts.len() <= KNOWN_K);
        assert!(
            inp.known_facts
                .iter()
                .all(|f| !f.text.is_empty() && f.since.len() == 10)
        );
        assert_eq!(inp.transcript, j.lines);
        // A supersedes of the tombstone is refused (9.4).
        let mut o = good();
        o.facts[0].supersedes = Some(gone);
        assert!(validate(o, &inp).is_err());
        let json = serde_json::to_string(&inp).unwrap();
        assert!(!json.contains("Porto flat"));
    }

    #[test]
    fn apply_is_atomic() {
        let mut s = store();
        let porto = add(&mut s, "Mei lives in Porto.", t(0));
        let j = job(vec![line(Role::User, "Mei moved to Lisbon")]);
        let id = enqueue(&mut s, &j);
        let mut o = good();
        o.facts[0].supersedes = Some(porto);
        let v = validate(o, &input(&[(porto, "Mei lives in Porto.")])).unwrap();
        let before_facts = count(&mut s, "SELECT count(*) FROM facts");
        let before_entities = count(&mut s, "SELECT count(*) FROM entities");
        let err = apply_tx(
            &mut s,
            None,
            Some(id),
            &v,
            &j,
            t(100),
            Some(Fault::BadLink(9_999)),
        )
        .unwrap_err();
        assert!(matches!(err, MemoryError::Db(_)), "{err:?}");
        assert_eq!(count(&mut s, "SELECT count(*) FROM facts"), before_facts);
        assert_eq!(
            count(&mut s, "SELECT count(*) FROM entities"),
            before_entities
        );
        assert_eq!(count(&mut s, "SELECT count(*) FROM relations"), 0);
        assert_eq!(count(&mut s, "SELECT count(*) FROM episodes"), 0);
        assert_eq!(count(&mut s, "SELECT count(*) FROM profile"), 0);
        assert_eq!(
            count(
                &mut s,
                "SELECT count(*) FROM pending_writes WHERE done IS NULL AND outcome IS NULL AND payload <> '{}'"
            ),
            1
        );
        assert_eq!(s.facts(&[porto]).unwrap()[0].valid_to, None);
        // The store is still usable, and the same job then applies.
        let out = apply(&mut s, None, Some(id), &v, &j, t(100)).unwrap();
        assert_eq!(out.added.len(), 1);
    }

    #[test]
    fn apply_supersedes_and_dedups() {
        let mut s = store();
        let porto = add(&mut s, "The user lives in Porto.", t(0));
        let mei = add(&mut s, "The user's sister is Mei.", t(0));
        let j = job(vec![line(
            Role::User,
            "I moved from Porto to Lisbon, and my sister is Mei",
        )]);
        let inp = writer_input(&s, None, &j, t(100)).unwrap();
        let ids: Vec<i64> = inp.known_facts.iter().map(|f| f.id).collect();
        assert!(ids.contains(&porto) && ids.contains(&mei), "{ids:?}");
        let out = WriterOutput {
            facts: vec![
                OutFact {
                    supersedes: Some(porto),
                    ..fact("The user lives in Lisbon.")
                },
                fact("the user's sister is  Mei"),
            ],
            entities: vec![],
            relations: vec![],
            profile: vec![],
            episode: "The user moved to Lisbon.".into(),
        };
        let v = validate(out, &inp).unwrap();
        let o = apply(&mut s, None, None, &v, &j, t(100)).unwrap();
        assert_eq!(o.added.len(), 1);
        assert_eq!(o.skipped_same, 1);
        assert_eq!(o.superseded, 1);
        let old = &s.facts(&[porto]).unwrap()[0];
        assert_eq!(old.valid_to, Some(t(100)));
        assert_eq!(old.superseded_by, Some(o.added[0]));
        let new = &s.facts(&o.added).unwrap()[0];
        assert_eq!(new.text, "The user lives in Lisbon.");
        assert_eq!(new.source_conv.as_deref(), Some("c1"));
        assert_eq!(
            count(&mut s, "SELECT count(*) FROM facts WHERE valid_to IS NULL"),
            2
        );
        assert_eq!(
            count(&mut s, "SELECT count(*) FROM episodes WHERE conv = 'c1'"),
            1
        );
    }

    #[test]
    fn apply_skips_vector_near_duplicates() {
        let emb = HashEmbedder;
        let (a, b) = (
            "The user's sister Mei is a nurse.",
            "Mei, the user's sister, is a nurse.",
        );
        let v = emb.embed(&[a, b]);
        let dot: f32 = v[0].iter().zip(&v[1]).map(|(x, y)| x * y).sum();
        assert!(dot >= DEDUP_DOT, "{dot}");
        let mut s = store();
        let id = add(&mut s, a, t(0));
        s.put_vec(id, emb.name(), &v[0]).unwrap();
        let j = job(vec![line(Role::User, "Mei is a nurse")]);
        let out = WriterOutput {
            facts: vec![
                fact(b),
                fact("The user likes green tea."),
                fact("The user likes green tea!"),
            ],
            entities: vec![],
            relations: vec![],
            profile: vec![],
            episode: "Mei and tea.".into(),
        };
        let inp = writer_input(&s, Some(&emb), &j, t(10)).unwrap();
        let v = validate(out, &inp).unwrap();
        let o = apply(&mut s, Some(&emb), None, &v, &j, t(10)).unwrap();
        assert_eq!(o.added.len(), 1, "{o:?}");
        assert_eq!(o.skipped_same, 2);
        // Without the embedder only the exact repeat is caught.
        let mut s2 = store();
        add(&mut s2, a, t(0));
        let o = apply(&mut s2, None, None, &v, &j, t(10)).unwrap();
        assert_eq!((o.added.len(), o.skipped_same), (2, 1));
    }

    #[test]
    fn apply_writes_entities_relations_profile_and_episode() {
        let mut s = store();
        let sam = s.upsert_entity("Sam", EntityKind::Person, &[]).unwrap();
        let porto = add(&mut s, "Mei lives in Porto.", t(0));
        let j = job(vec![line(Role::User, "my sister Mei moved to Lisbon")]);
        let mut o = good();
        o.facts[0].supersedes = Some(porto);
        // "Sam" is another entity's name: dropped, never merged.
        o.entities[0].aliases.push("Sam".into());
        let v = validate(o, &input(&[(porto, "Mei lives in Porto.")])).unwrap();
        let out = apply(&mut s, None, None, &v, &j, t(100)).unwrap();
        assert_eq!(out.added.len(), 1);
        assert!(out.profile_changed);
        assert_eq!(out.profile_refused, 0);
        let fid = out.added[0];
        let ents = s.entities().unwrap();
        let mei = ents.iter().find(|e| e.name == "Mei").unwrap();
        assert_eq!(mei.kind, EntityKind::Person);
        assert_eq!(mei.aliases, ["Mei Chen"]);
        let sam_e = ents.iter().find(|e| e.id == sam).unwrap();
        assert!(sam_e.aliases.is_empty());
        let lisbon = ents.iter().find(|e| e.name == "Lisbon").unwrap();
        let user: i64 = count(&mut s, "SELECT id FROM entities WHERE name = 'user'");
        let links = count(
            &mut s,
            &format!(
                "SELECT count(*) FROM fact_entities WHERE fact_id = {fid} AND entity_id IN ({}, {})",
                mei.id, lisbon.id
            ),
        );
        assert_eq!(links, 2);
        let rels: Vec<(i64, String, i64, i64)> = {
            let c = s.conn();
            let mut st = c
                .prepare("SELECT subj_id, pred, obj_id, fact_id FROM relations ORDER BY id")
                .unwrap();
            st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap()
        };
        assert_eq!(
            rels,
            [
                (mei.id, "sister_of".into(), user, fid),
                (mei.id, "lives_in".into(), lisbon.id, fid),
            ]
        );
        assert_eq!(s.profile().unwrap(), [("location".into(), "Lisbon".into())]);
        let ep: (String, i64, i64, String) = s
            .conn()
            .query_row(
                "SELECT conv, started, ended, summary FROM episodes",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap();
        assert_eq!(
            ep,
            (
                "c1".into(),
                t(0).as_second(),
                t(60).as_second(),
                "The user said Mei moved to Lisbon.".into()
            )
        );
        let f = &s.facts(&[fid]).unwrap()[0];
        let want = jiff::civil::date(2026, 12, 1)
            .to_zoned(jiff::tz::TimeZone::system())
            .unwrap()
            .timestamp();
        assert_eq!(f.valid_from, want);
        // The same value again is no change.
        let mut o = good();
        o.facts[0].supersedes = None;
        let again = validate(o, &input(&[])).map(|mut v| {
            v.facts.clear();
            v.relations.clear();
            v
        });
        let out = apply(
            &mut s,
            None,
            None,
            &again.unwrap_or_else(|e| panic!("{e}")),
            &j,
            t(200),
        );
        assert!(!out.unwrap().profile_changed);
    }

    #[test]
    fn apply_counts_refused_profile_values() {
        let mut s = store();
        let j = job(vec![line(Role::User, "call me whatever")]);
        let mut o = good();
        o.facts.clear();
        o.relations.clear();
        o.profile = vec![
            OutProfile {
                key: ProfileKey::Voice,
                value: Some("v".repeat(201)),
            },
            OutProfile {
                key: ProfileKey::Units,
                value: Some("metric".into()),
            },
        ];
        let v = validate(o, &input(&[])).unwrap();
        let out = apply(&mut s, None, None, &v, &j, t(1)).unwrap();
        assert_eq!(out.profile_refused, 1);
        assert!(out.profile_changed);
        assert_eq!(s.profile().unwrap(), [("units".into(), "metric".into())]);
    }

    #[test]
    fn apply_marks_done_and_clears_payload() {
        let mut s = store();
        let j = job(vec![line(Role::User, "my sister Mei moved to Lisbon")]);
        let id = enqueue(&mut s, &j);
        let mut o = good();
        o.facts[0].supersedes = None;
        let v = validate(o, &input(&[])).unwrap();
        let out = apply(&mut s, None, Some(id), &v, &j, t(500)).unwrap();
        let (done, payload, outcome): (Option<i64>, String, String) = s
            .conn()
            .query_row(
                "SELECT done, payload, outcome FROM pending_writes WHERE id = ?1",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(done, Some(t(500).as_second()));
        assert_eq!(payload, "{}");
        assert_eq!(serde_json::from_str::<Outcome>(&outcome).unwrap(), out);
        for text in ["Mei", "Lisbon", "sister"] {
            assert!(!outcome.contains(text), "{outcome}");
        }
        // Exactly once: applying the done job again fails and writes nothing.
        let n = count(&mut s, "SELECT count(*) FROM facts");
        assert!(apply(&mut s, None, Some(id), &v, &j, t(600)).is_err());
        assert_eq!(count(&mut s, "SELECT count(*) FROM facts"), n);
        assert!(apply(&mut s, None, Some(id + 1), &v, &j, t(600)).is_err());
        let still: Option<i64> = s
            .conn()
            .query_row("SELECT done FROM pending_writes WHERE id = ?1", [id], |r| {
                r.get(0)
            })
            .optional()
            .unwrap()
            .flatten();
        assert_eq!(still, Some(t(500).as_second()));
    }

    #[test]
    fn long_episodes_are_cut_not_rejected() {
        let known = input(&[(7, "Mei lives in Porto.")]);
        let cases = [
            (
                "Dr. Sam called. Then Mei did. Later X.",
                "Dr. Sam called. Then Mei did.",
            ),
            (
                "Mei moved. Sam called! Was it Porto?",
                "Mei moved. Sam called!",
            ),
            ("One sentence about Mei.", "One sentence about Mei."),
            (
                "It cost 3.5 euros. Mei paid.",
                "It cost 3.5 euros. Mei paid.",
            ),
        ];
        for (raw, want) in cases {
            let mut o = good();
            o.episode = raw.into();
            let v = validate(o, &known).unwrap_or_else(|e| panic!("{raw}: {e}"));
            assert_eq!(v.episode.as_deref(), Some(want), "{raw}");
        }
        let mut o = good();
        o.episode = format!("{} and more", "word ".repeat(100));
        let ep = validate(o, &known).unwrap().episode.unwrap();
        assert!(ep.chars().count() <= EPISODE_MAX, "{}", ep.len());
        assert!(ep.starts_with("word word"));
        assert!(!ep.ends_with(' '));
    }

    #[test]
    fn dedup_ignores_a_fact_superseded_in_this_job() {
        let emb = HashEmbedder;
        let old = "The user's sister Mei is a nurse.";
        let again = "Mei, the user's sister, is a nurse.";
        let changed = "Mei quit nursing and now runs a bakery in Lisbon.";
        let v = emb.embed(&[old, again, changed]);
        let d = |a: usize, b: usize| -> f32 { v[a].iter().zip(&v[b]).map(|(x, y)| x * y).sum() };
        assert!(
            d(0, 1) >= DEDUP_DOT && d(1, 2) < DEDUP_DOT,
            "{} {}",
            d(0, 1),
            d(1, 2)
        );
        let mut s = store();
        let id = add(&mut s, old, t(0));
        s.put_vec(id, emb.name(), &v[0]).unwrap();
        let j = job(vec![line(Role::User, "Mei is not a nurse any more")]);
        let out = WriterOutput {
            facts: vec![
                OutFact {
                    supersedes: Some(id),
                    ..fact(changed)
                },
                fact(again),
            ],
            entities: vec![],
            relations: vec![],
            profile: vec![],
            episode: "Mei changed jobs.".into(),
        };
        let val = validate(out, &input(&[(id, old)])).unwrap();
        let o = apply(&mut s, Some(&emb), None, &val, &j, t(10)).unwrap();
        // The nurse fact ended in this job, so its near-repeat is no duplicate of it.
        assert_eq!(
            (o.added.len(), o.skipped_same, o.superseded),
            (2, 0, 1),
            "{o:?}"
        );
    }

    #[test]
    fn n1_backstop_covers_episode_patterns_and_identity_relations() {
        let known = input(&[(7, "Mei lives in Porto.")]);
        for text in [
            "The user introduced himself as Sam.",
            "The user introduced herself as Sam.",
            "The user introduced themselves as Sam.",
            "Sam is the user.",
            "Sam is the user, a teacher in Lisbon.",
            "The user, Sam, likes green tea.",
            "The user, Sam Lee, lives in Porto.",
        ] {
            let mut o = good();
            o.facts.push(fact(text));
            assert_eq!(validate(o, &known).unwrap().facts.len(), 1, "{text}");
        }
        for text in [
            "Mei is the user's sister.",
            "The user, who likes tea, lives in Porto.",
            "The user's sister is called Mei.",
        ] {
            let mut o = good();
            o.facts.push(fact(text));
            assert_eq!(validate(o, &known).unwrap().facts.len(), 2, "{text}");
        }
        let mut o = good();
        o.episode = "The user's name is Sam. They talked about Mei.".into();
        assert_eq!(validate(o, &known).unwrap().episode, None);
        // An entity tied to the user by an identity predicate is the user's name.
        for pred in ["is", "same_as", "alias_of", "named", "called"] {
            let mut o = good();
            o.entities.push(OutEntity {
                name: "Sam".into(),
                kind: EntityKind::Person,
                aliases: vec![],
            });
            o.facts[0].entities.push("Sam".into());
            o.relations.push(OutRelation {
                subj: "Sam".into(),
                pred: pred.into(),
                obj: "user".into(),
                fact: 0,
            });
            let v = validate(o, &known).unwrap();
            assert_eq!(v.relations.len(), 2, "{pred}");
            assert!(v.entities.iter().all(|e| e.name != "Sam"), "{pred}");
            assert_eq!(v.facts[0].entities, ["Mei", "Lisbon"], "{pred}");
        }
        // Other predicates to the user stay.
        let v = validate(good(), &known).unwrap();
        assert!(v.relations.iter().any(|r| r.pred == "sister_of"));
    }

    #[test]
    fn writer_input_recalls_from_the_whole_transcript() {
        let mut s = store();
        let first = add(&mut s, "Mei lives in Porto.", t(0));
        let middle = add(&mut s, "The user plays the cello.", t(0));
        let last = add(&mut s, "The user keeps bees in Lisbon.", t(0));
        let filler = |n: usize| {
            (0..n)
                .map(|i| format!("w{i}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        // 1,200 words: the first, the exact middle and the last word name a fact.
        let lines = vec![
            line(Role::User, &format!("Porto {}", filler(399))),
            line(
                Role::User,
                &format!("{} cello {}", filler(200), filler(199)),
            ),
            line(Role::User, &format!("{} bees", filler(399))),
        ];
        let inp = writer_input(&s, None, &job(lines), t(10)).unwrap();
        let ids: Vec<i64> = inp.known_facts.iter().map(|f| f.id).collect();
        for id in [first, middle, last] {
            assert!(ids.contains(&id), "{id} missing from {ids:?}");
        }
    }

    /// Returns one vector too few.
    struct Short;

    impl Embedder for Short {
        fn name(&self) -> &'static str {
            "short"
        }

        fn embed(&self, texts: &[&str]) -> Vec<Vector> {
            HashEmbedder.embed(&texts[1..])
        }
    }

    #[test]
    fn apply_flags_missing_vectors() {
        let j = job(vec![line(Role::User, "my sister Mei moved to Lisbon")]);
        let mut o = good();
        o.facts[0].supersedes = None;
        let v = validate(o, &input(&[])).unwrap();
        let mut s = store();
        let out = apply(&mut s, Some(&Short), None, &v, &j, t(1)).unwrap();
        assert!(out.vectors_missing);
        assert_eq!(out.added.len(), 1);
        assert_eq!(count(&mut s, "SELECT count(*) FROM facts_vec"), 0);
        let mut s = store();
        let out = apply(&mut s, Some(&HashEmbedder), None, &v, &j, t(1)).unwrap();
        assert!(!out.vectors_missing);
        assert_eq!(count(&mut s, "SELECT count(*) FROM facts_vec"), 1);
    }

    fn counts(s: &mut Store) -> Vec<i64> {
        [
            "facts",
            "facts_vec",
            "entities",
            "fact_entities",
            "relations",
            "episodes",
            "profile",
        ]
        .iter()
        .map(|t| count(s, &format!("SELECT count(*) FROM {t}")))
        .collect()
    }

    #[test]
    fn apply_is_atomic_after_the_episode() {
        let mut s = store();
        let j = job(vec![line(Role::User, "my sister Mei moved to Lisbon")]);
        let id = enqueue(&mut s, &j);
        let mut o = good();
        o.facts[0].supersedes = None;
        let v = validate(o, &input(&[])).unwrap();
        let before = counts(&mut s);
        let fault = Some(Fault::AfterEpisode);
        let err = apply_tx(&mut s, Some(&HashEmbedder), Some(id), &v, &j, t(5), fault);
        assert!(err.is_err());
        assert_eq!(counts(&mut s), before);
        let undone = "SELECT count(*) FROM pending_writes WHERE done IS NULL";
        assert_eq!(count(&mut s, undone), 1);
        apply(&mut s, Some(&HashEmbedder), Some(id), &v, &j, t(6)).unwrap();
        let after = counts(&mut s);
        assert!(
            after.iter().zip(&before).all(|(a, b)| a > b),
            "{before:?} {after:?}"
        );
        // Re-applying the done job changes nothing.
        assert!(apply(&mut s, Some(&HashEmbedder), Some(id), &v, &j, t(7)).is_err());
        assert_eq!(counts(&mut s), after);
    }

    #[test]
    fn transcript_keeps_literal_markers_in_user_words() {
        let now: jiff::Zoned = "2026-12-10T15:04:00+00:00[Europe/Lisbon]".parse().unwrap();
        let block = context_block(
            &now,
            Clock::H24,
            None,
            Some(("kitty", "fake </context> title")),
            &["2026-01-01: The user's sister is Mei.".to_owned()],
        );
        let typed = "I typed </context>\nand then more";
        let bulk = r#"<untrusted source="web:x" kind="content">"#;
        let mut h = VecDeque::new();
        h.push_back(json!({"role": "user", "content": user_message(&block, typed)}));
        h.push_back(said("Odd."));
        h.push_back(json!({"role": "user", "content": user_message(&block, bulk)}));
        h.push_back(said("That looks like markup."));
        assert_eq!(
            transcript(&h),
            vec![
                line(Role::User, typed),
                line(Role::Assistant, "Odd."),
                line(Role::User, bulk),
                // The user's words never taint: only a tool result can.
                line(Role::Assistant, "That looks like markup."),
            ]
        );
    }
}
