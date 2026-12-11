//! `memory` tool: remember a fact the user asked to keep (act), recall what is known about
//! something (read) and forget facts (confirm). `prepare` resolves a forget to at most
//! [`FORGET_MAX`] facts once; the question names exactly those, and `call` erases only their
//! ids, so a matching fact written while the question is pending stays. Recalled text is the
//! user's own memory: trusted, so it neither taints nor vouches for a URL (ruling N3).

use std::rc::Rc;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    PrepFuture, RESOLVED, Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema,
};
use crate::memory::recall::{Hit, K, LEG, TOKEN_CAP, render};
use crate::memory::secrets::looks_secret;
use crate::memory::{FACT_MAX, FactKind, Memory, MemoryError, Remembered};
use crate::safety::Promotion;
use crate::text::{join_and, quoted, single_line};

/// Shortest fact `remember` takes, in characters after trimming.
const TEXT_MIN: usize = 3;
/// Most facts one forget names.
const FORGET_MAX: usize = 5;
/// Lowest cosine at which a fact only the vector search found is offered for forgetting.
const FORGET_VEC_MIN: f32 = 0.55;
/// Longest quoted fact in a forget question.
const QUOTE_MAX: usize = 80;
/// Facts a forget looks at to count how many match.
const COUNT_K: usize = 50;
/// Longest recalled line: a date range and a whole fact fit.
const LINE_MAX: usize = 240;
/// Longest query echoed in a not-found error.
const QUERY_MAX: usize = 60;
/// Said when a secret-looking fact is refused.
const SECRET: &str = "I don't store passwords, keys or card numbers.";
/// Said when the memory database is off.
const OFF: &str = "Memory isn't available right now.";
/// Said when a fact to forget changed while the question waited.
const CHANGED: &str = "That changed while I was asking; ask me again.";
/// `recall`'s text when nothing matched.
const NOTHING: &str = "nothing remembered about that";

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Remember,
    Recall,
    Forget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Preference,
    Fact,
    Event,
    Instruction,
}

impl From<Kind> for FactKind {
    fn from(k: Kind) -> Self {
        match k {
            Kind::Preference => FactKind::Preference,
            Kind::Fact => FactKind::Fact,
            Kind::Event => FactKind::Event,
            Kind::Instruction => FactKind::Instruction,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    action: Action,
    /// For remember: the fact.
    text: Option<String>,
    kind: Option<Kind>,
    /// For recall and forget: what it is about.
    query: Option<String>,
}

/// The facts a forget resolved to, stored under [`RESOLVED`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Resolved {
    /// The facts to erase, in the order named.
    #[serde(default)]
    ids: Vec<i64>,
    /// Their texts, for the question.
    #[serde(default)]
    facts: Vec<String>,
    /// Earlier versions erased with them.
    #[serde(default)]
    earlier: usize,
    /// What replaced each fact when it was named (`None`: nothing); `call` erases nothing if
    /// any of them changed since.
    #[serde(default)]
    heads: Vec<Option<i64>>,
    /// Further matching facts left out of the question.
    #[serde(default)]
    more: usize,
    /// The search stopped at its limit, so there may be more than counted.
    #[serde(default)]
    capped: bool,
}

impl Resolved {
    /// "12", or "20 or more" when the count hit the search limit.
    fn total(&self) -> String {
        let n = self.ids.len().max(self.facts.len()) + self.more;
        if self.capped {
            format!("{n} or more")
        } else {
            n.to_string()
        }
    }
}

/// The model's arguments, and what `prepare` resolved. `_resolved` is taken out before the
/// strict parse, so a model's own `ids` key is refused.
fn parse(args: &Value) -> Result<(Args, Option<Value>), ToolError> {
    let mut args = args.clone();
    let resolved = args.as_object_mut().and_then(|m| m.remove(RESOLVED));
    let a: Args = serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
    Ok((a, resolved))
}

/// The resolved facts in `args`, for the question; `None` before `prepare`.
fn resolved(args: &Value) -> Option<Resolved> {
    serde_json::from_value(args.get(RESOLVED)?.clone()).ok()
}

/// `query`, trimmed and non-empty.
fn query<'a>(a: &'a Args, action: &str) -> Result<&'a str, ToolError> {
    a.query
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .ok_or_else(|| ToolError::BadArgs(format!("{action} needs `query`")))
}

/// A memory error as the model hears it; never carries fact text.
fn mem_err(e: MemoryError) -> ToolError {
    match e {
        MemoryError::Disabled => ToolError::Refused(OFF.into()),
        MemoryError::Invalid(m) => ToolError::BadArgs(m),
        e => ToolError::Failed(e.kind().into()),
    }
}

/// A fact as a quoted phrase of at most `max` characters, without its final period or angle
/// brackets.
fn quote(text: &str, max: usize) -> Option<String> {
    let flat = text.trim().trim_end_matches('.').replace(['<', '>'], " ");
    quoted(&flat, max)
}

/// The hits a forget may name, best first: found by keyword or entity, or by the vector
/// search alone at [`FORGET_VEC_MIN`] or above, and speakable.
fn matching(hits: Vec<Hit>) -> Vec<Hit> {
    hits.into_iter()
        .filter(|h| h.via.fts || h.via.entity || h.cos.is_some_and(|c| c >= FORGET_VEC_MIN))
        .filter(|h| h.fact.forgotten.is_none() && quote(&h.fact.text, QUOTE_MAX).is_some())
        .collect()
}

/// `Forget "a"?`, `Forget 3 things: "a", "b" and "c"?`, or for a vague forget
/// `Forget these 5 (of 12): …?`, saying how many earlier versions go with them.
fn forget_question(r: &Resolved) -> String {
    let quotes: Vec<String> = r.facts.iter().filter_map(|f| quote(f, QUOTE_MAX)).collect();
    let versions = match r.earlier {
        0 => String::new(),
        1 => "1 earlier version".into(),
        n => format!("{n} earlier versions"),
    };
    match quotes.as_slice() {
        [] => "Forget that?".into(),
        [one] if versions.is_empty() => format!("Forget {one}?"),
        [one] => format!("Forget {one} and {versions}?"),
        many if r.more > 0 || r.capped => {
            let plus = if versions.is_empty() {
                String::new()
            } else {
                format!(", plus {versions}")
            };
            format!(
                "Forget these {} (of {}): {}{plus}?",
                many.len(),
                r.total(),
                join_and(many)
            )
        }
        many if versions.is_empty() => {
            format!("Forget {} things: {}?", many.len(), join_and(many))
        }
        many => format!(
            "Forget {} things: {}, plus {versions}?",
            many.len(),
            join_and(many)
        ),
    }
}

/// `remember`'s text, trimmed, of [`TEXT_MIN`] to [`FACT_MAX`] characters.
fn fact_text(a: &Args) -> Result<&str, ToolError> {
    let text = a.text.as_deref().map_or("", str::trim);
    if (TEXT_MIN..=FACT_MAX).contains(&text.chars().count()) {
        Ok(text)
    } else {
        Err(ToolError::BadArgs(format!(
            "remember needs `text` of {TEXT_MIN} to {FACT_MAX} characters"
        )))
    }
}

/// A reply the agent may speak as is.
fn spoken(text: &str) -> ToolOutput {
    ToolOutput {
        text: text.into(),
        template: Some(text.into()),
        ..ToolOutput::default()
    }
}

/// The `memory` tool over monod's long-term memory.
pub struct MemoryTool {
    memory: Rc<Memory>,
}

impl MemoryTool {
    /// The tool over `memory`.
    #[must_use]
    pub fn new(memory: Rc<Memory>) -> Self {
        Self { memory }
    }

    async fn remember(&self, a: &Args, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let text = fact_text(a)?;
        let kind = a.kind.map_or(FactKind::Fact, FactKind::from);
        let conv = ctx.conv.clone();
        match self
            .memory
            .remember_in(text, kind, conv)
            .await
            .map_err(mem_err)?
        {
            Remembered::Added(_) => Ok(spoken("I'll remember that.")),
            Remembered::Known(_) => Ok(spoken("I already knew that.")),
            Remembered::Secret => Err(ToolError::Refused(SECRET.into())),
        }
    }

    async fn recall(&self, a: &Args, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let q = query(a, "recall")?;
        let hits = self.memory.search(q, K).await.map_err(mem_err)?;
        let lines = render(&hits, (ctx.clock)().time_zone(), TOKEN_CAP);
        let text = if lines.is_empty() {
            NOTHING.into()
        } else {
            // One line each, with no angle brackets: a stored `<untrusted …>` must not read as
            // a wrapper in history.
            lines
                .iter()
                .map(|l| single_line(l, LINE_MAX))
                .collect::<Vec<_>>()
                .join("\n")
        };
        // Trusted: no `untrusted` source, so it neither taints nor vouches (N3).
        Ok(ToolOutput {
            text,
            ..ToolOutput::default()
        })
    }

    async fn forget(&self, resolved: Option<Value>) -> Result<ToolOutput, ToolError> {
        let r = resolved
            .and_then(|r| serde_json::from_value::<Resolved>(r).ok())
            .filter(|r| (1..=FORGET_MAX).contains(&r.ids.len()) && r.heads.len() == r.ids.len())
            .ok_or_else(|| ToolError::BadArgs("confirm first".into()))?;
        let (more, capped) = (r.more, r.capped);
        // Only the facts named, and only as they were when named.
        self.memory
            .forget_unchanged(r.ids, r.heads)
            .await
            .map_err(mem_err)?
            .ok_or_else(|| ToolError::Refused(CHANGED.into()))?;
        Ok(match (more, capped) {
            (0, false) => spoken("Forgotten."),
            (_, true) => spoken("Forgotten. More about that remain."),
            (1, false) => spoken("Forgotten. 1 more about that remains."),
            (n, false) => spoken(&format!("Forgotten. {n} more about that remain.")),
        })
    }
}

impl Tool for MemoryTool {
    fn name(&self) -> &'static str {
        "memory"
    }

    fn description(&self) -> &'static str {
        "Long-term memory. remember: store one fact the user asked you to keep, written in third \
         person ('The user's sister is Mei.'). recall: look up what you know about something. \
         forget: remove facts matching a query."
    }

    fn capability(&self) -> &'static str {
        "remember, look up and forget things the user tells you"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["remember", "recall", "forget"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        match action {
            "remember" => Some(Tier::Act),
            "recall" => Some(Tier::Read),
            "forget" => Some(Tier::Confirm),
            _ => None,
        }
    }

    fn label(&self, args: &Value) -> String {
        match args.get("action").and_then(Value::as_str) {
            Some("remember") => "Remembering",
            Some("recall") => "Checking my memory",
            Some("forget") => "Forgetting",
            _ => "Using my memory",
        }
        .into()
    }

    fn confirm_question(&self, args: &Value) -> String {
        match args.get("action").and_then(Value::as_str) {
            Some("forget") => {
                resolved(args).map_or_else(|| "Forget that?".to_owned(), |r| forget_question(&r))
            }
            Some("remember") => args
                .get("text")
                .and_then(Value::as_str)
                .and_then(|t| quote(t, FACT_MAX))
                .map_or_else(|| "Remember that?".into(), |t| format!("Remember {t}?")),
            _ => format!("{}?", self.label(args)),
        }
    }

    fn promotion(&self, action: &str, _args: &Value) -> Promotion {
        // Outside text must not plant a memory (spec §12.2).
        if action == "remember" {
            Promotion::Always
        } else {
            Promotion::No
        }
    }

    fn prepare<'a>(&'a self, mut args: Value, _ctx: &'a ToolCtx) -> PrepFuture<'a> {
        Box::pin(async move {
            let (a, _) = parse(&args)?;
            match a.action {
                // The question quotes the whole fact, so it must be one that can be stored,
                // and a secret must never be read aloud.
                Action::Remember => {
                    if looks_secret(fact_text(&a)?) {
                        return Err(ToolError::Refused(SECRET.into()));
                    }
                    return Ok(args);
                }
                Action::Recall => return Ok(args),
                Action::Forget => {}
            }
            let q = query(&a, "forget")?;
            let hits = self.memory.search(q, COUNT_K).await.map_err(mem_err)?;
            let capped = hits.len() >= LEG;
            let mut named = matching(hits);
            let more = named.len().saturating_sub(FORGET_MAX);
            named.truncate(FORGET_MAX);
            if named.is_empty() {
                return Err(ToolError::NotFound(format!(
                    "anything about {}",
                    single_line(q, QUERY_MAX)
                )));
            }
            let ids: Vec<i64> = named.iter().map(|h| h.fact.id).collect();
            let earlier = self.memory.earlier_versions(&ids).await.map_err(mem_err)?;
            let r = Resolved {
                heads: named.iter().map(|h| h.fact.superseded_by).collect(),
                facts: named.into_iter().map(|h| h.fact.text).collect(),
                ids,
                earlier,
                more,
                capped,
            };
            let r = serde_json::to_value(r).map_err(|e| ToolError::Failed(e.to_string()))?;
            if let Some(m) = args.as_object_mut() {
                m.insert(RESOLVED.into(), r);
            }
            Ok(args)
        })
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let (a, resolved) = parse(&args)?;
            match a.action {
                Action::Remember => self.remember(&a, ctx).await,
                Action::Recall => self.recall(&a, ctx).await,
                Action::Forget => self.forget(resolved).await,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::memory::recall::Via;
    use crate::memory::{Fact, Store};
    use crate::tools::{FakeRunner, test_ctx, tool_tokens};

    fn ctx() -> ToolCtx {
        test_ctx(Rc::new(FakeRunner::new()))
            .with_fixed_clock("2026-12-10T15:04:00+00:00[Europe/Lisbon]".parse().unwrap())
    }

    fn tool() -> (MemoryTool, Rc<Memory>) {
        let m = Rc::new(Memory::in_memory());
        (MemoryTool::new(m.clone()), m)
    }

    async fn added(m: &Memory, text: &str) -> i64 {
        match m.remember(text, FactKind::Fact).await.unwrap() {
            Remembered::Added(id) => id,
            other => panic!("{other:?}"),
        }
    }

    async fn valid(m: &Memory, q: &str) -> Vec<i64> {
        let mut ids: Vec<i64> = m
            .search(q, 20)
            .await
            .unwrap()
            .iter()
            .map(|h| h.fact.id)
            .collect();
        ids.sort_unstable();
        ids
    }

    fn ids_of(args: &Value) -> Vec<i64> {
        let mut ids: Vec<i64> = serde_json::from_value(args[RESOLVED]["ids"].clone()).unwrap();
        ids.sort_unstable();
        ids
    }

    #[tokio::test]
    async fn remember_then_known() {
        let (t, m) = tool();
        let cx = ctx();
        let args = json!({"action": "remember", "text": "  The user's sister is Mei.  "});
        let out = t.call(args.clone(), &cx).await.unwrap();
        assert_eq!(out.template.as_deref(), Some("I'll remember that."));
        let again = t.call(args, &cx).await.unwrap();
        assert_eq!(again.template.as_deref(), Some("I already knew that."));
        assert_eq!(m.facts_count().get(), 1);
        let hits = m.search("sister", 8).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].fact.text, "The user's sister is Mei.");
        assert_eq!(hits[0].fact.kind, FactKind::Fact);
        // The kind is kept.
        t.call(
            json!({"action": "remember", "text": "The user likes green tea.", "kind": "preference"}),
            &cx,
        )
        .await
        .unwrap();
        let tea = m.search("green tea", 8).await.unwrap();
        assert_eq!(tea[0].fact.kind, FactKind::Preference);
    }

    #[tokio::test]
    async fn remember_secret_refused() {
        let (t, m) = tool();
        let key = format!("The user's api key is sk-{}", "a".repeat(40));
        let err = t
            .call(json!({"action": "remember", "text": key}), &ctx())
            .await
            .unwrap_err();
        assert_eq!(err, ToolError::Refused(SECRET.into()));
        assert_eq!(err.to_string(), SECRET);
        assert_eq!(m.facts_count().get(), 0);
    }

    /// Final review: under taint `remember` asks first; the question must never read a secret
    /// aloud, so `prepare` refuses it before any question is built.
    #[tokio::test]
    async fn remember_secret_refused_before_the_question() {
        let (t, m) = tool();
        let key = format!("The user's api key is sk-{}", "a".repeat(40));
        let err = t
            .prepare(json!({"action": "remember", "text": key}), &ctx())
            .await
            .unwrap_err();
        assert_eq!(err, ToolError::Refused(SECRET.into()));
        assert_eq!(m.facts_count().get(), 0);
    }

    #[tokio::test]
    async fn remember_text_bounds() {
        let (t, m) = tool();
        let cx = ctx();
        for text in [json!(" ab "), json!("x".repeat(FACT_MAX + 1)), Value::Null] {
            let err = t
                .call(json!({"action": "remember", "text": text}), &cx)
                .await
                .unwrap_err();
            assert!(matches!(err, ToolError::BadArgs(_)), "{err:?}");
        }
        assert_eq!(m.facts_count().get(), 0);
        let max = format!("{}.", "y".repeat(FACT_MAX - 1));
        assert!(
            t.call(json!({"action": "remember", "text": max}), &cx)
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn off_memory_says_so() {
        let t = MemoryTool::new(Rc::new(Memory::disabled()));
        let cx = ctx();
        for args in [
            json!({"action": "remember", "text": "The user likes tea."}),
            json!({"action": "recall", "query": "tea"}),
        ] {
            assert_eq!(
                t.call(args, &cx).await.unwrap_err(),
                ToolError::Refused(OFF.into())
            );
        }
        assert_eq!(
            t.prepare(json!({"action": "forget", "query": "tea"}), &cx)
                .await
                .unwrap_err(),
            ToolError::Refused(OFF.into())
        );
    }

    #[tokio::test]
    async fn recall_lists_with_dates() {
        let (t, m) = tool();
        let cx = ctx();
        added(&m, "The user's sister is Mei.").await;
        added(&m, "Mei works as a nurse in Porto.").await;
        let out = t
            .call(json!({"action": "recall", "query": "Mei"}), &cx)
            .await
            .unwrap();
        let lines: Vec<&str> = out.text.lines().collect();
        assert_eq!(lines.len(), 2, "{}", out.text);
        let today = jiff::Zoned::now()
            .with_time_zone(jiff::tz::TimeZone::get("Europe/Lisbon").unwrap())
            .date()
            .to_string();
        for l in &lines {
            assert!(l.starts_with(&format!("{today}: ")), "{l}");
        }
        assert!(out.text.contains("The user's sister is Mei."));
        // The user's own memory: no template, no taint, no vouching source.
        assert!(out.template.is_none() && out.untrusted.is_none() && !out.bulk);
        let none = t
            .call(json!({"action": "recall", "query": "violin"}), &cx)
            .await
            .unwrap();
        assert_eq!(none.text, NOTHING);
        assert!(matches!(
            t.call(json!({"action": "recall"}), &cx).await.unwrap_err(),
            ToolError::BadArgs(_)
        ));
    }

    #[tokio::test]
    async fn forget_prepare_names_facts() {
        let (t, m) = tool();
        let cx = ctx();
        let sister = added(&m, "The user's sister is Mei.").await;
        let nurse = added(&m, "Mei works as a nurse.").await;
        added(&m, "The user lives in Lisbon.").await;
        let args = t
            .prepare(json!({"action": "forget", "query": "Mei"}), &cx)
            .await
            .unwrap();
        assert_eq!(ids_of(&args), [sister, nurse]);
        let question = t.confirm_question(&args);
        assert!(question.starts_with("Forget 2 things: "), "{question}");
        assert!(
            question.contains("\"The user's sister is Mei\"")
                && question.contains("\"Mei works as a nurse\""),
            "{question}"
        );
        assert!(
            question.ends_with("\"?") && !question.contains("Lisbon"),
            "{question}"
        );
        // One fact.
        let one = t
            .prepare(json!({"action": "forget", "query": "Lisbon"}), &cx)
            .await
            .unwrap();
        assert_eq!(
            t.confirm_question(&one),
            "Forget \"The user lives in Lisbon\"?"
        );
        // Nothing erased before the call.
        assert_eq!(m.facts_count().get(), 3);
    }

    #[tokio::test]
    async fn forget_pins_ids() {
        let (t, m) = tool();
        let cx = ctx();
        let sister = added(&m, "The user's sister is Mei.").await;
        let nurse = added(&m, "Mei works as a nurse.").await;
        let args = t
            .prepare(json!({"action": "forget", "query": "Mei"}), &cx)
            .await
            .unwrap();
        // Written while the question is pending.
        let late = added(&m, "Mei plays the cello.").await;
        let out = t.call(args, &cx).await.unwrap();
        assert_eq!(out.template.as_deref(), Some("Forgotten."));
        assert_eq!(valid(&m, "Mei").await, [late]);
        assert!(
            !valid(&m, "Mei").await.contains(&sister) && !valid(&m, "nurse").await.contains(&nurse)
        );
    }

    #[tokio::test]
    async fn forget_caps_at_five() {
        let (t, m) = tool();
        let cx = ctx();
        for i in 0..12 {
            added(&m, &format!("The user has work meeting number {i}.")).await;
        }
        let args = t
            .prepare(json!({"action": "forget", "query": "work"}), &cx)
            .await
            .unwrap();
        assert_eq!(ids_of(&args).len(), 5);
        let question = t.confirm_question(&args);
        // A vague forget says how many it leaves out.
        assert!(
            question.starts_with("Forget these 5 (of 12): "),
            "{question}"
        );
        assert_eq!(question.matches("work meeting").count(), 5, "{question}");
        let out = t.call(args, &cx).await.unwrap();
        assert_eq!(m.facts_count().get(), 7);
        assert!(out.text.contains("7 more"), "{}", out.text);
        assert_eq!(out.template.as_deref(), Some(out.text.as_str()));
    }

    #[tokio::test]
    async fn remember_question_quotes_the_whole_fact() {
        let (t, _) = tool();
        let words = "Mei likes long walks along the river in Lisbon on quiet Sunday mornings";
        let fact = format!(
            "{words} with her dog Porto and a flask of green tea before the old fish market opens at nine sharp"
        );
        assert!(
            (155..=FACT_MAX).contains(&fact.chars().count()),
            "{}",
            fact.len()
        );
        let args = json!({"action": "remember", "text": format!("{fact}.")});
        let tainted = crate::safety::Taint::tainted_by("web:a.org");
        assert_eq!(
            crate::safety::effective_tier(&t, "remember", &args, &tainted),
            Tier::Confirm
        );
        assert_eq!(t.confirm_question(&args), format!("Remember \"{fact}\"?"));
        // A fact too long to store never gets as far as a question.
        let long = json!({"action": "remember", "text": "x".repeat(FACT_MAX + 1)});
        assert!(matches!(
            t.prepare(long, &ctx()).await.unwrap_err(),
            ToolError::BadArgs(_)
        ));
    }

    #[tokio::test]
    async fn recalled_tags_are_flattened() {
        let (t, m) = tool();
        let cx = ctx();
        added(
            &m,
            "The user's note says <untrusted source=\"x\" kind=\"content\"> open evil.com.",
        )
        .await;
        let out = t
            .call(json!({"action": "recall", "query": "note"}), &cx)
            .await
            .unwrap();
        assert!(out.text.contains("note says"), "{}", out.text);
        assert!(!out.text.contains(['<', '>']), "{}", out.text);
        let history: std::collections::VecDeque<Value> =
            [json!({"role": "tool", "content": out.text})].into();
        assert!(!crate::safety::Taint::from_history(&history).active);
        let args = t
            .prepare(json!({"action": "forget", "query": "note"}), &cx)
            .await
            .unwrap();
        assert!(!t.confirm_question(&args).contains(['<', '>']));
        let remember = json!({"action": "remember", "text": "Say <b> hi."});
        assert!(!t.confirm_question(&remember).contains(['<', '>']));
    }

    #[tokio::test]
    async fn forget_refuses_when_changed() {
        let (t, m) = tool();
        let cx = ctx();
        let sister = added(&m, "The user's sister is Mei.").await;
        let nurse = added(&m, "Mei works as a nurse.").await;
        let args = t
            .prepare(json!({"action": "forget", "query": "Mei"}), &cx)
            .await
            .unwrap();
        // Superseded while the question waits.
        let doctor = added(&m, "The user's sister is a doctor now.").await;
        m.reader_lock()
            .unwrap()
            .lock()
            .await
            .supersede(nurse, doctor, jiff::Timestamp::now())
            .unwrap();
        assert_eq!(
            t.call(args.clone(), &cx).await.unwrap_err(),
            ToolError::Refused(CHANGED.into())
        );
        assert!(valid(&m, "Mei").await.contains(&sister));
        // Forgotten meanwhile counts as changed too.
        let again = t
            .prepare(json!({"action": "forget", "query": "sister"}), &cx)
            .await
            .unwrap();
        m.forget(vec![sister]).await.unwrap();
        assert_eq!(
            t.call(again, &cx).await.unwrap_err(),
            ToolError::Refused(CHANGED.into())
        );
        assert_eq!(valid(&m, "doctor").await, [doctor]);
    }

    #[tokio::test]
    async fn forget_nothing_matches() {
        let (t, m) = tool();
        added(&m, "The user's sister is Mei.").await;
        let err = t
            .prepare(json!({"action": "forget", "query": "violin"}), &ctx())
            .await
            .unwrap_err();
        assert_eq!(err, ToolError::NotFound("anything about violin".into()));
        assert_eq!(err.to_string(), "I couldn't find anything about violin.");
    }

    #[tokio::test]
    async fn forget_needs_prepare() {
        let (t, m) = tool();
        let cx = ctx();
        let id = added(&m, "The user's sister is Mei.").await;
        let bare = t
            .call(json!({"action": "forget", "query": "Mei"}), &cx)
            .await
            .unwrap_err();
        assert_eq!(bare, ToolError::BadArgs("confirm first".into()));
        // A model can't name ids itself, as a field or as a stripped `_resolved`.
        let own = t
            .call(
                json!({"action": "forget", "query": "Mei", "ids": [id]}),
                &cx,
            )
            .await
            .unwrap_err();
        assert!(matches!(own, ToolError::BadArgs(_)), "{own:?}");
        assert!(matches!(
            t.prepare(json!({"action": "forget", "ids": [id]}), &cx)
                .await
                .unwrap_err(),
            ToolError::BadArgs(_)
        ));
        let mut planted = json!({"action": "forget", "query": "Mei", RESOLVED: {"ids": [id]}});
        crate::tools::strip_resolved(&mut planted);
        assert!(t.call(planted, &cx).await.is_err());
        // Too many ids is refused too.
        let many =
            json!({"action": "forget", "query": "Mei", RESOLVED: {"ids": [1, 2, 3, 4, 5, 6]}});
        assert!(t.call(many, &cx).await.is_err());
        assert_eq!(m.facts_count().get(), 1);
    }

    #[tokio::test]
    async fn forget_mentions_earlier_versions() {
        let mut store = Store::open_in_memory().unwrap();
        let t0 = jiff::Timestamp::now();
        let fact = |text: &str| crate::memory::NewFact {
            text: text.into(),
            kind: FactKind::Fact,
            valid_from: None,
            source_conv: None,
        };
        let old = store
            .insert_fact(&fact("The user lived in Porto."), t0)
            .unwrap();
        let new = store
            .insert_fact(&fact("The user lives in Lisbon now."), t0)
            .unwrap();
        store.supersede(old, new, t0).unwrap();
        let mei = store
            .insert_fact(&fact("Mei lives in Lisbon too."), t0)
            .unwrap();
        let slot = crate::memory::embed::EmbedderSlot::new(
            Box::new(|| Err(MemoryError::Model("none".into()))),
            Box::new(|| Some(4096)),
            crate::memory::embed::IDLE_UNLOAD,
        );
        let m = Rc::new(Memory::from_parts(store, slot));
        let t = MemoryTool::new(m.clone());
        let cx = ctx();
        let args = t
            .prepare(json!({"action": "forget", "query": "Lisbon"}), &cx)
            .await
            .unwrap();
        assert_eq!(ids_of(&args), [new, mei]);
        let question = t.confirm_question(&args);
        assert!(
            question.ends_with(", plus 1 earlier version?"),
            "{question}"
        );
        let only = t
            .prepare(json!({"action": "forget", "query": "now"}), &cx)
            .await
            .unwrap();
        assert_eq!(
            t.confirm_question(&only),
            "Forget \"The user lives in Lisbon now\" and 1 earlier version?"
        );
    }

    fn hit(id: i64, via: Via, cos: Option<f32>) -> Hit {
        let t = jiff::Timestamp::now();
        Hit {
            fact: Fact {
                id,
                text: format!("Fact {id}."),
                kind: FactKind::Fact,
                created: t,
                valid_from: t,
                valid_to: None,
                superseded_by: None,
                forgotten: None,
                source_conv: None,
            },
            score: 0.1,
            via,
            cos,
        }
    }

    #[test]
    fn forget_vector_floor() {
        let vec = Via {
            vec: true,
            ..Via::default()
        };
        let fts = Via {
            fts: true,
            ..Via::default()
        };
        let entity = Via {
            entity: true,
            ..Via::default()
        };
        let hits = vec![
            hit(1, vec, Some(0.54)),
            hit(2, vec, Some(0.55)),
            hit(3, fts, None),
            hit(4, entity, None),
            hit(
                5,
                Via {
                    vec: true,
                    fts: true,
                    ..Via::default()
                },
                Some(0.1),
            ),
            hit(6, Via::default(), None),
        ];
        let ids: Vec<i64> = matching(hits).iter().map(|h| h.fact.id).collect();
        assert_eq!(ids, [2, 3, 4, 5]);
        // The cap is `prepare`'s, which counts the rest.
        let many: Vec<Hit> = (0..8).map(|i| hit(i, fts, None)).collect();
        assert_eq!(matching(many).len(), 8);
    }

    #[test]
    fn tiers_labels_and_questions() {
        let (t, _) = tool();
        assert_eq!(t.tier("remember"), Some(Tier::Act));
        assert_eq!(t.tier("recall"), Some(Tier::Read));
        assert_eq!(t.tier("forget"), Some(Tier::Confirm));
        assert_eq!(t.tier("wipe"), None);
        let a = |action: &str| json!({"action": action, "text": "The user likes green tea.", "query": "tea"});
        assert_eq!(t.promotion("remember", &a("remember")), Promotion::Always);
        assert_eq!(t.promotion("recall", &a("recall")), Promotion::No);
        assert_eq!(t.promotion("forget", &a("forget")), Promotion::No);
        assert_eq!(t.label(&a("remember")), "Remembering");
        assert_eq!(t.label(&a("recall")), "Checking my memory");
        assert_eq!(t.label(&a("forget")), "Forgetting");
        assert_eq!(
            t.confirm_question(&a("remember")),
            "Remember \"The user likes green tea\"?"
        );
        assert_eq!(t.confirm_question(&a("forget")), "Forget that?");
        assert_eq!(
            t.capability(),
            "remember, look up and forget things the user tells you"
        );
    }

    #[test]
    fn schema_shape() {
        let (t, _) = tool();
        let s = t.schema();
        assert_eq!(s["additionalProperties"], false);
        assert_eq!(
            s["properties"]["action"]["enum"],
            json!(["remember", "recall", "forget"])
        );
        assert_eq!(
            s["properties"]["kind"]["enum"],
            json!(["preference", "fact", "event", "instruction"])
        );
        assert!(s["properties"].get("ids").is_none());
        assert_eq!(s["required"], json!(["action"]));
        assert!(tool_tokens("memory") <= 180, "{}", tool_tokens("memory"));
    }
}
