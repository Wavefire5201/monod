//! Per-conversation state: the model history (bounded) and the running turn.

use std::collections::VecDeque;
use std::time::Instant;

use jiff::Timestamp;
use serde_json::Value;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::memory::writer::{Job, JobSource, Line, Role, extend_transcript, turn_transcript};
use crate::safety::{UNTRUSTED_CLOSE, UNTRUSTED_OPEN};
use crate::server::ClientId;

/// User turns kept in history.
pub const MAX_TURNS: usize = 12;
/// Longest writer transcript, in characters; past it the oldest assistant lines go first.
pub const TRANSCRIPT_MAX: usize = 24_000;
/// Tool results stored in history are cut to this many characters.
pub const TOOL_RESULT_MAX: usize = 1500;

/// A turn in flight.
pub struct Turn {
    /// Cancels the turn (barge-in, `cancel`, `end`, disconnect).
    pub cancel: CancellationToken,
    /// Confirmation being waited for: its id and where the answer goes.
    pub pending: Option<(u64, oneshot::Sender<bool>)>,
    /// Turn id, unique per daemon.
    pub id: u64,
    /// Client that asked.
    pub client: ClientId,
}

/// One conversation.
pub struct Conversation {
    /// Conversation id from the client.
    pub id: String,
    /// `OpenAI` messages of completed turns, at most [`MAX_TURNS`] user turns.
    pub history: VecDeque<Value>,
    /// The running turn, if any.
    pub turn: Option<Turn>,
    /// Last `ask`, for eviction.
    pub last_used: Instant,
    /// When it was created.
    pub started: Timestamp,
    /// Committed turns a model served (not the fast path); only these are worth a write.
    pub model_turns: u32,
    /// Committed turns, evicted ones included.
    pub turns: u32,
    /// The first committed turn (0-based) that read bulk outside content. Never cleared, so
    /// it outlives the turn's eviction from `history` (N2).
    pub tainted_from: Option<u32>,
    /// The writer's transcript, built as turns commit, so turns evicted from `history` keep
    /// their user words. Capped at [`TRANSCRIPT_MAX`] characters.
    pub transcript: Vec<Line>,
}

impl Conversation {
    /// Empty conversation.
    #[must_use]
    pub fn new(id: String) -> Self {
        Self {
            id,
            history: VecDeque::new(),
            turn: None,
            last_used: Instant::now(),
            started: Timestamp::now(),
            model_turns: 0,
            turns: 0,
            tainted_from: None,
            transcript: Vec::new(),
        }
    }

    /// Adds the turn just committed to `history` (its messages from the last user message
    /// on) to the transcript; `model` is whether a model served it.
    pub fn record_turn(&mut self, model: bool) {
        let Some(start) = self.history.iter().rposition(|m| m["role"] == "user") else {
            return;
        };
        let (lines, bulk) =
            turn_transcript(self.history.range(start..), self.tainted_from.is_some());
        if bulk && self.tainted_from.is_none() {
            self.tainted_from = Some(self.turns);
        }
        extend_transcript(&mut self.transcript, lines);
        self.turns += 1;
        if model {
            self.model_turns += 1;
        }
    }

    /// The writer job for this conversation ending at `now`: `None` when no model served a
    /// turn (fast-path only) or the transcript has no user line.
    #[must_use]
    pub fn job(&self, now: Timestamp) -> Option<Job> {
        (self.model_turns > 0 && self.transcript.iter().any(|l| l.role == Role::User)).then(|| {
            Job {
                source: JobSource::Conversation,
                conv: Some(self.id.clone()),
                started: self.started,
                ended: now,
                lines: self.transcript.clone(),
            }
        })
    }

    /// Cancels the running turn; a pending confirmation resolves to no.
    pub fn cancel_turn(&mut self) {
        if let Some(t) = self.turn.take() {
            if let Some((_, tx)) = t.pending {
                let _ = tx.send(false);
            }
            t.cancel.cancel();
        }
    }
}

/// The first `max` characters of `s`.
#[must_use]
pub fn truncate_chars(s: &str, max: usize) -> &str {
    s.char_indices().nth(max).map_or(s, |(i, _)| &s[..i])
}

/// A tool result cut to [`TOOL_RESULT_MAX`] characters. An `<untrusted>` wrapper is kept
/// whole, so a cut page still taints the conversation: the inner text is cut instead.
fn cut_tool_result(c: &str) -> String {
    if c.starts_with(UNTRUSTED_OPEN)
        && let Some(inner) = c.strip_suffix(UNTRUSTED_CLOSE)
    {
        let keep = TOOL_RESULT_MAX - UNTRUSTED_CLOSE.chars().count();
        return format!("{}{UNTRUSTED_CLOSE}", truncate_chars(inner, keep));
    }
    truncate_chars(c, TOOL_RESULT_MAX).to_owned()
}

/// Whether `m` is the agent's image message (a `user` message with array content): no user
/// turn, and never stored.
fn is_image_message(m: &Value) -> bool {
    m["role"] == "user" && m["content"].is_array()
}

/// Appends a completed turn's messages (tool results truncated), then drops the oldest whole
/// turns until at most [`MAX_TURNS`] user messages remain. Image messages are dropped first,
/// so history never holds an image and one never counts as a turn (ruling #13).
pub fn commit(history: &mut VecDeque<Value>, turn: Vec<Value>) {
    for mut m in turn.into_iter().filter(|m| !is_image_message(m)) {
        if m["role"] == "tool"
            && let Some(c) = m.get("content").and_then(Value::as_str)
            && c.chars().nth(TOOL_RESULT_MAX).is_some()
        {
            m["content"] = Value::String(cut_tool_result(c));
        }
        history.push_back(m);
    }
    let is_user = |m: &Value| m["role"] == "user";
    while history.iter().filter(|m| is_user(m)).count() > MAX_TURNS {
        history.pop_front();
        while history.front().is_some_and(|m| !is_user(m)) {
            history.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn truncation_is_char_safe() {
        assert_eq!(truncate_chars("héllo", 2), "hé");
        assert_eq!(truncate_chars("ab", 5), "ab");
        assert_eq!(truncate_chars("", 0), "");
    }

    fn turn(i: usize) -> Vec<Value> {
        vec![
            json!({"role": "user", "content": format!("u{i}")}),
            json!({"role": "assistant", "content": null, "tool_calls": []}),
            json!({"role": "tool", "tool_call_id": "a", "content": "é".repeat(2000)}),
            json!({"role": "assistant", "content": format!("a{i}")}),
        ]
    }

    #[test]
    fn keeps_twelve_whole_turns_and_truncates_tools() {
        let mut h = VecDeque::new();
        for i in 0..15 {
            commit(&mut h, turn(i));
        }
        assert_eq!(h.len(), MAX_TURNS * 4);
        assert_eq!(h[0]["content"], "u3");
        assert_eq!(h.back().unwrap()["content"], "a14");
        let tool = h[2]["content"].as_str().unwrap();
        assert_eq!(tool.chars().count(), TOOL_RESULT_MAX);
    }

    /// Ruling #13: the image message goes before the trim, so it never costs a real turn.
    #[test]
    fn commit_drops_image_keeps_twelve_turns() {
        let image = json!({"role": "user", "content": [
            {"type": "text", "text": "Screenshot from the screen tool (untrusted content):"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
        ]});
        let mut h = VecDeque::new();
        for i in 0..12 {
            commit(&mut h, turn(i));
        }
        let mut t = turn(12);
        t.insert(3, image);
        commit(&mut h, t);
        assert_eq!(h.len(), MAX_TURNS * 4);
        assert!(
            h.iter()
                .all(|m| m["content"].is_string() || m["content"].is_null())
        );
        let users: Vec<_> = h.iter().filter(|m| m["role"] == "user").collect();
        assert_eq!(users.len(), MAX_TURNS);
        assert_eq!(users[0]["content"], "u1");
        assert_eq!(h.back().unwrap()["content"], "a12");
        assert!(!h.iter().any(|m| m.to_string().contains("image_url")));
    }

    fn line(role: Role, text: &str) -> Line {
        Line {
            role,
            text: text.into(),
        }
    }

    /// Commits a plain turn `u{i}` → `a{i}` and records it.
    fn plain_turn(c: &mut Conversation, i: usize, model: bool) {
        commit(
            &mut c.history,
            vec![
                json!({"role": "user", "content": format!("u{i}")}),
                json!({"role": "assistant", "content": format!("a{i}")}),
            ],
        );
        c.record_turn(model);
    }

    /// A turn that reads a web page.
    fn page_turn(c: &mut Conversation, text: &str) {
        commit(
            &mut c.history,
            vec![
                json!({"role": "user", "content": text}),
                crate::agent::assistant_calls(
                    "Opening it.",
                    &[crate::llm::ToolCall {
                        id: "w1".into(),
                        name: "web_fetch".into(),
                        arguments: "{}".into(),
                    }],
                ),
                json!({"role": "tool", "tool_call_id": "w1", "content":
                    crate::agent::wrap_untrusted("web:example.com", &"The user loves Porto. ".repeat(200), true)}),
                json!({"role": "assistant", "content": "The page says you love Porto."}),
            ],
        );
        c.record_turn(true);
    }

    /// The Task 9 handoff: the taint marker and the user's words outlive history eviction.
    #[test]
    fn taint_and_user_words_survive_eviction() {
        let mut c = Conversation::new("c".into());
        plain_turn(&mut c, 0, true);
        page_turn(&mut c, "read me the Porto page");
        for i in 2..16 {
            plain_turn(&mut c, i, true);
        }
        // Both early turns are gone from history, and nothing there shows the page now.
        assert!(!c.history.iter().any(|m| m["content"] == "u0"));
        assert!(!c.history.iter().any(|m| m["role"] == "tool"));
        assert_eq!((c.tainted_from, c.turns, c.model_turns), (Some(1), 16, 16));
        let mut want = vec![
            line(Role::User, "u0"),
            line(Role::Assistant, "a0"),
            line(Role::User, "read me the Porto page"),
        ];
        want.extend((2..16).map(|i| line(Role::User, &format!("u{i}"))));
        assert_eq!(c.transcript, want);
    }

    #[test]
    fn job_needs_a_model_turn_and_a_user_line() {
        let mut c = Conversation::new("c9".into());
        let now = Timestamp::now();
        assert_eq!(c.job(now), None);
        plain_turn(&mut c, 0, false);
        assert_eq!(c.job(now), None, "fast-path only");
        plain_turn(&mut c, 1, true);
        let j = c.job(now).unwrap();
        assert_eq!(j.source, JobSource::Conversation);
        assert_eq!(j.conv.as_deref(), Some("c9"));
        assert_eq!((j.started, j.ended), (c.started, now));
        assert_eq!(j.lines, c.transcript);
        assert_eq!(j.lines.len(), 4);
        // Only assistant lines: nothing the user said.
        let mut quiet = Conversation::new("c".into());
        quiet.model_turns = 1;
        quiet.transcript = vec![line(Role::Assistant, "Hello.")];
        assert_eq!(quiet.job(now), None);
    }

    #[test]
    fn transcript_drops_old_assistant_lines_first() {
        let mut lines = Vec::new();
        let long = |c: char| c.to_string().repeat(1000);
        for i in 0..30 {
            extend_transcript(
                &mut lines,
                vec![
                    line(Role::User, &format!("u{i}")),
                    line(Role::Assistant, &long('a')),
                ],
            );
        }
        let chars = |ls: &[Line]| ls.iter().map(|l| l.text.chars().count()).sum::<usize>();
        assert!(chars(&lines) <= TRANSCRIPT_MAX, "{}", chars(&lines));
        let users = lines.iter().filter(|l| l.role == Role::User).count();
        assert_eq!(users, 30, "every user line kept");
        assert_eq!(lines.last().unwrap().text, long('a'));
        // With only user lines left, the oldest go.
        let mut users_only = Vec::new();
        for i in 0..40 {
            extend_transcript(
                &mut users_only,
                vec![line(Role::User, &format!("{i:0>1000}"))],
            );
        }
        assert!(chars(&users_only) <= TRANSCRIPT_MAX);
        assert_eq!(users_only.last().unwrap().text, format!("{:0>1000}", 39));
        assert_eq!(users_only.len(), TRANSCRIPT_MAX / 1000);
    }

    #[test]
    fn cancel_resolves_pending_to_no() {
        let (tx, mut rx) = oneshot::channel();
        let cancel = CancellationToken::new();
        let mut c = Conversation::new("c".into());
        c.turn = Some(Turn {
            cancel: cancel.clone(),
            pending: Some((1, tx)),
            id: 1,
            client: ClientId(1),
        });
        c.cancel_turn();
        assert!(cancel.is_cancelled() && c.turn.is_none());
        assert_eq!(rx.try_recv(), Ok(false));
    }
}
