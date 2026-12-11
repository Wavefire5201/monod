//! Per-conversation state: the model history (bounded) and the running turn.

use std::collections::VecDeque;
use std::time::Instant;

use serde_json::Value;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::safety::{UNTRUSTED_CLOSE, UNTRUSTED_OPEN};
use crate::server::ClientId;

/// User turns kept in history.
pub const MAX_TURNS: usize = 12;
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
        }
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
