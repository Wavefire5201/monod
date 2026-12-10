//! Incremental parser for OpenAI-style chat-completion SSE streams.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{Event, LlmError, ToolCall};

#[derive(Default)]
struct PartialCall {
    id: String,
    name: String,
    arguments: String,
}

/// Feed byte chunks in; get events out. Lines may split across chunks.
#[derive(Default)]
pub(super) struct SseParser {
    buf: Vec<u8>,
    calls: BTreeMap<u64, PartialCall>,
    finished: bool,
    progress: bool,
}

impl SseParser {
    /// True once `finish_reason` or `[DONE]` was seen; later input is ignored.
    pub(super) fn is_finished(&self) -> bool {
        self.finished
    }

    /// True once since the last call if any delta (text or tool-call fragment) was parsed.
    pub(super) fn take_progress(&mut self) -> bool {
        std::mem::take(&mut self.progress)
    }

    /// Consumes a chunk and returns the events it completed.
    pub(super) fn feed(&mut self, chunk: &[u8]) -> Vec<Event> {
        let mut out = Vec::new();
        self.buf.extend_from_slice(chunk);
        while !self.finished {
            let Some(nl) = self.buf.iter().position(|&b| b == b'\n') else {
                break;
            };
            let line: Vec<u8> = self.buf.drain(..=nl).collect();
            self.line(&line, &mut out);
        }
        out
    }

    /// Call at end of input: handles an unterminated last line, then errors if
    /// the stream never finished.
    pub(super) fn end(&mut self) -> Result<Vec<Event>, LlmError> {
        let mut out = Vec::new();
        if !self.finished && !self.buf.is_empty() {
            let line = std::mem::take(&mut self.buf);
            self.line(&line, &mut out);
        }
        if self.finished {
            Ok(out)
        } else {
            Err(LlmError::Http("stream ended early".into()))
        }
    }

    fn line(&mut self, raw: &[u8], out: &mut Vec<Event>) {
        let line = String::from_utf8_lossy(raw);
        let line = line.trim_end_matches(['\n', '\r']);
        let Some(data) = line.strip_prefix("data:") else {
            return; // comments, `event:`, blanks
        };
        let data = data.strip_prefix(' ').unwrap_or(data).trim();
        if data == "[DONE]" {
            self.flush_calls(out);
            if !self.finished {
                out.push(Event::Finish("stop".into()));
            }
            self.finished = true;
            return;
        }
        let Ok(json) = serde_json::from_str::<Value>(data) else {
            return;
        };
        let Some(choice) = json.get("choices").and_then(|c| c.get(0)) else {
            return;
        };
        let delta = choice.get("delta");
        // A role-only first chunk (`content: null` or `""`) is not progress; reasoning is
        // progress but never text.
        let real = |k: &str| match delta.and_then(|d| d.get(k)) {
            Some(Value::String(s)) => !s.is_empty(),
            Some(Value::Array(a)) => !a.is_empty(),
            _ => false,
        };
        if real("content") || real("tool_calls") || real("reasoning_content") || real("reasoning") {
            self.progress = true;
        }
        if let Some(t) = delta
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            out.push(Event::Text(t.to_owned()));
        }
        if let Some(frags) = delta
            .and_then(|d| d.get("tool_calls"))
            .and_then(Value::as_array)
        {
            for (pos, f) in frags.iter().enumerate() {
                let index = f.get("index").and_then(Value::as_u64).unwrap_or(pos as u64);
                let call = self.calls.entry(index).or_default();
                if let Some(id) = f.get("id").and_then(Value::as_str) {
                    id.clone_into(&mut call.id);
                }
                let func = f.get("function");
                if let Some(n) = func.and_then(|x| x.get("name")).and_then(Value::as_str) {
                    call.name.push_str(n);
                }
                if let Some(a) = func
                    .and_then(|x| x.get("arguments"))
                    .and_then(Value::as_str)
                {
                    call.arguments.push_str(a);
                }
            }
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.flush_calls(out);
            out.push(Event::Finish(reason.to_owned()));
            self.finished = true;
        }
    }

    fn flush_calls(&mut self, out: &mut Vec<Event>) {
        for (_, c) in std::mem::take(&mut self.calls) {
            out.push(Event::ToolCall(ToolCall {
                id: c.id,
                name: c.name,
                arguments: c.arguments,
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Event {
        Event::Text(s.into())
    }

    #[test]
    fn crlf_nospace_comment_and_split_lines() {
        let mut p = SseParser::default();
        let raw = ": ping\r\n\r\ndata:{\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\r\n\r\ndata: {\"choices\":[]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
        let mut got = Vec::new();
        for b in raw.as_bytes().chunks(7) {
            got.extend(p.feed(b));
        }
        assert_eq!(got, vec![text("Hi"), Event::Finish("stop".into())]);
        assert!(p.is_finished());
    }

    #[test]
    fn done_without_finish_reason_and_unterminated_line() {
        let mut p = SseParser::default();
        let mut got = p.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n");
        assert!(p.end().is_err());
        got.extend(p.feed(b"data: [DONE]"));
        got.extend(p.end().unwrap());
        assert_eq!(got, vec![text("a"), Event::Finish("stop".into())]);
    }

    #[test]
    fn early_end_is_error() {
        let mut p = SseParser::default();
        p.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n");
        assert_eq!(p.end(), Err(LlmError::Http("stream ended early".into())));
    }

    #[test]
    fn tool_calls_in_index_order() {
        let mut p = SseParser::default();
        let evs = p.feed(
            concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"b\",\"function\":{\"name\":\"two\",\"arguments\":\"{}\"}}]}}]}\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"one\",\"arguments\":\"\"}}]}}]}\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"x\\\":1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n",
            )
            .as_bytes(),
        );
        assert_eq!(evs.len(), 3);
        assert!(matches!(&evs[0], Event::ToolCall(c) if c.id == "a" && c.arguments == "{\"x\":1}"));
        assert!(matches!(&evs[1], Event::ToolCall(c) if c.id == "b"));
        assert_eq!(evs[2], Event::Finish("tool_calls".into()));
    }

    #[test]
    fn tool_fragment_is_progress() {
        let mut p = SseParser::default();
        assert!(p.feed(b": ping\n").is_empty());
        assert!(!p.take_progress());
        let evs = p.feed(
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"x\"}}]}}]}\n",
        );
        assert!(evs.is_empty());
        assert!(p.take_progress());
        assert!(!p.take_progress());
    }

    #[test]
    fn reasoning_is_progress_never_text() {
        let mut p = SseParser::default();
        for raw in [
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"hmm\"}}]}\n",
        ] {
            assert!(p.feed(raw.as_bytes()).is_empty(), "{raw}");
            assert!(p.take_progress(), "{raw}");
        }
    }

    #[test]
    fn role_only_chunks_are_not_progress() {
        let mut p = SseParser::default();
        for raw in [
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":null}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[]}}]}\n",
        ] {
            p.feed(raw.as_bytes());
            assert!(!p.take_progress(), "{raw}");
        }
        p.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n");
        assert!(p.take_progress());
    }
}
