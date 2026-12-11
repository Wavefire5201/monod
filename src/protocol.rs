//! JSON-lines protocol v1 between `monod` and its clients.

use std::collections::BTreeMap;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// Protocol version carried in every message as `"v"`.
pub const VERSION: u64 = 1;

/// Protocol decode errors.
#[derive(Debug, Error)]
pub enum ProtocolError {
    /// The envelope names a version this build does not speak.
    #[error("unsupported protocol version {0}")]
    Version(u64),
    /// Not JSON, missing or non-integer `v`, or an unknown or invalid message.
    #[error("malformed message: {0}")]
    Malformed(String),
}

/// How a prompt was entered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// Spoken and transcribed.
    Voice,
    /// Typed.
    Typed,
}

/// Which backend produced a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServedBy {
    /// Model-free fast path.
    Fast,
    /// Local model.
    Local,
    /// Cloud proxy.
    Cpa,
}

/// What a `display` message points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayKind {
    /// Image file or URL.
    Image,
    /// Video file or URL.
    Video,
    /// Plain text.
    Text,
    /// Web page.
    Web,
}

/// Per-turn timings in milliseconds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Timings {
    /// Fast-path attempt.
    pub fast_ms: u32,
    /// Memory recall; `null` when none ran (fast path, memory off, a recall still running).
    pub recall_ms: Option<u32>,
    /// Request sent to first token, if any.
    pub first_token_ms: Option<u32>,
    /// Whole turn.
    pub total_ms: u32,
    /// Model rounds used.
    pub rounds: u8,
    /// Turn time outside the model.
    pub overhead_ms: u32,
}

/// Daemon status snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusInfo {
    /// Local model name.
    pub model: String,
    /// Whether the local slot is idle.
    pub slot_free: bool,
    /// Stored memory facts.
    pub memory_facts: u64,
    /// `"on"`, `"off"` or `"disabled: <error kind>"`.
    pub memory: String,
    /// Resident memory in MB.
    pub rss_mb: u32,
    /// Seconds since start.
    pub uptime_s: u64,
    /// Turns served per backend.
    pub served: BTreeMap<String, u64>,
}

/// Client to daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ClientMsg {
    /// First message on a connection.
    Hello {
        /// Client name.
        client: String,
    },
    /// Start or continue a turn.
    Ask {
        /// Conversation id.
        conv: String,
        /// Prompt text.
        text: String,
        /// Input mode.
        source: Source,
    },
    /// Reply to a `confirm`; anything but yes is no.
    Answer {
        /// Conversation id.
        conv: String,
        /// Id from the `confirm`.
        confirm_id: u64,
        /// The decision.
        yes: bool,
    },
    /// Abort the running turn.
    Cancel {
        /// Conversation id.
        conv: String,
    },
    /// Close a conversation.
    End {
        /// Conversation id.
        conv: String,
    },
    /// Request a status snapshot.
    Status,
    /// Ask the daemon to speak this (timers via `monoctl announce`).
    Announce {
        /// Text to speak.
        text: String,
    },
}

/// Daemon to client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMsg {
    /// Streamed reply text.
    Delta {
        /// Conversation id.
        conv: String,
        /// Text chunk.
        text: String,
    },
    /// A tool is running.
    Tool {
        /// Conversation id.
        conv: String,
        /// Short label.
        label: String,
        /// Detail for the UI.
        detail: String,
    },
    /// Ask the user to confirm an action.
    Confirm {
        /// Conversation id.
        conv: String,
        /// Echoed back in `answer`.
        confirm_id: u64,
        /// Question to speak.
        question: String,
    },
    /// Show something on screen.
    Display {
        /// Conversation id.
        conv: String,
        /// What it is.
        kind: DisplayKind,
        /// Path or URL.
        r#ref: String,
    },
    /// Turn finished.
    Done {
        /// Conversation id.
        conv: String,
        /// Full reply text.
        text: String,
        /// Backend that answered.
        served_by: ServedBy,
        /// Turn timings.
        timings: Timings,
    },
    /// A turn or request failed.
    Error {
        /// Conversation id, when tied to one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        conv: Option<String>,
        /// Speakable message.
        message: String,
    },
    /// Status snapshot, flattened into the message.
    Status(StatusInfo),
    /// Relayed announcement.
    Announce {
        /// Text to speak.
        text: String,
    },
}

/// Serialize with `"v":1` first, keeping declaration order (no `Value` round trip).
fn envelope<T: Serialize>(msg: &T) -> String {
    // Plain data types with string keys cannot fail to serialize.
    let body = serde_json::to_string(msg).unwrap_or_else(|_| String::from("{}"));
    format!(r#"{{"v":{VERSION},{}"#, &body[1..])
}

/// Check the envelope and return the message body without `v`.
fn open(line: &str) -> Result<Value, ProtocolError> {
    let mut value: Value =
        serde_json::from_str(line).map_err(|e| ProtocolError::Malformed(e.to_string()))?;
    let obj = value
        .as_object_mut()
        .ok_or_else(|| ProtocolError::Malformed("not an object".into()))?;
    let v = obj
        .remove("v")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| ProtocolError::Malformed("missing or non-integer v".into()))?;
    if v != VERSION {
        return Err(ProtocolError::Version(v));
    }
    Ok(value)
}

fn decode_as<T: DeserializeOwned>(line: &str) -> Result<T, ProtocolError> {
    serde_json::from_value(open(line)?).map_err(|e| ProtocolError::Malformed(e.to_string()))
}

/// Parse one client line.
///
/// # Errors
/// [`ProtocolError::Version`] for a wrong `v`, [`ProtocolError::Malformed`] otherwise.
pub fn decode(line: &str) -> Result<ClientMsg, ProtocolError> {
    let body = open(line)?;
    let msg: ClientMsg = serde_json::from_value(body.clone())
        .map_err(|e| ProtocolError::Malformed(e.to_string()))?;
    // serde ignores extra fields on internally tagged unit variants.
    if msg == ClientMsg::Status && body.as_object().is_some_and(|o| o.len() > 1) {
        return Err(ProtocolError::Malformed("unknown field in status".into()));
    }
    Ok(msg)
}

/// Parse one daemon line.
///
/// # Errors
/// As [`decode`].
pub fn decode_server(line: &str) -> Result<ServerMsg, ProtocolError> {
    decode_as(line)
}

/// Encode a daemon message as one line, no trailing newline.
#[must_use]
pub fn encode(msg: &ServerMsg) -> String {
    envelope(msg)
}

/// Encode a client message as one line, no trailing newline.
#[must_use]
pub fn encode_client(msg: &ClientMsg) -> String {
    envelope(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_all_client_msgs() {
        let cases = [
            (
                r#"{"v":1,"type":"hello","client":"ctl"}"#,
                ClientMsg::Hello {
                    client: "ctl".into(),
                },
            ),
            (
                r#"{"v":1,"type":"ask","conv":"c1","text":"hi","source":"voice"}"#,
                ClientMsg::Ask {
                    conv: "c1".into(),
                    text: "hi".into(),
                    source: Source::Voice,
                },
            ),
            (
                r#"{"v":1,"type":"ask","conv":"c1","text":"hi","source":"typed"}"#,
                ClientMsg::Ask {
                    conv: "c1".into(),
                    text: "hi".into(),
                    source: Source::Typed,
                },
            ),
            (
                r#"{"v":1,"type":"answer","conv":"c1","confirm_id":7,"yes":true}"#,
                ClientMsg::Answer {
                    conv: "c1".into(),
                    confirm_id: 7,
                    yes: true,
                },
            ),
            (
                r#"{"v":1,"type":"cancel","conv":"c1"}"#,
                ClientMsg::Cancel { conv: "c1".into() },
            ),
            (
                r#"{"v":1,"type":"end","conv":"c1"}"#,
                ClientMsg::End { conv: "c1".into() },
            ),
            (r#"{"v":1,"type":"status"}"#, ClientMsg::Status),
            (
                r#"{"v":1,"type":"announce","text":"tea"}"#,
                ClientMsg::Announce { text: "tea".into() },
            ),
        ];
        for (line, want) in cases {
            assert_eq!(decode(line).unwrap(), want, "{line}");
            assert_eq!(encode_client(&want), line, "encode {line}");
        }
    }

    fn timings() -> Timings {
        Timings {
            fast_ms: 1,
            recall_ms: Some(2),
            first_token_ms: Some(3),
            total_ms: 4,
            rounds: 2,
            overhead_ms: 5,
        }
    }

    #[test]
    fn encode_all_server_msgs() {
        let cases = [
            (
                ServerMsg::Delta {
                    conv: "c1".into(),
                    text: "Hi".into(),
                },
                r#"{"v":1,"type":"delta","conv":"c1","text":"Hi"}"#,
            ),
            (
                ServerMsg::Tool {
                    conv: "c1".into(),
                    label: "web".into(),
                    detail: "q".into(),
                },
                r#"{"v":1,"type":"tool","conv":"c1","label":"web","detail":"q"}"#,
            ),
            (
                ServerMsg::Confirm {
                    conv: "c1".into(),
                    confirm_id: 3,
                    question: "ok?".into(),
                },
                r#"{"v":1,"type":"confirm","conv":"c1","confirm_id":3,"question":"ok?"}"#,
            ),
            (
                ServerMsg::Display {
                    conv: "c1".into(),
                    kind: DisplayKind::Web,
                    r#ref: "u".into(),
                },
                r#"{"v":1,"type":"display","conv":"c1","kind":"web","ref":"u"}"#,
            ),
            (
                ServerMsg::Done {
                    conv: "c1".into(),
                    text: "x".into(),
                    served_by: ServedBy::Cpa,
                    timings: timings(),
                },
                r#"{"v":1,"type":"done","conv":"c1","text":"x","served_by":"cpa","timings":{"fast_ms":1,"recall_ms":2,"first_token_ms":3,"total_ms":4,"rounds":2,"overhead_ms":5}}"#,
            ),
            (
                ServerMsg::Error {
                    conv: Some("c1".into()),
                    message: "bad".into(),
                },
                r#"{"v":1,"type":"error","conv":"c1","message":"bad"}"#,
            ),
            (
                ServerMsg::Error {
                    conv: None,
                    message: "bad".into(),
                },
                r#"{"v":1,"type":"error","message":"bad"}"#,
            ),
            (
                ServerMsg::Status(StatusInfo {
                    model: "qwen4".into(),
                    slot_free: true,
                    memory_facts: 9,
                    memory: "on".into(),
                    rss_mb: 20,
                    uptime_s: 60,
                    served: BTreeMap::from([("fast".to_string(), 2)]),
                }),
                r#"{"v":1,"type":"status","model":"qwen4","slot_free":true,"memory_facts":9,"memory":"on","rss_mb":20,"uptime_s":60,"served":{"fast":2}}"#,
            ),
            (
                ServerMsg::Announce { text: "tea".into() },
                r#"{"v":1,"type":"announce","text":"tea"}"#,
            ),
        ];
        for (msg, want) in cases {
            let got = encode(&msg);
            assert_eq!(got, want);
            let back: ServerMsg = decode_server(&got).unwrap();
            assert_eq!(back, msg);
        }
    }

    #[test]
    fn served_by_and_kinds_snake_case() {
        let line = encode(&ServerMsg::Done {
            conv: "c".into(),
            text: String::new(),
            served_by: ServedBy::Fast,
            timings: Timings {
                first_token_ms: None,
                recall_ms: None,
                ..timings()
            },
        });
        assert!(
            line.contains(r#""served_by":"fast""#)
                && line.contains(r#""first_token_ms":null"#)
                && line.contains(r#""recall_ms":null"#)
        );
        assert!(
            encode(&ServerMsg::Display {
                conv: "c".into(),
                kind: DisplayKind::Image,
                r#ref: "r".into()
            })
            .contains(r#""kind":"image""#)
        );
    }

    #[test]
    fn encode_is_one_line_with_escapes() {
        let line = encode(&ServerMsg::Delta {
            conv: "c1".into(),
            text: "a\nb\r\"c\"".into(),
        });
        assert!(!line.contains('\n') && !line.contains('\r') && !line.ends_with('\n'));
        assert_eq!(
            line,
            r#"{"v":1,"type":"delta","conv":"c1","text":"a\nb\r\"c\""}"#
        );
    }

    #[test]
    fn wrong_version() {
        assert!(matches!(
            decode(r#"{"v":2,"type":"status"}"#),
            Err(ProtocolError::Version(2))
        ));
        assert!(matches!(
            decode(r#"{"v":0,"type":"status"}"#),
            Err(ProtocolError::Version(0))
        ));
    }

    #[test]
    fn missing_or_bad_version() {
        for line in [
            r#"{"type":"status"}"#,
            r#"{"v":"1","type":"status"}"#,
            r#"{"v":1.5,"type":"status"}"#,
        ] {
            assert!(
                matches!(decode(line), Err(ProtocolError::Malformed(_))),
                "{line}"
            );
        }
    }

    #[test]
    fn rejects_garbage() {
        for line in [
            "",
            "not json",
            "[1]",
            r#"{"v":1}"#,
            r#"{"v":1,"type":"nope"}"#,
            r#"{"v":1,"type":"hello"}"#,
        ] {
            assert!(
                matches!(decode(line), Err(ProtocolError::Malformed(_))),
                "{line}"
            );
        }
    }

    #[test]
    fn rejects_unknown_fields() {
        for line in [
            r#"{"v":1,"type":"status","extra":1}"#,
            r#"{"v":1,"type":"cancel","conv":"c","extra":1}"#,
            r#"{"v":1,"type":"ask","conv":"c","text":"t","source":"voice","extra":1}"#,
            r#"{"v":1,"type":"hello","client":"x","extra":1}"#,
        ] {
            assert!(
                matches!(decode(line), Err(ProtocolError::Malformed(_))),
                "{line}"
            );
        }
    }

    #[test]
    fn rejects_unknown_source() {
        assert!(decode(r#"{"v":1,"type":"ask","conv":"c","text":"t","source":"smoke"}"#).is_err());
    }
}
