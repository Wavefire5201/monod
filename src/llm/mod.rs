//! Streaming OpenAI-compatible chat client and the local/cloud model router.

mod router;
mod sse;

use std::sync::Once;
use std::time::Duration;

use futures_util::StreamExt;
use serde_json::{Map, Value};
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;

pub use router::{LOCAL, Router, SlotState};
use sse::SseParser;

use crate::config::Provider;
use crate::secret::Secret;

/// One piece of a model reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A text delta; the caller accumulates.
    Text(String),
    /// A complete tool call, after its argument fragments were joined.
    ToolCall(ToolCall),
    /// The model finished; carries the finish reason (`stop`, `tool_calls`, ...).
    Finish(String),
}

/// A tool call requested by the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// Call id to echo back with the tool result.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Raw JSON argument text; may be invalid JSON, the caller checks.
    pub arguments: String,
}

/// Why a model request failed. `Display` is short enough to speak aloud and
/// never carries URLs or keys; the payloads are for logs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LlmError {
    /// Network, protocol or key problem.
    #[error("I couldn't reach the language model.")]
    Http(String),
    /// Non-2xx answer: status code and a short body excerpt.
    #[error("The language model returned an error.")]
    Status(u16, String),
    /// No first event in time.
    #[error("The model didn't answer in time.")]
    Timeout,
    /// No usable provider.
    #[error("No language model is available.")]
    NoProvider,
    /// The caller cancelled, or stopped listening.
    #[error("Cancelled.")]
    Cancelled,
}

/// Installs rustls' ring provider once; every `reqwest` client needs it first.
pub fn install_crypto() {
    static PROVIDER: Once = Once::new();
    // Err means another provider is already installed, which is fine. The
    // ring provider lacks post-quantum key exchange, acceptable here.
    PROVIDER.call_once(|| {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

/// HTTP client for OpenAI-compatible `chat/completions` streams.
#[derive(Debug, Clone)]
pub struct Client {
    http: reqwest::Client,
}

impl Client {
    /// Builds the client (2 s connect timeout, no proxy, rustls with ring). `ToolCtx.http` is
    /// this client too.
    ///
    /// # Errors
    /// The TLS backend failed to initialise.
    pub fn new() -> Result<Self, LlmError> {
        install_crypto();
        // No proxy: model servers are local, and a proxy env var must not reroute them.
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(2))
            .build()
            .map_err(http_err)?;
        Ok(Self { http })
    }

    /// The underlying `reqwest` client (cheap to clone).
    #[must_use]
    pub fn http(&self) -> &reqwest::Client {
        &self.http
    }

    /// POSTs `body` to `{url}/chat/completions` with `stream: true`, the
    /// provider's model and `extra` merged in, and sends parsed events to `tx`
    /// until the model finishes.
    ///
    /// Dropping the future (or cancelling) closes the connection. A closed `tx`
    /// counts as cancel.
    ///
    /// # Errors
    /// [`LlmError::Http`] / [`LlmError::Status`] on failure, [`LlmError::Cancelled`]
    /// on cancel, and `Http` when the stream ends before the model finished.
    pub async fn stream(
        &self,
        p: &Provider,
        key: Option<&Secret>,
        body: Value,
        tx: mpsc::Sender<Event>,
        cancel: CancellationToken,
    ) -> Result<(), LlmError> {
        self.stream_inner(p, key, body, tx, cancel, None).await
    }

    /// [`Client::stream`], also notifying `progress` whenever a delta was parsed, even one
    /// (a tool-call fragment) that completes no event yet.
    pub(crate) async fn stream_inner(
        &self,
        p: &Provider,
        key: Option<&Secret>,
        body: Value,
        tx: mpsc::Sender<Event>,
        cancel: CancellationToken,
        progress: Option<&Notify>,
    ) -> Result<(), LlmError> {
        let mut url = p.url.clone();
        let path = format!("{}/chat/completions", url.path().trim_end_matches('/'));
        url.set_path(&path);
        let mut req = self.http.post(url).json(&build_body(p, body));
        if let Some(k) = key {
            req = req.bearer_auth(k.expose());
        }
        let mut resp = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(LlmError::Cancelled),
            r = req.send() => r.map_err(http_err)?,
        };
        let status = resp.status();
        if !status.is_success() {
            let text = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(LlmError::Cancelled),
                c = tokio::time::timeout(Duration::from_secs(1), resp.chunk()) => match c {
                    Ok(Ok(Some(b))) => String::from_utf8_lossy(&b).chars().take(200).collect(),
                    _ => String::new(),
                },
            };
            return Err(LlmError::Status(status.as_u16(), text));
        }
        let mut chunks = resp.bytes_stream();
        let mut parser = SseParser::default();
        loop {
            let next = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(LlmError::Cancelled),
                n = chunks.next() => n,
            };
            let events = match next {
                Some(Ok(bytes)) => parser.feed(&bytes),
                Some(Err(e)) => return Err(http_err(e)),
                None => parser.end()?,
            };
            if parser.take_progress()
                && let Some(n) = progress
            {
                n.notify_one();
            }
            for ev in events {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => return Err(LlmError::Cancelled),
                    r = tx.send(ev) => r.map_err(|_| LlmError::Cancelled)?,
                }
            }
            if parser.is_finished() {
                return Ok(());
            }
        }
    }
}

/// Request body: caller's body, then `extra`, then the fixed `model`/`stream`.
fn build_body(p: &Provider, body: Value) -> Value {
    let mut obj = match body {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    for (k, v) in &p.extra {
        obj.insert(k.clone(), v.clone());
    }
    obj.insert("model".into(), Value::String(p.model.clone()));
    obj.insert("stream".into(), Value::Bool(true));
    Value::Object(obj)
}

/// Converts a reqwest error without its URL.
fn http_err(e: reqwest::Error) -> LlmError {
    LlmError::Http(e.without_url().to_string())
}
