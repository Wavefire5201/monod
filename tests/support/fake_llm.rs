//! Scriptable fake of a llama-server / OpenAI-compatible endpoint (axum).
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

/// Where the chat endpoint stalls.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Hang {
    No,
    /// Never answers; no response headers.
    BeforeHeaders,
    /// Sends headers, then nothing.
    AfterHeaders,
}

#[derive(Clone)]
pub struct Script {
    pub slots: Value,
    pub slots_delay: Duration,
    /// Raw SSE text per chunk, each preceded by its delay.
    pub chunks: Vec<(Duration, String)>,
    pub hang: Hang,
    pub status: Option<u16>,
}

impl Default for Script {
    fn default() -> Self {
        Self {
            slots: json!([{"id": 0, "is_processing": false}]),
            slots_delay: Duration::ZERO,
            chunks: Vec::new(),
            hang: Hang::No,
            status: None,
        }
    }
}

impl Script {
    /// A normal reply: one text chunk per piece, `finish_reason: stop`, `[DONE]`.
    pub fn text(pieces: &[&str]) -> Self {
        let mut chunks: Vec<_> = pieces
            .iter()
            .map(|p| (Duration::ZERO, sse_text(p)))
            .collect();
        chunks.push((Duration::ZERO, sse_finish("stop")));
        chunks.push((Duration::ZERO, "data: [DONE]\n\n".into()));
        Self {
            chunks,
            ..Self::default()
        }
    }

    /// One tool call per `(name, arguments)`, `finish_reason: tool_calls`, `[DONE]`.
    pub fn tools(calls: &[(&str, &str)]) -> Self {
        let mut chunks: Vec<_> = calls
            .iter()
            .enumerate()
            .map(|(i, (name, args))| (Duration::ZERO, sse_tool(i, name, args)))
            .collect();
        chunks.push((Duration::ZERO, sse_finish("tool_calls")));
        chunks.push((Duration::ZERO, "data: [DONE]\n\n".into()));
        Self {
            chunks,
            ..Self::default()
        }
    }

    pub fn tool(name: &str, args: &str) -> Self {
        Self::tools(&[(name, args)])
    }

    pub fn hang(hang: Hang) -> Self {
        Self {
            hang,
            ..Self::default()
        }
    }

    pub fn status(code: u16) -> Self {
        Self {
            status: Some(code),
            ..Self::default()
        }
    }

    pub fn slots(mut self, slots: Value) -> Self {
        self.slots = slots;
        self
    }

    pub fn slots_delay(mut self, d: Duration) -> Self {
        self.slots_delay = d;
        self
    }
}

pub fn sse_text(s: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({"choices": [{"delta": {"content": s}}]})
    )
}

pub fn sse_tool(index: usize, name: &str, args: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({"choices": [{"delta": {"tool_calls": [{"index": index, "id": format!("call_{index}"),
            "type": "function", "function": {"name": name, "arguments": args}}]}}]})
    )
}

pub fn sse_finish(reason: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({"choices": [{"delta": {}, "finish_reason": reason}]})
    )
}

#[derive(Default)]
struct Inner {
    script: Mutex<Option<Script>>,
    /// Per-request scripts: request `i` gets `seq[i]`, the last one repeats.
    seq: Mutex<Vec<Script>>,
    /// Canned `/v1/forecast` body.
    forecast: Mutex<Option<Value>>,
    bodies: Mutex<Vec<Value>>,
    auth: Mutex<Vec<Option<String>>>,
    slot_hits: AtomicUsize,
    /// Bearer token `/v1/models` accepts; `None` accepts anything.
    models_key: Mutex<Option<String>>,
    /// Requests whose connection went away before the reply was complete.
    disconnects: AtomicUsize,
    /// `/v1/models` body; `None` is the default two-model list.
    models: Mutex<Option<Value>>,
    models_hits: AtomicUsize,
}

impl Inner {
    fn script(&self) -> Script {
        self.script.lock().unwrap().clone().unwrap()
    }

    /// Script for the `n`th chat request (0-based).
    fn chat_script(&self, n: usize) -> Script {
        let seq = self.seq.lock().unwrap();
        match seq.get(n).or(seq.last()) {
            Some(s) => s.clone(),
            None => self.script(),
        }
    }
}

/// Counts a disconnect unless the reply finished.
struct Guard {
    st: Arc<Inner>,
    done: AtomicBool,
}

impl Drop for Guard {
    fn drop(&mut self) {
        if !self.done.load(Ordering::SeqCst) {
            self.st.disconnects.fetch_add(1, Ordering::SeqCst);
        }
    }
}

pub struct Fake {
    pub addr: SocketAddr,
    st: Arc<Inner>,
    task: JoinHandle<()>,
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Fake {
    pub async fn start(script: Script) -> Self {
        let st = Arc::new(Inner::default());
        *st.script.lock().unwrap() = Some(script);
        let app = Router::new()
            .route("/slots", get(slots))
            .route("/v1/chat/completions", post(chat))
            .route("/v1/forecast", get(forecast))
            .route("/v1/models", get(models))
            .with_state(st.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self { addr, st, task }
    }

    /// Request `i` is answered by `scripts[i]`; the last one repeats.
    pub async fn start_seq(scripts: Vec<Script>) -> Self {
        let f = Self::start(scripts[0].clone()).await;
        *f.st.seq.lock().unwrap() = scripts;
        f
    }

    /// Serves `body` on `/v1/forecast` (Open-Meteo shape).
    pub fn set_forecast(&self, body: Value) {
        *self.st.forecast.lock().unwrap() = Some(body);
    }

    /// Makes `/v1/models` answer 401 unless the bearer token is `key`.
    pub fn require_key(&self, key: &str) {
        *self.st.models_key.lock().unwrap() = Some(key.to_owned());
    }

    /// Serves `body` on `/v1/models`.
    pub fn set_models(&self, body: Value) {
        *self.st.models.lock().unwrap() = Some(body);
    }

    /// `/v1/models` requests so far.
    pub fn models_hits(&self) -> usize {
        self.st.models_hits.load(Ordering::SeqCst)
    }

    /// Scheme and host only, for endpoint overrides.
    pub fn root_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn base_url(&self) -> String {
        format!("http://{}/v1", self.addr)
    }

    pub fn requests(&self) -> Vec<Value> {
        self.st.bodies.lock().unwrap().clone()
    }

    pub fn auth_headers(&self) -> Vec<Option<String>> {
        self.st.auth.lock().unwrap().clone()
    }

    pub fn slot_hits(&self) -> usize {
        self.st.slot_hits.load(Ordering::SeqCst)
    }

    /// Waits up to 2 s for `n` aborted requests.
    pub async fn wait_disconnects(&self, n: usize) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(2) {
            if self.st.disconnects.load(Ordering::SeqCst) >= n {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        false
    }

    pub fn disconnects(&self) -> usize {
        self.st.disconnects.load(Ordering::SeqCst)
    }
}

async fn slots(State(st): State<Arc<Inner>>) -> Json<Value> {
    st.slot_hits.fetch_add(1, Ordering::SeqCst);
    let s = st.script();
    tokio::time::sleep(s.slots_delay).await;
    Json(s.slots)
}

async fn models(State(st): State<Arc<Inner>>, headers: HeaderMap) -> Response {
    st.models_hits.fetch_add(1, Ordering::SeqCst);
    let want = st.models_key.lock().unwrap().clone();
    let got = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    if want.is_some_and(|w| got != Some(w.as_str())) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let body = st.models.lock().unwrap().clone();
    Json(body.unwrap_or_else(|| json!({"data": [{"id": "gpt-5.6-luna"}, {"id": "other"}]})))
        .into_response()
}

async fn forecast(State(st): State<Arc<Inner>>) -> Response {
    match st.forecast.lock().unwrap().clone() {
        Some(v) => Json(v).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn chat(
    State(st): State<Arc<Inner>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let n = {
        let mut b = st.bodies.lock().unwrap();
        b.push(body);
        b.len() - 1
    };
    st.auth.lock().unwrap().push(
        headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned),
    );
    let s = st.chat_script(n);
    let guard = Guard {
        st: st.clone(),
        done: AtomicBool::new(false),
    };
    if let Some(code) = s.status {
        guard.done.store(true, Ordering::SeqCst);
        return (StatusCode::from_u16(code).unwrap(), "boom").into_response();
    }
    if s.hang == Hang::BeforeHeaders {
        std::future::pending::<()>().await;
    }
    let hang_after = s.hang == Hang::AfterHeaders;
    let body = Body::from_stream(stream::unfold(
        (guard, s.chunks.into_iter(), hang_after),
        |(g, mut it, hang)| async move {
            if let Some((delay, text)) = it.next() {
                tokio::time::sleep(delay).await;
                return Some((Ok::<_, Infallible>(Bytes::from(text)), (g, it, hang)));
            }
            if hang {
                std::future::pending::<()>().await;
            }
            g.done.store(true, Ordering::SeqCst);
            None
        },
    ));
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(body)
        .unwrap()
}
