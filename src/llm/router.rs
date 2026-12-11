//! Provider choice (local slot check) and fallback with a first-token timeout.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{Notify, mpsc};
use tokio::time::{Instant, sleep_until, timeout};
use tokio_util::sync::CancellationToken;

use url::Host;

use super::{Client, Event, LlmError};
use crate::config::{LlmConfig, Provider};

const SLOTS_TIMEOUT: Duration = Duration::from_millis(300);
/// Limit for the startup `/models` probe.
const VISION_TIMEOUT: Duration = Duration::from_secs(1);
/// The provider on this machine: the only one a screenshot may reach (R17).
pub const LOCAL: &str = "local";
/// What a non-local provider gets in place of an image.
const NO_CLOUD: &str = "The screenshot can't be sent to the cloud model.";
/// First attempt plus one retry.
const MAX_ATTEMPTS: usize = 2;

/// What a `slots` provider's `/slots` probe said (ruling N7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    /// An idle slot beyond the reserve (or the provider has no slots to check).
    Free,
    /// Every slot busy, or no answer within the probe timeout: worth waiting for.
    Busy,
    /// Refused, an error or a non-2xx answer: not worth waiting for.
    Down,
}

/// Sends each turn to the first usable provider, retrying once on the next.
#[derive(Debug)]
pub struct Router {
    client: Client,
    cfg: LlmConfig,
    /// Outcome of the last `/slots` probe: whether an idle slot beyond the reserve existed.
    slot_free: Rc<Cell<Option<bool>>>,
}

impl Router {
    /// Wraps a client and the `[llm]` config.
    #[must_use]
    pub fn new(client: Client, cfg: LlmConfig) -> Self {
        Self {
            client,
            cfg,
            slot_free: Rc::default(),
        }
    }

    /// A router over the same `[llm]` that shares this one's HTTP client (one connection
    /// pool) and `/slots` flag, for the memory writer.
    #[must_use]
    pub fn share(&self) -> Router {
        Router {
            client: self.client.clone(),
            cfg: self.cfg.clone(),
            slot_free: Rc::clone(&self.slot_free),
        }
    }

    /// The last `/slots` probe's answer (`None` before the first), shared so `status` can
    /// report it without probing.
    #[must_use]
    pub fn slot_flag(&self) -> Rc<Cell<Option<bool>>> {
        self.slot_free.clone()
    }

    /// Whether the local model takes images, per its `/models` within 1 s; false on any error,
    /// and when `local` is not in `order` or not on loopback (a screenshot could never reach it).
    pub async fn local_vision(&self) -> bool {
        if !self.cfg.order.iter().any(|n| n == LOCAL) {
            return false;
        }
        let Some(p) = self
            .cfg
            .providers
            .get(LOCAL)
            .filter(|p| sees_images(LOCAL, p))
        else {
            return false;
        };
        let Ok(key) = p.key() else {
            return false;
        };
        let mut url = p.url.clone();
        let path = format!("{}/models", url.path().trim_end_matches('/'));
        url.set_path(&path);
        url.set_query(None);
        let fetch = async {
            let mut req = self.client.http().get(url);
            if let Some(k) = &key {
                req = req.bearer_auth(k.expose());
            }
            let resp = req.send().await.ok()?;
            if !resp.status().is_success() {
                return None;
            }
            resp.json::<Value>().await.ok()
        };
        matches!(timeout(VISION_TIMEOUT, fetch).await, Ok(Some(v)) if takes_images(&v))
    }

    /// The first provider in `order` that is usable now: a `slots` provider
    /// needs more idle slots than `reserve_slots`; others always are.
    pub async fn pick(&self) -> Option<String> {
        self.pick_from(0).await.map(|(_, name)| name)
    }

    /// Streams one model turn into `tx`; returns the provider that answered.
    ///
    /// No first delta (text, reasoning or tool-call fragment) within the provider's
    /// `first_token_timeout`, or an error before the first event, drops that request and
    /// retries once on the next usable provider in `order`. The last attempt has nothing to
    /// fall back to, so it waits until the caller's turn timeout instead. Errors after the
    /// first event are returned.
    ///
    /// # Errors
    /// The last provider's error, [`LlmError::NoProvider`] when none is usable,
    /// [`LlmError::Cancelled`] on cancel or when `tx` is closed.
    pub async fn stream_turn(
        &self,
        body: Value,
        tx: mpsc::Sender<Event>,
        cancel: CancellationToken,
    ) -> Result<String, LlmError> {
        let mut from = 0;
        let mut last = LlmError::NoProvider;
        for n in 0..MAX_ATTEMPTS {
            let picked = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(LlmError::Cancelled),
                p = self.pick_from(from) => p,
            };
            let Some((idx, name)) = picked else { break };
            from = idx + 1;
            let Some(p) = self.cfg.providers.get(&name) else {
                break;
            };
            let last_try = n + 1 == MAX_ATTEMPTS || !self.has_provider_after(from);
            let sent = if sees_images(&name, p) {
                body.clone()
            } else {
                without_images(&body)
            };
            match self.attempt(p, sent, &tx, &cancel, last_try).await {
                Ok(()) => return Ok(name),
                Err(Failure::Fatal(e)) => return Err(e),
                Err(Failure::Retry(e)) => {
                    tracing::warn!(provider = %name, error = ?e, "model attempt failed before first event");
                    last = e;
                }
            }
        }
        Err(last)
    }

    /// The configured providers in `order`, each with whether it has `/slots` to check.
    /// Names in `order` without a provider table are left out.
    #[must_use]
    pub fn order(&self) -> Vec<(String, bool)> {
        self.cfg
            .order
            .iter()
            .filter_map(|n| self.cfg.providers.get(n).map(|p| (n.clone(), p.slots)))
            .collect()
    }

    /// Probes provider `name`'s `/slots` (see [`SlotState`]); a provider without slots is
    /// [`SlotState::Free`] and an unknown one [`SlotState::Down`]. Updates the `status` flag.
    pub async fn slot_state(&self, name: &str) -> SlotState {
        match self.cfg.providers.get(name) {
            None => SlotState::Down,
            Some(p) if !p.slots => SlotState::Free,
            Some(p) => self.probe(p).await,
        }
    }

    /// Whether provider `name` has an idle slot now (see [`Router::slot_state`]).
    pub async fn slot_free(&self, name: &str) -> bool {
        self.slot_state(name).await == SlotState::Free
    }

    /// Streams one request to provider `name` only: no retry on another provider and no
    /// first-token deadline (the caller bounds the call).
    ///
    /// # Errors
    /// [`LlmError::NoProvider`] for an unknown name, the request's error, or
    /// [`LlmError::Cancelled`] on cancel or when `tx` is closed.
    pub async fn stream_on(
        &self,
        name: &str,
        body: Value,
        tx: mpsc::Sender<Event>,
        cancel: CancellationToken,
    ) -> Result<(), LlmError> {
        let p = self.cfg.providers.get(name).ok_or(LlmError::NoProvider)?;
        let sent = if sees_images(name, p) {
            body
        } else {
            without_images(&body)
        };
        match self.attempt(p, sent, &tx, &cancel, true).await {
            Ok(()) => Ok(()),
            Err(Failure::Fatal(e) | Failure::Retry(e)) => Err(e),
        }
    }

    /// Whether any configured provider sits at or after position `from` in `order`.
    fn has_provider_after(&self, from: usize) -> bool {
        self.cfg
            .order
            .iter()
            .skip(from)
            .any(|n| self.cfg.providers.contains_key(n))
    }

    /// First usable provider at or after position `from` in `order`.
    async fn pick_from(&self, from: usize) -> Option<(usize, String)> {
        for (idx, name) in self.cfg.order.iter().enumerate().skip(from) {
            let Some(p) = self.cfg.providers.get(name) else {
                continue;
            };
            if !p.slots || self.has_idle_slot(p).await {
                return Some((idx, name.clone()));
            }
        }
        None
    }

    async fn has_idle_slot(&self, p: &Provider) -> bool {
        self.probe(p).await == SlotState::Free
    }

    /// `p`'s `/slots`: refused, an error, a non-2xx answer or a body that isn't a slot list is
    /// [`SlotState::Down`]; no answer within 300 ms is [`SlotState::Busy`] (N7).
    async fn probe(&self, p: &Provider) -> SlotState {
        let mut url = p.url.clone();
        let path = url.path().trim_end_matches('/');
        let base = path.strip_suffix("/v1").unwrap_or(path);
        let path = format!("{base}/slots");
        url.set_path(&path);
        url.set_query(None);
        let fetch = async {
            let resp = self.client.http().get(url).send().await.ok()?;
            if !resp.status().is_success() {
                return None;
            }
            resp.json::<Value>().await.ok()
        };
        let state = match timeout(SLOTS_TIMEOUT, fetch).await {
            Ok(Some(Value::Array(slots))) => {
                let idle = slots
                    .iter()
                    .filter(|s| s.get("is_processing").and_then(Value::as_bool) == Some(false))
                    .count();
                if idle > self.cfg.reserve_slots as usize {
                    SlotState::Free
                } else {
                    SlotState::Busy
                }
            }
            Ok(_) => SlotState::Down,
            Err(_) => SlotState::Busy,
        };
        self.slot_free.set(Some(state == SlotState::Free));
        state
    }

    /// One request; the in-flight future is dropped (closing the connection)
    /// on every early return. `last_try` disables the first-token deadline.
    async fn attempt(
        &self,
        p: &Provider,
        body: Value,
        tx: &mpsc::Sender<Event>,
        cancel: &CancellationToken,
        last_try: bool,
    ) -> Result<(), Failure> {
        let key = p.key().map_err(|e| {
            tracing::warn!(error = %e, "model key unavailable");
            Failure::Retry(LlmError::Http("api key unavailable".into()))
        })?;
        let (itx, mut irx) = mpsc::channel(16);
        let progress = Notify::new();
        let run =
            self.client
                .stream_inner(p, key.as_ref(), body, itx, cancel.clone(), Some(&progress));
        tokio::pin!(run);
        let deadline = Instant::now() + p.first_token_timeout;
        // `seen`: an event reached the caller (no retry after that). `alive`: any delta arrived.
        let mut seen = false;
        let mut alive = false;
        let result = loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(Failure::Fatal(LlmError::Cancelled)),
                r = &mut run => break r,
                Some(ev) = irx.recv() => {
                    seen = true;
                    alive = true;
                    forward(tx, cancel, ev).await?;
                }
                // Any parsed delta counts: a tool-call-only reply emits nothing until complete.
                () = progress.notified(), if !alive => alive = true,
                () = sleep_until(deadline), if !alive && !last_try => {
                    return Err(Failure::Retry(LlmError::Timeout));
                }
            }
        };
        while let Ok(ev) = irx.try_recv() {
            seen = true;
            forward(tx, cancel, ev).await?;
        }
        match result {
            Ok(()) => Ok(()),
            Err(LlmError::Cancelled) => Err(Failure::Fatal(LlmError::Cancelled)),
            Err(e) if seen => Err(Failure::Fatal(e)),
            Err(e) => Err(Failure::Retry(e)),
        }
    }
}

/// Whether provider `name` may get images: it is [`LOCAL`] and its URL host is a loopback IP
/// literal. Both: CPA is on loopback too, and a `local` elsewhere is someone else's server.
fn sees_images(name: &str, p: &Provider) -> bool {
    name == LOCAL
        && match p.url.host() {
            Some(Host::Ipv4(a)) => a.is_loopback(),
            Some(Host::Ipv6(a)) => a.is_loopback(),
            _ => false,
        }
}

/// `body` with every multi-part message content flattened to text, each non-text part (an
/// image) replaced by [`NO_CLOUD`]: what any provider but [`LOCAL`] is sent.
fn without_images(body: &Value) -> Value {
    let mut body = body.clone();
    let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return body;
    };
    for m in msgs {
        let Some(parts) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        let mut lines: Vec<&str> = Vec::with_capacity(parts.len());
        for part in parts {
            let line = match (part.get("type").and_then(Value::as_str), part.get("text")) {
                (Some("text"), Some(Value::String(t))) => t.as_str(),
                _ => NO_CLOUD,
            };
            if !(line == NO_CLOUD && lines.last() == Some(&NO_CLOUD)) {
                lines.push(line);
            }
        }
        m["content"] = Value::String(lines.join("\n"));
    }
    body
}

/// Whether a `/models` reply says some model takes images: an `input_modalities` or
/// `modalities` list holding `"image"`, or `capabilities` holding `"vision"` or
/// `"multimodal"` (as a list, or as `true` keys), anywhere in it.
fn takes_images(v: &Value) -> bool {
    let has = |x: &Value, want: &[&str]| match x {
        Value::Array(a) => a
            .iter()
            .any(|s| s.as_str().is_some_and(|s| want.contains(&s))),
        Value::Object(o) => want.iter().any(|w| o.get(*w) == Some(&Value::Bool(true))),
        _ => false,
    };
    match v {
        Value::Object(m) => m.iter().any(|(k, x)| {
            let here = match k.as_str() {
                "input_modalities" | "modalities" => has(x, &["image"]),
                "capabilities" => has(x, &["vision", "multimodal"]),
                _ => false,
            };
            here || takes_images(x)
        }),
        Value::Array(a) => a.iter().any(takes_images),
        _ => false,
    }
}

enum Failure {
    /// Return as is.
    Fatal(LlmError),
    /// Nothing reached the caller; try the next provider.
    Retry(LlmError),
}

async fn forward(
    tx: &mpsc::Sender<Event>,
    cancel: &CancellationToken,
    ev: Event,
) -> Result<(), Failure> {
    tokio::select! {
        biased;
        () = cancel.cancelled() => Err(Failure::Fatal(LlmError::Cancelled)),
        r = tx.send(ev) => r.map_err(|_| Failure::Fatal(LlmError::Cancelled)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    #[test]
    fn only_local_on_loopback_sees_images() {
        let base = Config::default().llm.providers[LOCAL].clone();
        let at = |u: &str| Provider {
            url: u.parse().unwrap(),
            ..base.clone()
        };
        for (name, url, want) in [
            ("local", "http://127.0.0.1:8095/v1", true),
            ("local", "http://127.8.9.10:1/v1", true),
            ("local", "http://[::1]:8095/v1", true),
            ("cpa", "http://127.0.0.1:8317/v1", false),
            ("Local", "http://127.0.0.1:8095/v1", false),
            ("local", "http://0.0.0.0:8095/v1", false),
            ("local", "http://192.168.1.5:8095/v1", false),
            ("local", "http://[::ffff:192.168.1.5]:8095/v1", false),
            ("local", "https://example.com/v1", false),
            // A name could resolve anywhere.
            ("local", "http://localhost:8095/v1", false),
        ] {
            assert_eq!(sees_images(name, &at(url)), want, "{name} {url}");
        }
    }
}
