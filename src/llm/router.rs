//! Provider choice (local slot check) and fallback with a first-token timeout.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{Notify, mpsc};
use tokio::time::{Instant, sleep_until, timeout};
use tokio_util::sync::CancellationToken;

use super::{Client, Event, LlmError};
use crate::config::{LlmConfig, Provider};

const SLOTS_TIMEOUT: Duration = Duration::from_millis(300);
/// First attempt plus one retry.
const MAX_ATTEMPTS: usize = 2;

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

    /// The last `/slots` probe's answer (`None` before the first), shared so `status` can
    /// report it without probing.
    #[must_use]
    pub fn slot_flag(&self) -> Rc<Cell<Option<bool>>> {
        self.slot_free.clone()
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
            match self.attempt(p, body.clone(), &tx, &cancel, last_try).await {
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
        let free = match timeout(SLOTS_TIMEOUT, fetch).await {
            Ok(Some(Value::Array(slots))) => {
                let idle = slots
                    .iter()
                    .filter(|s| s.get("is_processing").and_then(Value::as_bool) == Some(false))
                    .count();
                idle > self.cfg.reserve_slots as usize
            }
            _ => false,
        };
        self.slot_free.set(Some(free));
        free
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
