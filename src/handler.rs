//! The daemon's [`Handler`]: conversations, turns, confirmations and cancellation.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use jiff::Timestamp;
use tokio::sync::{Notify, mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, field};

use crate::agent::{AgentCtx, TurnError, run_turn};
use crate::conversation::{Conversation, Turn};
use crate::memory::writer::Job;
use crate::memory::{Memory, MemoryError};
use crate::protocol::{ClientMsg, ServedBy, ServerMsg};
use crate::server::{BasicHandler, ClientId, Handler};
use crate::state::State;

/// Conversations kept; past this the least recently used idle one is dropped.
const MAX_CONVS: usize = 32;

/// Longest shutdown waits to queue the open conversations for the memory writer.
const QUEUE_WAIT: Duration = Duration::from_secs(2);

/// Longest a finished turn waits for room in a client's outbound queue.
const RESERVE_WAIT: Duration = Duration::from_secs(5);

/// Room for one message in `out`; `None` when the client is gone, the turn is cancelled or
/// the queue stays full for `wait` (a client that stopped reading).
async fn reserve_bounded<'a>(
    out: &'a mpsc::Sender<ServerMsg>,
    cancel: &CancellationToken,
    wait: Duration,
) -> Option<mpsc::Permit<'a, ServerMsg>> {
    tokio::select! {
        biased;
        () = cancel.cancelled() => None,
        r = tokio::time::timeout(wait, out.reserve()) => r.ok().and_then(Result::ok),
    }
}

#[derive(Default)]
struct Inner {
    convs: HashMap<String, Conversation>,
    next_turn: u64,
    next_confirm: u64,
}

impl Inner {
    /// The conversation `conv`, if its running turn is `turn`.
    fn turn_mut(&mut self, conv: &str, turn: u64) -> Option<&mut Turn> {
        self.convs
            .get_mut(conv)
            .and_then(|c| c.turn.as_mut())
            .filter(|t| t.id == turn)
    }

    /// Drops the least recently used idle conversation when there are [`MAX_CONVS`];
    /// returns it, for the memory writer.
    fn evict(&mut self) -> Option<Conversation> {
        if self.convs.len() < MAX_CONVS {
            return None;
        }
        let oldest = self
            .convs
            .values()
            .filter(|c| c.turn.is_none())
            .min_by_key(|c| c.last_used)
            .map(|c| c.id.clone());
        self.convs.remove(&oldest?)
    }
}

/// Routes `ask`/`answer`/`cancel`/`end` to conversations; everything else goes to
/// [`BasicHandler`].
pub struct ConversationManager {
    basic: BasicHandler,
    state: Rc<State>,
    agent: Rc<AgentCtx>,
    inner: Rc<RefCell<Inner>>,
}

impl ConversationManager {
    /// Manager over the shared state and agent context.
    #[must_use]
    pub fn new(state: Rc<State>, agent: Rc<AgentCtx>) -> Self {
        Self {
            basic: BasicHandler::new(state.clone()),
            state,
            agent,
            inner: Rc::default(),
        }
    }

    /// Cancels every turn, queues every conversation a model served for the memory writer
    /// (waiting up to 2 s), waits up to `wait` for act and confirm-tier calls already running
    /// to finish, then shuts every tool down. Cancel the writer first. Call before dropping
    /// the `LocalSet`.
    pub async fn shutdown(&self, wait: Duration) {
        let convs: Vec<Conversation> = self
            .inner
            .borrow_mut()
            .convs
            .drain()
            .map(|(_, mut c)| {
                c.cancel_turn();
                c
            })
            .collect();
        let now = Timestamp::now();
        let jobs: Vec<Job> = convs.iter().filter_map(|c| c.job(now)).collect();
        let queue = enqueue(&self.agent.memory, &self.state.writer_wake, jobs);
        if tokio::time::timeout(QUEUE_WAIT, queue).await.is_err() {
            tracing::warn!("memory: queueing conversations at shutdown timed out");
        }
        if tokio::time::timeout(wait, self.agent.inflight.idle())
            .await
            .is_err()
        {
            tracing::warn!(
                running = self.agent.inflight.count(),
                "actions still running at shutdown"
            );
        }
        self.agent.tools.shutdown(&self.agent.tool_ctx).await;
    }

    /// Queues `c` for the memory writer when a model served one of its turns, then wakes the
    /// writer. The insert runs in a task on the `LocalSet`, so this never awaits.
    pub fn queue(&self, c: &Conversation) {
        let Some(job) = c.job(Timestamp::now()) else {
            return;
        };
        let memory = self.agent.memory.clone();
        let wake = self.state.writer_wake.clone();
        tokio::task::spawn_local(async move { enqueue(&memory, &wake, vec![job]).await });
    }

    fn ask(&self, client: ClientId, conv: String, text: String, out: mpsc::Sender<ServerMsg>) {
        let running = Running::enter(&self.state);
        let (id, cancel, history, evicted) = {
            let mut inner = self.inner.borrow_mut();
            let evicted = if inner.convs.contains_key(&conv) {
                None
            } else {
                inner.evict()
            };
            inner.next_turn += 1;
            let id = inner.next_turn;
            let c = inner
                .convs
                .entry(conv.clone())
                .or_insert_with(|| Conversation::new(conv.clone()));
            // Barge-in: the old turn is cancelled before the new one exists.
            c.cancel_turn();
            let cancel = CancellationToken::new();
            c.turn = Some(Turn {
                cancel: cancel.clone(),
                pending: None,
                id,
                client,
            });
            c.last_used = Instant::now();
            (id, cancel, c.history.clone(), evicted)
        };
        if let Some(c) = evicted {
            self.queue(&c);
        }
        let task = TurnTask {
            _running: running,
            inner: self.inner.clone(),
            agent: self.agent.clone(),
            state: self.state.clone(),
            conv,
            id,
        };
        let span = tracing::info_span!(
            "turn",
            conv = %task.conv,
            rounds = field::Empty,
            served_by = field::Empty,
            total_ms = field::Empty,
            model_ms = field::Empty,
            tool_ms = field::Empty,
            overhead_ms = field::Empty,
        );
        tokio::task::spawn_local(task.run(text, history, out, cancel).instrument(span));
    }
}

/// Queues `jobs` for the memory writer and wakes it.
async fn enqueue(memory: &Memory, wake: &Notify, jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    let now = Timestamp::now();
    let res = memory
        .with_writer(move |s, _| {
            let mut queued = 0;
            for j in &jobs {
                queued += usize::from(s.enqueue(j, None, now)?.is_some());
            }
            Ok(queued)
        })
        .await;
    match res {
        Ok(queued) => {
            tracing::info!(queued, "memory: conversations queued");
            wake.notify_one();
        }
        Err(MemoryError::Disabled) => tracing::debug!("memory: off; nothing queued"),
        Err(e) => tracing::warn!(error = %e, "memory: queueing a conversation failed"),
    }
}

/// Counts a turn in [`State::turns_running`] while held; entering wakes
/// [`State::turn_started`] waiters, so a local memory write yields to the turn.
struct Running(Rc<State>);

impl Running {
    fn enter(state: &Rc<State>) -> Self {
        state.turns_running.set(state.turns_running.get() + 1);
        state.turn_started.notify_waiters();
        Running(state.clone())
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let n = &self.0.turns_running;
        n.set(n.get().saturating_sub(1));
    }
}

struct TurnTask {
    /// Held for the turn's life, on every exit path.
    _running: Running,
    inner: Rc<RefCell<Inner>>,
    agent: Rc<AgentCtx>,
    state: Rc<State>,
    conv: String,
    id: u64,
}

impl TurnTask {
    /// Clears the conversation's turn slot if it still holds this turn.
    fn release(&self) {
        let mut inner = self.inner.borrow_mut();
        if let Some(c) = inner.convs.get_mut(&self.conv)
            && c.turn.as_ref().is_some_and(|t| t.id == self.id)
        {
            c.turn = None;
        }
    }

    async fn run(
        self,
        text: String,
        mut history: std::collections::VecDeque<serde_json::Value>,
        out: mpsc::Sender<ServerMsg>,
        cancel: CancellationToken,
    ) {
        let confirm = || {
            let (tx, rx) = oneshot::channel();
            let mut inner = self.inner.borrow_mut();
            inner.next_confirm += 1;
            let cid = inner.next_confirm;
            // A turn already gone drops `tx`, which reads as no.
            if let Some(t) = inner.turn_mut(&self.conv, self.id) {
                t.pending = Some((cid, tx));
            }
            (cid, rx)
        };
        let res = run_turn(
            &self.agent,
            &mut history,
            &text,
            &out,
            &self.conv,
            cancel.clone(),
            &confirm,
        )
        .await;
        if matches!(res, Err(TurnError::Cancelled)) {
            self.release();
            return;
        }
        // Reserve first so the ownership check and the send happen without a yield between.
        let Some(permit) = reserve_bounded(&out, &cancel, RESERVE_WAIT).await else {
            self.release();
            return;
        };
        {
            let mut inner = self.inner.borrow_mut();
            if cancel.is_cancelled() || inner.turn_mut(&self.conv, self.id).is_none() {
                return;
            }
            if let Some(c) = inner.convs.get_mut(&self.conv) {
                c.turn = None;
                if let Ok(r) = &res {
                    c.history = history;
                    c.record_turn(r.served_by != ServedBy::Fast);
                }
            }
        }
        let span = tracing::Span::current();
        match res {
            Ok(r) => {
                let key = match r.served_by {
                    ServedBy::Fast => "fast",
                    ServedBy::Local => "local",
                    ServedBy::Cpa => "cpa",
                };
                *self
                    .state
                    .served
                    .borrow_mut()
                    .entry(key.to_owned())
                    .or_default() += 1;
                span.record("rounds", r.timings.rounds);
                span.record("served_by", key);
                span.record("total_ms", r.timings.total_ms);
                span.record("model_ms", r.model_ms);
                span.record("tool_ms", r.tool_ms);
                span.record("overhead_ms", r.timings.overhead_ms);
                tracing::info!("turn done");
                permit.send(ServerMsg::Done {
                    conv: self.conv,
                    text: r.text,
                    served_by: r.served_by,
                    timings: r.timings,
                });
            }
            Err(e) => {
                tracing::info!(error = ?e, "turn failed");
                permit.send(ServerMsg::Error {
                    conv: Some(self.conv),
                    message: e.to_string(),
                });
            }
        }
    }
}

impl Handler for ConversationManager {
    fn on_msg(&self, client: ClientId, msg: ClientMsg, out: mpsc::Sender<ServerMsg>) {
        match msg {
            ClientMsg::Ask { conv, text, .. } => self.ask(client, conv, text, out),
            ClientMsg::Answer {
                conv,
                confirm_id,
                yes,
            } => {
                let mut inner = self.inner.borrow_mut();
                let turn = inner.convs.get_mut(&conv).and_then(|c| c.turn.as_mut());
                if let Some(t) = turn
                    && t.pending.as_ref().is_some_and(|(id, _)| *id == confirm_id)
                    && let Some((_, tx)) = t.pending.take()
                {
                    let _ = tx.send(yes);
                }
            }
            ClientMsg::Cancel { conv } => {
                if let Some(c) = self.inner.borrow_mut().convs.get_mut(&conv) {
                    c.cancel_turn();
                }
            }
            ClientMsg::End { conv } => {
                let removed = self.inner.borrow_mut().convs.remove(&conv);
                if let Some(mut c) = removed {
                    c.cancel_turn();
                    self.queue(&c);
                }
                self.agent.tools.end_conversation();
            }
            other => self.basic.on_msg(client, other, out),
        }
    }

    fn on_disconnect(&self, client: ClientId) {
        for c in self.inner.borrow_mut().convs.values_mut() {
            if c.turn.as_ref().is_some_and(|t| t.client == client) {
                c.cancel_turn();
            }
        }
        self.basic.on_disconnect(client);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::Inflight;
    use crate::config::{Config, Paths};
    use crate::llm::{Client, Router};
    use crate::tools::testing::ShutdownProbe;
    use crate::tools::{FakeRunner, Registry, test_ctx};

    #[tokio::test]
    async fn shutdown_runs_all() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let config = Config::default();
        let tools = Registry::new(vec![Box::new(ShutdownProbe {
            log: log.clone(),
            name: "browser",
            fail: false,
            hang: false,
        })]);
        let router = Router::new(Client::new().unwrap(), config.llm.clone());
        let ctx = test_ctx(Rc::new(FakeRunner::new()));
        let agent = Rc::new(AgentCtx::new(router, tools, ctx, &config));
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k".into(),
            runtime: "/r".into(),
        };
        let mgr = ConversationManager::new(Rc::new(State::new(config, paths)), agent.clone());
        let busy = Inflight::enter(&agent.inflight);
        let l = log.clone();
        let drain = async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            l.borrow_mut().push("drained");
            drop(busy);
        };
        tokio::join!(mgr.shutdown(Duration::from_secs(5)), drain);
        assert_eq!(*log.borrow(), ["drained", "browser"]);
        // A drain that times out still shuts the tools down.
        let _stuck = Inflight::enter(&agent.inflight);
        mgr.shutdown(Duration::from_millis(10)).await;
        assert_eq!(*log.borrow(), ["drained", "browser", "browser"]);
    }

    #[tokio::test]
    async fn end_tells_the_tools() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let config = Config::default();
        let tools = Registry::new(vec![Box::new(ShutdownProbe {
            log: log.clone(),
            name: "browser",
            fail: false,
            hang: false,
        })]);
        let router = Router::new(Client::new().unwrap(), config.llm.clone());
        let ctx = test_ctx(Rc::new(FakeRunner::new()));
        let agent = Rc::new(AgentCtx::new(router, tools, ctx, &config));
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k".into(),
            runtime: "/r".into(),
        };
        let mgr = ConversationManager::new(Rc::new(State::new(config, paths)), agent);
        let (tx, _rx) = mpsc::channel(4);
        mgr.on_msg(ClientId(1), ClientMsg::End { conv: "c1".into() }, tx);
        assert_eq!(*log.borrow(), ["end"]);
    }

    fn msg() -> ServerMsg {
        ServerMsg::Error {
            conv: None,
            message: "x".into(),
        }
    }

    #[tokio::test]
    async fn reserve_gives_up_on_a_full_queue() {
        let (tx, _rx) = mpsc::channel(1);
        tx.send(msg()).await.unwrap();
        let cancel = CancellationToken::new();
        let t0 = Instant::now();
        let got = reserve_bounded(&tx, &cancel, Duration::from_millis(50)).await;
        assert!(got.is_none() && t0.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn reserve_stops_on_cancel_and_on_closed_queue() {
        let (tx, rx) = mpsc::channel(1);
        tx.send(msg()).await.unwrap();
        let cancel = CancellationToken::new();
        let c = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            c.cancel();
        });
        let t0 = Instant::now();
        assert!(
            reserve_bounded(&tx, &cancel, Duration::from_secs(30))
                .await
                .is_none()
        );
        assert!(t0.elapsed() < Duration::from_secs(2));
        drop(rx);
        let fresh = CancellationToken::new();
        assert!(
            reserve_bounded(&tx, &fresh, Duration::from_secs(30))
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn reserve_succeeds_with_room() {
        let (tx, _rx) = mpsc::channel(1);
        let cancel = CancellationToken::new();
        let p = reserve_bounded(&tx, &cancel, Duration::from_secs(1)).await;
        assert!(p.is_some());
    }
}
