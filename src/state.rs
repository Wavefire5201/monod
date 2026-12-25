//! Shared daemon state.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::Instant;

use tokio::sync::{Notify, mpsc};

use crate::config::{Config, Paths};
use crate::memory::MemoryState;
use crate::protocol::{ServerMsg, StatusInfo};

/// Daemon state, held in an `Rc` on the single-threaded runtime.
///
/// Never hold a `RefCell` borrow across an `.await`.
pub struct State {
    /// Loaded configuration.
    pub config: Config,
    /// XDG directories.
    pub paths: Paths,
    /// Start time, for uptime.
    pub started: Instant,
    /// Turns served per backend.
    pub served: RefCell<BTreeMap<String, u64>>,
    /// Outgoing channels of connected clients.
    pub clients: RefCell<Vec<mpsc::Sender<ServerMsg>>>,
    /// The router's last `/slots` answer (see [`crate::llm::Router::slot_flag`]).
    pub slot_free: Rc<Cell<Option<bool>>>,
    /// Valid memory facts (see [`crate::memory::Memory::facts_count`]).
    pub memory_facts: Rc<Cell<u64>>,
    /// Whether memory is on (see [`crate::memory::Memory::state`]).
    pub memory_state: Rc<Cell<MemoryState>>,
    /// Turns running now; the memory writer waits for none on a `slots` provider.
    pub turns_running: Cell<usize>,
    /// Notified (`notify_waiters`) when a turn starts, so a writer call on a `slots`
    /// provider yields to it.
    pub turn_started: Notify,
    /// Wakes the memory writer when a job was queued.
    pub writer_wake: Rc<Notify>,
}

impl State {
    /// Fresh state with no clients and nothing served.
    #[must_use]
    pub fn new(config: Config, paths: Paths) -> Self {
        Self {
            config,
            paths,
            started: Instant::now(),
            served: RefCell::default(),
            clients: RefCell::default(),
            slot_free: Rc::default(),
            memory_facts: Rc::default(),
            memory_state: Rc::new(Cell::new(MemoryState::Off)),
            turns_running: Cell::new(0),
            turn_started: Notify::new(),
            writer_wake: Rc::default(),
        }
    }

    /// Reports `state` as `memory` in `status`.
    #[must_use]
    pub fn with_memory_state(mut self, state: Rc<Cell<MemoryState>>) -> Self {
        self.memory_state = state;
        self
    }

    /// Reports `count` as `memory_facts` in `status`.
    #[must_use]
    pub fn with_memory_count(mut self, count: Rc<Cell<u64>>) -> Self {
        self.memory_facts = count;
        self
    }

    /// Reports `flag` as `slot_free` in `status`.
    #[must_use]
    pub fn with_slot_flag(mut self, flag: Rc<Cell<Option<bool>>>) -> Self {
        self.slot_free = flag;
        self
    }

    /// Snapshot for `status`. `slot_free` is the last turn's `/slots` probe (false before the
    /// first), so `status` never waits on the model server.
    #[must_use]
    pub fn status_info(&self) -> StatusInfo {
        let llm = &self.config.llm;
        let model = llm
            .order
            .first()
            .and_then(|n| llm.providers.get(n))
            .map(|p| p.model.clone())
            .unwrap_or_default();
        StatusInfo {
            model,
            slot_free: self.slot_free.get().unwrap_or(false),
            memory_facts: self.memory_facts.get(),
            memory: self.memory_state.get().label(),
            rss_mb: rss_mb(),
            uptime_s: self.started.elapsed().as_secs(),
            served: self.served.borrow().clone(),
        }
    }

    /// Send to every connected client, dropping closed ones. Full queues skip the message.
    pub fn broadcast(&self, msg: &ServerMsg) {
        self.clients.borrow_mut().retain(|tx| {
            if tx.is_closed() {
                return false;
            }
            let _ = tx.try_send(msg.clone());
            true
        });
    }
}

/// Resident set size in MB from `/proc/self/status` (0 if unreadable).
#[must_use]
pub fn rss_mb() -> u32 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| parse_vmrss_kb(&s))
        .map_or(0, |kb| u32::try_from(kb / 1024).unwrap_or(u32::MAX))
}

fn parse_vmrss_kb(status: &str) -> Option<u64> {
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vmrss() {
        let s = "Name:\tmonod\nVmRSS:\t   20480 kB\nThreads:\t1\n";
        assert_eq!(parse_vmrss_kb(s), Some(20480));
        assert_eq!(parse_vmrss_kb("Name:\tx\n"), None);
    }

    #[test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    fn rss_is_nonzero() {
        assert!(rss_mb() > 0);
    }
}
