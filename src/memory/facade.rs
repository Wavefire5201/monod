//! [`Memory`]: monod's async face of the store. Every SQLite and embedding job runs on
//! `spawn_blocking` under ruling N6, since the runtime has only two blocking threads and
//! M2's tools share them:
//! - a job takes its connection's `tokio` lock on the main thread and moves the guard into
//!   `spawn_blocking`, so waiting for a lock never holds a pool thread;
//! - recall uses its own read-only connection, has a [`RECALL_DEADLINE`], and runs one at a
//!   time: while one is queued or running, the next returns nothing at once;
//! - background work (remember, its embed, forget, backfill, and later the writer) goes
//!   through the writer connection's lock, so it runs one job at a time;
//! - the embedder loads on its own thread ([`EmbedderSlot`]).
//!
//! So memory holds at most both pool threads: one reader job (recall, search or profile)
//! and one writer job. It never holds two of either kind.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use jiff::Timestamp;
use tokio::sync::Mutex;

use super::embed::{
    BACKFILL_BATCH, Embedder, EmbedderSlot, HashEmbedder, IDLE_UNLOAD, POTION, Potion, Vector,
    model_dir, model_present, system_mem_available_mb,
};
use super::recall::{Hit, RecallOpts, TOKEN_CAP, recall, render};
use super::secrets::looks_secret;
use super::{FactKind, MemoryError, NewFact, Store};
use crate::config::{Config, Paths};

/// How long a turn waits for recall before it goes on without memories.
pub const RECALL_DEADLINE: Duration = Duration::from_millis(150);

/// A turn's recalled memories.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Recalled {
    /// Rendered fact lines for the context block; empty on a miss, error or deadline.
    pub lines: Vec<String>,
    /// How long the turn waited, in ms; `None` when no recall ran (memory off, or the last
    /// recall still running).
    pub ms: Option<u32>,
}

/// Whether memory is working, for `status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryState {
    /// The database is open.
    On,
    /// Memory wasn't set up (tests, evals).
    Off,
    /// The database failed to open, with the error's kind; `tick` retries.
    Disabled(&'static str),
}

impl MemoryState {
    /// `"on"`, `"off"` or `"disabled: <kind>"`.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::On => "on".into(),
            Self::Off => "off".into(),
            Self::Disabled(kind) => format!("disabled: {kind}"),
        }
    }
}

/// What `remember` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Remembered {
    /// A new fact with this id.
    Added(i64),
    /// The same text is already a valid fact with this id.
    Known(i64),
    /// It looks like a secret, so nothing was stored.
    Secret,
}

/// Long-term memory for monod, held in an `Rc` on the main thread.
pub struct Memory {
    /// `None` while memory is off. Cloned out before any `.await`, never borrowed across one.
    inner: RefCell<Option<Rc<Inner>>>,
    count: Rc<Cell<u64>>,
    state: Rc<Cell<MemoryState>>,
    /// Where to reopen a database that failed to open, and whether to use the test embedder.
    reopen: Option<(Paths, bool)>,
}

/// Two connections to `memory.db` and its valid fact count.
type Opened = (Store, Store, u64);

/// Opens the writer, then the read-only connection, and counts the valid facts.
fn open_stores(paths: &Paths) -> Result<Opened, MemoryError> {
    let path = paths.state.join("memory.db");
    let writer = Store::open(&path)?;
    let reader = Store::open_reader(&path)?;
    let count = writer.count_valid()?;
    Ok((writer, reader, count))
}

/// The lazily loaded embedder for `open`.
fn embedder_slot(paths: &Paths, fake: bool) -> (EmbedderSlot, Option<PathBuf>) {
    let dir = model_dir(paths, POTION.name);
    let loader: super::embed::Loader = if fake {
        Box::new(|| Ok(Arc::new(HashEmbedder) as Arc<dyn Embedder>))
    } else {
        let dir = dir.clone();
        Box::new(move || Ok(Arc::new(Potion::load(&dir)?) as Arc<dyn Embedder>))
    };
    let slot = EmbedderSlot::new(loader, Box::new(system_mem_available_mb), IDLE_UNLOAD);
    (slot, (!fake).then_some(dir))
}

struct Inner {
    /// Writes and background work. Its lock serialises memory's background jobs.
    writer: Arc<Mutex<Store>>,
    /// Recall and reads; the same connection as `writer` for an in-memory store.
    reader: Arc<Mutex<Store>>,
    /// No slot: recall is keyword-only.
    slot: Option<EmbedderSlot>,
    /// The `potion-base-8M` directory; `None` for the test embedder.
    model_dir: Option<PathBuf>,
    /// Its files were missing at the last look: recall is keyword-only until they appear.
    model_missing: Cell<bool>,
    /// Set while a recall job is queued or running.
    recalling: Arc<AtomicBool>,
}

/// Clears the recall flag when dropped: when the job ends, or when it never started.
struct Busy(Arc<AtomicBool>);

impl Busy {
    fn claim(flag: &Arc<AtomicBool>) -> Option<Busy> {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Busy(Arc::clone(flag)))
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn ms(d: Duration) -> u32 {
    u32::try_from(d.as_millis()).unwrap_or(u32::MAX)
}

/// Runs `f` on the blocking pool.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, MemoryError> + Send + 'static,
) -> Result<T, MemoryError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|_| MemoryError::Db("memory job panicked".into()))?
}

/// Embeds up to [`BACKFILL_BATCH`] valid facts lacking a vector from `emb`; returns how many
/// it stored.
fn backfill_batch(store: &mut Store, emb: &dyn Embedder) -> Result<usize, MemoryError> {
    let batch = store.missing_vecs(emb.name(), BACKFILL_BATCH)?;
    if batch.is_empty() {
        return Ok(0);
    }
    let texts: Vec<&str> = batch.iter().map(|(_, t)| t.as_str()).collect();
    let vecs = emb.embed(&texts);
    if vecs.len() != batch.len() {
        return Err(MemoryError::Model(format!(
            "{} vectors for {} texts",
            vecs.len(),
            batch.len()
        )));
    }
    let rows: Vec<(i64, Vector)> = batch.iter().map(|(id, _)| *id).zip(vecs).collect();
    store.put_vecs(emb.name(), &rows)
}

impl Memory {
    /// Memory that stores nothing and recalls nothing: tools say it isn't available.
    #[must_use]
    pub fn disabled() -> Memory {
        Memory {
            inner: RefCell::new(None),
            count: Rc::default(),
            state: Rc::new(Cell::new(MemoryState::Off)),
            reopen: None,
        }
    }

    fn make_inner(
        writer: Store,
        reader: Option<Store>,
        slot: Option<EmbedderSlot>,
        model_dir: Option<PathBuf>,
    ) -> Rc<Inner> {
        let writer = Arc::new(Mutex::new(writer));
        let reader = reader.map_or_else(|| Arc::clone(&writer), |r| Arc::new(Mutex::new(r)));
        let model_missing = model_dir
            .as_ref()
            .is_some_and(|d| !model_present(d, &POTION));
        if model_missing {
            tracing::info!(
                "memory: no embedding model, so recall is keyword-only; run monoctl memory fetch-model"
            );
        }
        Rc::new(Inner {
            writer,
            reader,
            slot,
            model_missing: Cell::new(model_missing),
            model_dir,
            recalling: Arc::default(),
        })
    }

    /// Memory over an open writer connection (and optionally a separate reader).
    fn with(writer: Store, reader: Option<Store>, slot: Option<EmbedderSlot>) -> Memory {
        let count = writer.count_valid().unwrap_or_else(|e| {
            tracing::warn!(error = %e, "memory: cannot count facts");
            0
        });
        let m = Memory::disabled();
        m.install(Memory::make_inner(writer, reader, slot, None), count);
        m
    }

    /// Switches memory on over `inner`.
    fn install(&self, inner: Rc<Inner>, count: u64) {
        *self.inner.borrow_mut() = Some(inner);
        self.count.set(count);
        self.set_state(MemoryState::On);
    }

    /// Records `state`, logging only when it changes.
    fn set_state(&self, state: MemoryState) {
        if self.state.replace(state) == state {
            return;
        }
        match state {
            MemoryState::On => tracing::info!(facts = self.count.get(), "memory: on"),
            MemoryState::Off => tracing::info!("memory: off"),
            MemoryState::Disabled(kind) => {
                tracing::error!(kind, "memory: cannot open the database; memory is off");
            }
        }
    }

    /// Opens `memory.db` in the state directory, with a second read-only connection for
    /// recall. The embedder is `potion-base-8M` from the model cache, or with
    /// `[test] fake_embedder` the hash test embedder; both load lazily.
    ///
    /// # Errors
    /// The database can't be made private, opened or migrated.
    pub fn open(paths: &Paths, cfg: &Config) -> Result<Memory, MemoryError> {
        let (writer, reader, count) = open_stores(paths)?;
        let fake = cfg.test.fake_embedder == Some(true);
        let (slot, dir) = embedder_slot(paths, fake);
        let m = Memory {
            reopen: Some((paths.clone(), fake)),
            ..Memory::disabled()
        };
        m.install(
            Memory::make_inner(writer, Some(reader), Some(slot), dir),
            count,
        );
        Ok(m)
    }

    /// [`Memory::open`], or when that fails, memory that is off, reports the error's kind in
    /// `status` and retries on every `tick` (ruling N5).
    #[must_use]
    pub fn open_or_disabled(paths: &Paths, cfg: &Config) -> Memory {
        Memory::open(paths, cfg).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "memory: open failed");
            let m = Memory {
                reopen: Some((paths.clone(), cfg.test.fake_embedder == Some(true))),
                ..Memory::disabled()
            };
            m.set_state(MemoryState::Disabled(e.kind()));
            m
        })
    }

    /// An in-memory store with keyword-only recall, for tests and evals;
    /// [`Memory::disabled`] if SQLite fails.
    #[must_use]
    pub fn in_memory() -> Memory {
        match Store::open_in_memory() {
            Ok(s) => Memory::with(s, None, None),
            Err(e) => {
                tracing::warn!(error = %e, "memory: in-memory store failed");
                Memory::disabled()
            }
        }
    }

    /// Memory over `store` (also used for recall) and `slot`, for tests.
    #[doc(hidden)]
    #[must_use]
    pub fn from_parts(store: Store, slot: EmbedderSlot) -> Memory {
        Memory::with(store, None, Some(slot))
    }

    /// The lock recall takes, for tests that hold it.
    #[doc(hidden)]
    #[must_use]
    pub fn reader_lock(&self) -> Option<Arc<Mutex<Store>>> {
        self.inner().ok().map(|i| Arc::clone(&i.reader))
    }

    /// Whether memory is available.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.inner.borrow().is_some()
    }

    /// Whether memory is on, shared with `status`.
    #[must_use]
    pub fn state(&self) -> Rc<Cell<MemoryState>> {
        Rc::clone(&self.state)
    }

    fn inner(&self) -> Result<Rc<Inner>, MemoryError> {
        self.inner.borrow().clone().ok_or(MemoryError::Disabled)
    }

    /// The embedder for a query: starts a load when there is none yet and returns `None`
    /// meanwhile, so recall is keyword-only while it loads.
    fn embedder(inner: &Inner) -> Option<Arc<dyn Embedder>> {
        if inner.model_missing.get() {
            return None;
        }
        inner.slot.as_ref()?.get()
    }

    /// Facts for the context block. Waits at most [`RECALL_DEADLINE`]; on a deadline or an
    /// error the lines are empty and a warning (with no text) is logged. `ms` is the wait.
    pub async fn recall(&self, text: &str, now: &jiff::Zoned) -> Recalled {
        let Ok(inner) = self.inner() else {
            return Recalled::default();
        };
        let started = Instant::now();
        let Some(busy) = Busy::claim(&inner.recalling) else {
            tracing::debug!("memory: the last recall is still running; none this turn");
            return Recalled::default();
        };
        let emb = Self::embedder(&inner);
        let reader = Arc::clone(&inner.reader);
        let query = text.to_owned();
        let opts = RecallOpts::new(now.timestamp());
        let tz = now.time_zone().clone();
        let deadline = started + RECALL_DEADLINE;
        let job = async move {
            let store = reader.lock_owned().await;
            blocking(move || {
                let _busy = busy;
                // Queued behind other blocking work past the deadline: no one is waiting.
                if Instant::now() >= deadline {
                    return Ok(None);
                }
                let hits = recall(&store, emb.as_deref(), &query, &opts)?;
                Ok(Some(render(&hits, &tz, TOKEN_CAP)))
            })
            .await
        };
        let res = tokio::time::timeout(RECALL_DEADLINE, job).await;
        let ms = ms(started.elapsed());
        let lines = match res {
            Ok(Ok(Some(lines))) => lines,
            Ok(Ok(None)) | Err(_) => {
                tracing::warn!(ms, "memory: recall missed its deadline");
                Vec::new()
            }
            Ok(Err(e)) => {
                tracing::warn!(error = %e, ms, "memory: recall failed");
                Vec::new()
            }
        };
        Recalled {
            lines,
            ms: Some(ms),
        }
    }

    /// The `k` facts most relevant to `query`, best first, with no token cap: callers that
    /// render them cap the rendering. Each search leg returns at most
    /// [`LEG`](super::recall::LEG) facts, so a large `k` can still come back short.
    ///
    /// # Errors
    /// Memory is disabled or SQLite fails.
    pub async fn search(&self, query: &str, k: usize) -> Result<Vec<Hit>, MemoryError> {
        let inner = self.inner()?;
        let emb = Self::embedder(&inner);
        let store = Arc::clone(&inner.reader).lock_owned().await;
        let query = query.to_owned();
        let opts = RecallOpts {
            k,
            token_cap: usize::MAX,
            ..RecallOpts::new(Timestamp::now())
        };
        blocking(move || recall(&store, emb.as_deref(), &query, &opts)).await
    }

    /// Stores `text` as a fact. Secret-looking text is refused first, then a valid fact with
    /// the same normalized text is returned as known. Returns once the fact is inserted; a new
    /// fact's vector follows in a detached job when the embedder is loaded and the writer is
    /// free, otherwise `tick` backfills it.
    ///
    /// # Errors
    /// Memory is disabled, the text is empty, too long or has control characters, or SQLite
    /// fails.
    pub async fn remember(&self, text: &str, kind: FactKind) -> Result<Remembered, MemoryError> {
        self.remember_in(text, kind, None).await
    }

    /// [`Memory::remember`] from conversation `conv`, kept as the fact's `source_conv` so a
    /// forget also blanks that conversation's episode.
    ///
    /// # Errors
    /// As [`Memory::remember`].
    pub async fn remember_in(
        &self,
        text: &str,
        kind: FactKind,
        conv: Option<String>,
    ) -> Result<Remembered, MemoryError> {
        let inner = self.inner()?;
        if looks_secret(text) {
            tracing::info!("memory: refused a secret-looking fact");
            return Ok(Remembered::Secret);
        }
        let mut store = Arc::clone(&inner.writer).lock_owned().await;
        let owned = text.to_owned();
        let (out, count) = blocking(move || {
            if let Some(id) = store.same_text(&owned)? {
                return Ok((Remembered::Known(id), None));
            }
            let fact = NewFact {
                text: owned,
                kind,
                valid_from: None,
                source_conv: conv,
            };
            let id = store.insert_fact(&fact, Timestamp::now())?;
            Ok((Remembered::Added(id), Some(store.count_valid()?)))
        })
        .await?;
        if let Some(n) = count {
            self.count.set(n);
        }
        if let Remembered::Added(id) = out {
            tracing::info!(id, "memory: remembered");
            Self::embed_later(&inner, id, text);
        } else {
            tracing::debug!(?out, "memory: remember");
        }
        Ok(out)
    }

    /// Embeds fact `id` in a second blocking job, not awaited, if the model is loaded and no
    /// other background job holds the writer. The job holds the writer lock until it ends.
    fn embed_later(inner: &Inner, id: i64, text: &str) {
        let Some(emb) = inner.slot.as_ref().and_then(EmbedderSlot::peek) else {
            return;
        };
        let Ok(mut store) = Arc::clone(&inner.writer).try_lock_owned() else {
            return;
        };
        let text = text.to_owned();
        // Detached: a JoinHandle dropped unawaited lets the job run to the end.
        drop(tokio::task::spawn_blocking(move || {
            let v = emb.embed(&[&text]);
            let res = match v.first() {
                Some(v) => store.put_vec(id, emb.name(), v),
                None => Err(MemoryError::Model("no vector".into())),
            };
            if let Err(e) = res {
                tracing::warn!(error = %e, id, "memory: embedding a new fact failed; backfill retries");
            }
        }));
    }

    /// Erases `ids` and their earlier versions (see [`Store::forget`]). Then, once no recall
    /// is reading, checkpoints the WAL again, since a read during the forget keeps the old
    /// text in the WAL.
    ///
    /// # Errors
    /// Memory is disabled or SQLite fails.
    pub async fn forget(&self, ids: Vec<i64>) -> Result<usize, MemoryError> {
        self.forget_checked(ids, None)
            .await
            .map(Option::unwrap_or_default)
    }

    /// [`Memory::forget`], but only if every fact in `ids` is still there, not forgotten, and
    /// replaced by the same fact as in `heads` (`None`: not replaced) as when it was named.
    /// The check and the erase run in one job under the writer lock. `None` when anything
    /// changed; then nothing is erased.
    ///
    /// # Errors
    /// Memory is disabled or SQLite fails.
    pub async fn forget_unchanged(
        &self,
        ids: Vec<i64>,
        heads: Vec<Option<i64>>,
    ) -> Result<Option<usize>, MemoryError> {
        self.forget_checked(ids, Some(heads)).await
    }

    async fn forget_checked(
        &self,
        ids: Vec<i64>,
        heads: Option<Vec<Option<i64>>>,
    ) -> Result<Option<usize>, MemoryError> {
        let inner = self.inner()?;
        let mut store = Arc::clone(&inner.writer).lock_owned().await;
        let done = blocking(move || {
            if let Some(heads) = heads {
                let facts = store.facts(&ids)?;
                let same = facts.len() == ids.len()
                    && heads.len() == ids.len()
                    && facts.iter().zip(&ids).zip(&heads).all(|((f, id), head)| {
                        f.id == *id && f.forgotten.is_none() && f.superseded_by == *head
                    });
                if !same {
                    return Ok(None);
                }
            }
            let n = store.forget(&ids, Timestamp::now())?;
            Ok(Some((n, store.count_valid()?)))
        })
        .await?;
        let Some((n, count)) = done else {
            tracing::info!("memory: forget refused, the facts changed");
            return Ok(None);
        };
        self.count.set(count);
        tracing::info!(n, "memory: forgot");
        if n > 0 && !Arc::ptr_eq(&inner.reader, &inner.writer) {
            // Reader first, as no other path holds the writer while waiting for the reader.
            let idle = Arc::clone(&inner.reader).lock_owned().await;
            let store = Arc::clone(&inner.writer).lock_owned().await;
            let done = blocking(move || {
                let _idle = idle;
                let busy: i64 =
                    store
                        .db()
                        .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))?;
                Ok(busy == 0)
            })
            .await;
            match done {
                Ok(true) => {}
                // Another process (monoctl) is reading; a later checkpoint clears it.
                Ok(false) => tracing::debug!("memory: checkpoint after forget still busy"),
                Err(e) => tracing::warn!(error = %e, "memory: checkpoint after forget failed"),
            }
        }
        Ok(Some(n))
    }

    /// How many earlier versions of `ids` (facts they superseded, directly or not, that are
    /// not themselves in `ids`) [`Memory::forget`] would erase with them.
    ///
    /// # Errors
    /// Memory is disabled or SQLite fails.
    pub async fn earlier_versions(&self, ids: &[i64]) -> Result<usize, MemoryError> {
        let inner = self.inner()?;
        let store = Arc::clone(&inner.reader).lock_owned().await;
        let ids = ids.to_vec();
        blocking(move || {
            let chain = store.chain_ids(&ids)?;
            Ok(chain.iter().filter(|id| !ids.contains(id)).count())
        })
        .await
    }

    /// Runs `f` on the blocking pool with the writer connection and the embedder if it is
    /// loaded (never starting a load): the memory writer's queue, input and apply work. The
    /// writer lock keeps it one background job at a time (rule c).
    ///
    /// # Errors
    /// Memory is disabled, or `f`'s error.
    pub async fn with_writer<T, F>(&self, f: F) -> Result<T, MemoryError>
    where
        T: Send + 'static,
        F: FnOnce(&mut Store, Option<&dyn Embedder>) -> Result<T, MemoryError> + Send + 'static,
    {
        let inner = self.inner()?;
        let emb = inner.slot.as_ref().and_then(EmbedderSlot::peek);
        let mut store = Arc::clone(&inner.writer).lock_owned().await;
        blocking(move || f(&mut store, emb.as_deref())).await
    }

    /// The stored profile rows; empty when disabled or on error.
    pub async fn profile_rows(&self) -> Vec<(String, String)> {
        let Ok(inner) = self.inner() else {
            return Vec::new();
        };
        let store = Arc::clone(&inner.reader).lock_owned().await;
        blocking(move || store.profile()).await.unwrap_or_else(|e| {
            tracing::warn!(error = %e, "memory: reading the profile failed");
            Vec::new()
        })
    }

    /// The valid fact count shown in `status`, kept current by writes and `tick`.
    #[must_use]
    pub fn facts_count(&self) -> Rc<Cell<u64>> {
        Rc::clone(&self.count)
    }

    /// Every minute from monod: retries a database that failed to open, unloads an idle
    /// embedder, notices a newly fetched model, backfills up to [`BACKFILL_BATCH`] missing
    /// vectors when the model is loaded, and refreshes the count.
    pub async fn tick(&self) {
        let Ok(inner) = self.inner() else {
            self.reopen().await;
            return;
        };
        if let Some(slot) = &inner.slot {
            slot.tick();
        }
        if inner.model_missing.get()
            && let Some(dir) = &inner.model_dir
            && model_present(dir, &POTION)
        {
            inner.model_missing.set(false);
            tracing::info!("memory: embedding model found");
        }
        // `peek`: background work must not keep an idle model loaded.
        let emb = inner.slot.as_ref().and_then(EmbedderSlot::peek);
        let mut store = Arc::clone(&inner.writer).lock_owned().await;
        let res = blocking(move || {
            let stored = match emb {
                Some(e) => backfill_batch(&mut store, e.as_ref())?,
                None => 0,
            };
            // A job another process ended (monoctl) leaves hashes nothing else clears.
            store.clear_spent_hashes()?;
            Ok((stored, store.count_valid()?))
        })
        .await;
        match res {
            Ok((stored, count)) => {
                if stored > 0 {
                    tracing::debug!(stored, "memory: backfilled vectors");
                }
                self.count.set(count);
            }
            Err(e) => tracing::warn!(error = %e, "memory: tick failed"),
        }
    }

    /// Tries to open a database that failed to open before. The open runs on the blocking
    /// pool, since a locked database waits out SQLite's busy timeout.
    async fn reopen(&self) {
        let Some((paths, fake)) = self.reopen.clone() else {
            return;
        };
        let opened = {
            let paths = paths.clone();
            blocking(move || open_stores(&paths)).await
        };
        match opened {
            Ok((writer, reader, count)) => {
                let (slot, dir) = embedder_slot(&paths, fake);
                self.install(
                    Memory::make_inner(writer, Some(reader), Some(slot), dir),
                    count,
                );
            }
            Err(e) => self.set_state(MemoryState::Disabled(e.kind())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Instant;

    use super::*;
    use crate::memory::NewFact;
    use crate::memory::embed::{Embedder, HashEmbedder, IDLE_UNLOAD};

    fn now() -> jiff::Zoned {
        "2026-12-10T15:04:00+00:00[Europe/Lisbon]".parse().unwrap()
    }

    fn hash_slot(loads: Arc<AtomicU32>) -> EmbedderSlot {
        EmbedderSlot::new(
            Box::new(move || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(HashEmbedder) as Arc<dyn Embedder>)
            }),
            Box::new(|| Some(4096)),
            IDLE_UNLOAD,
        )
    }

    fn seeded() -> Store {
        let mut s = Store::open_in_memory().unwrap();
        let t = now().timestamp();
        for text in [
            "The user's sister is Mei.",
            "Mei works as a nurse.",
            "The user lives in Lisbon.",
        ] {
            s.insert_fact(
                &NewFact {
                    text: text.into(),
                    kind: FactKind::Fact,
                    valid_from: None,
                    source_conv: None,
                },
                t,
            )
            .unwrap();
        }
        s
    }

    fn mem() -> Memory {
        Memory::from_parts(seeded(), hash_slot(Arc::default()))
    }

    /// The daemon's runtime shape: one thread, two blocking threads.
    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(2)
            .build()
            .unwrap()
    }

    /// Waits until the slot's background load has finished.
    async fn loaded(m: &Memory) {
        let inner = m.inner().unwrap();
        let slot = inner.slot.as_ref().unwrap();
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            let _ = slot.get();
            if slot.is_loaded() {
                return;
            }
            assert!(Instant::now() < end, "embedder never loaded");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[test]
    fn recall_finds_the_fact_in_time() {
        runtime().block_on(async {
            let m = mem();
            let r = m.recall("what's my sister's name", &now()).await;
            assert!(r.lines.iter().any(|l| l.contains("sister is Mei")), "{r:?}");
            assert!(r.ms.is_some(), "{r:?}");
        });
    }

    #[test]
    fn recall_deadline() {
        runtime().block_on(async {
            let m = mem();
            let lock = m.reader_lock().unwrap();
            let (held_tx, held_rx) = std::sync::mpsc::channel();
            let holder = std::thread::spawn(move || {
                let g = lock.blocking_lock();
                held_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_secs(2));
                drop(g);
            });
            held_rx.recv().unwrap();
            let t = Instant::now();
            let r = m.recall("what's my sister's name", &now()).await;
            // Only guards against waiting out the 2 s hold.
            assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
            assert!(r.lines.is_empty(), "{r:?}");
            assert!(r.ms.is_some_and(|ms| ms >= 150), "{r:?}");
            holder.join().unwrap();
        });
    }

    #[test]
    fn recall_deadline_with_the_pool_full() {
        runtime().block_on(async {
            let m = mem();
            let busy: Vec<_> = (0..2)
                .map(|_| tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_secs(2))))
                .collect();
            // Both blocking threads are taken before recall asks for one.
            tokio::time::sleep(Duration::from_millis(20)).await;
            let t = Instant::now();
            let r = m.recall("what's my sister's name", &now()).await;
            // Only guards against waiting out the 2 s hold.
            assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
            assert!(r.lines.is_empty(), "{r:?}");
            assert!(r.ms.is_some_and(|ms| ms >= 150), "{r:?}");
            for b in busy {
                b.await.unwrap();
            }
        });
    }

    #[test]
    fn one_recall_at_a_time() {
        runtime().block_on(async {
            let m = mem();
            let busy: Vec<_> = (0..2)
                .map(|_| {
                    tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_millis(600)))
                })
                .collect();
            tokio::time::sleep(Duration::from_millis(20)).await;
            // The first recall's job is still queued behind the sleeps after its deadline.
            let first = m.recall("sister", &now()).await;
            assert!(first.lines.is_empty() && first.ms.is_some(), "{first:?}");
            // The second is skipped, not timed.
            assert_eq!(m.recall("sister", &now()).await, Recalled::default());
            for b in busy {
                b.await.unwrap();
            }
            // Once the pool frees up, recall works again.
            let end = Instant::now() + Duration::from_secs(5);
            loop {
                if !m.recall("sister", &now()).await.lines.is_empty() {
                    break;
                }
                assert!(Instant::now() < end, "recall never recovered");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });
    }

    #[test]
    fn disabled_memory_is_empty_and_errors() {
        runtime().block_on(async {
            let m = Memory::disabled();
            assert!(!m.enabled());
            assert_eq!(m.state().get(), MemoryState::Off);
            assert_eq!(MemoryState::Off.label(), "off");
            assert_eq!(m.recall("sister", &now()).await, Recalled::default());
            assert_eq!(
                m.remember("The user likes tea.", FactKind::Preference)
                    .await
                    .unwrap_err(),
                MemoryError::Disabled
            );
            assert!(m.search("sister", 8).await.is_err());
            assert!(m.forget(vec![1]).await.is_err());
            assert!(m.profile_rows().await.is_empty());
            m.tick().await;
            assert_eq!(m.facts_count().get(), 0);
        });
    }

    #[test]
    fn in_memory_works_without_an_embedder() {
        runtime().block_on(async {
            let m = Memory::in_memory();
            assert!(m.enabled());
            let Remembered::Added(id) = m
                .remember("The user's sister is Mei.", FactKind::Fact)
                .await
                .unwrap()
            else {
                panic!("not added")
            };
            let r = m.recall("what's my sister's name", &now()).await;
            assert_eq!(r.lines.len(), 1, "{r:?}");
            assert_eq!(m.search("sister", 8).await.unwrap()[0].fact.id, id);
        });
    }

    #[test]
    fn remember_secret_known_added_and_count() {
        runtime().block_on(async {
            let m = mem();
            m.tick().await;
            let count = m.facts_count();
            assert_eq!(count.get(), 3);
            let key = format!("My api key is sk-{}", "a".repeat(40));
            assert_eq!(
                m.remember(&key, FactKind::Fact).await.unwrap(),
                Remembered::Secret
            );
            assert_eq!(count.get(), 3);
            let known = m
                .remember("the user's sister is mei", FactKind::Fact)
                .await
                .unwrap();
            assert!(matches!(known, Remembered::Known(_)), "{known:?}");
            let added = m
                .remember("The user likes green tea.", FactKind::Preference)
                .await
                .unwrap();
            assert!(matches!(added, Remembered::Added(_)), "{added:?}");
            assert_eq!(count.get(), 4);
            let all = m.search("green tea", 8).await.unwrap();
            assert!(
                all.iter()
                    .any(|h| h.fact.text == "The user likes green tea.")
            );
            assert!(m.remember("", FactKind::Fact).await.is_err());
        });
    }

    #[test]
    fn remember_embeds_when_loaded_and_tick_backfills() {
        runtime().block_on(async {
            let m = mem();
            let model = HashEmbedder.name().to_owned();
            let missing = |m: &Memory| {
                let w = Arc::clone(&m.inner().unwrap().writer);
                let model = model.clone();
                async move { w.lock().await.missing_vecs(&model, 100).unwrap().len() }
            };
            // Not loaded yet: remember stores no vector, and tick backfills nothing.
            m.remember("The user likes green tea.", FactKind::Preference)
                .await
                .unwrap();
            m.tick().await;
            assert_eq!(missing(&m).await, 4);
            loaded(&m).await;
            m.tick().await;
            assert_eq!(missing(&m).await, 0);
            m.remember("The user plays the cello.", FactKind::Fact)
                .await
                .unwrap();
            assert_eq!(missing(&m).await, 0);
        });
    }

    #[test]
    fn forget_erases_and_counts() {
        runtime().block_on(async {
            let m = mem();
            m.tick().await;
            let id = m.search("nurse", 8).await.unwrap()[0].fact.id;
            assert_eq!(m.forget(vec![id]).await.unwrap(), 1);
            assert_eq!(m.facts_count().get(), 2);
            assert!(m.search("nurse", 8).await.unwrap().is_empty());
            assert_eq!(m.forget(vec![id]).await.unwrap(), 0);
        });
    }

    #[test]
    fn earlier_versions_counts_the_chain() {
        runtime().block_on(async {
            let mut s = Store::open_in_memory().unwrap();
            let t = now().timestamp();
            let mut ins = |text: &str| {
                s.insert_fact(
                    &NewFact {
                        text: text.into(),
                        kind: FactKind::Fact,
                        valid_from: None,
                        source_conv: None,
                    },
                    t,
                )
                .unwrap()
            };
            let porto = ins("The user lived in Porto.");
            let braga = ins("The user lived in Braga.");
            let lisbon = ins("The user lives in Lisbon.");
            let mei = ins("The user's sister is Mei.");
            s.supersede(porto, braga, t).unwrap();
            s.supersede(braga, lisbon, t).unwrap();
            let m = Memory::from_parts(s, hash_slot(Arc::default()));
            assert_eq!(m.earlier_versions(&[lisbon]).await.unwrap(), 2);
            // Named ones aren't counted twice.
            assert_eq!(m.earlier_versions(&[lisbon, braga]).await.unwrap(), 1);
            assert_eq!(m.earlier_versions(&[mei]).await.unwrap(), 0);
            // The count is what forget erases besides the facts named.
            let earlier = m.earlier_versions(&[braga]).await.unwrap();
            assert_eq!(m.forget(vec![braga]).await.unwrap(), earlier + 1);
            assert_eq!(m.earlier_versions(&[lisbon]).await.unwrap(), 0);
            assert!(
                Memory::disabled()
                    .earlier_versions(&[lisbon])
                    .await
                    .is_err()
            );
        });
    }

    #[test]
    fn forget_unchanged_checks_before_erasing() {
        runtime().block_on(async {
            let m = mem();
            let hits = m.search("Mei", 8).await.unwrap();
            let ids: Vec<i64> = hits.iter().map(|h| h.fact.id).collect();
            let heads: Vec<Option<i64>> = hits.iter().map(|h| h.fact.superseded_by).collect();
            assert_eq!(ids.len(), 2);
            // A head that moved on refuses the whole forget.
            let mut moved = heads.clone();
            moved[0] = Some(999);
            assert_eq!(m.forget_unchanged(ids.clone(), moved).await.unwrap(), None);
            assert_eq!(m.search("Mei", 8).await.unwrap().len(), 2);
            assert_eq!(
                m.forget_unchanged(ids.clone(), heads.clone())
                    .await
                    .unwrap(),
                Some(2)
            );
            // Already forgotten: changed.
            assert_eq!(m.forget_unchanged(ids, heads).await.unwrap(), None);
        });
    }

    #[test]
    fn forget_checkpoints_once_readers_are_idle() {
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths {
            config: dir.path().join("config"),
            state: dir.path().join("state"),
            cache: dir.path().join("cache"),
            runtime: dir.path().join("run"),
        };
        let wal = paths.state.join("memory.db-wal");
        let text = "The user's locker code is behind the blue door.";
        runtime().block_on(async {
            let m = Memory::open(&paths, &Config::default()).unwrap();
            let Remembered::Added(id) = m.remember(text, FactKind::Fact).await.unwrap() else {
                panic!("not added")
            };
            let before = std::fs::read(&wal).unwrap();
            assert!(before.windows(text.len()).any(|w| w == text.as_bytes()));
            // A long read when forget's own checkpoint runs.
            let reader = m.reader_lock().unwrap();
            let g = reader.lock_owned().await;
            g.db().execute_batch("BEGIN").unwrap();
            let n: i64 = g
                .db()
                .query_row("SELECT count(*) FROM facts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(n, 1);
            // Longer than the writer's 2 s busy timeout, so forget's own checkpoint gives up.
            let release = async move {
                tokio::time::sleep(Duration::from_millis(2300)).await;
                g.db().execute_batch("COMMIT").unwrap();
                drop(g);
            };
            let (n, ()) = tokio::join!(m.forget(vec![id]), release);
            assert_eq!(n.unwrap(), 1);
            // Read while the connections are open: closing the last one removes the WAL.
            let bytes = std::fs::read(&wal).unwrap();
            assert!(
                !bytes.windows(text.len()).any(|w| w == text.as_bytes()),
                "the WAL still holds the text ({} bytes)",
                bytes.len()
            );
        });
    }

    #[test]
    fn open_counts_and_reads_profile() {
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths {
            config: dir.path().join("config"),
            state: dir.path().join("state"),
            cache: dir.path().join("cache"),
            runtime: dir.path().join("run"),
        };
        {
            std::fs::create_dir_all(&paths.state).unwrap();
            let mut s = Store::open(&paths.state.join("memory.db")).unwrap();
            let t = now().timestamp();
            s.set_profile("people", Some("Sister Mei"), t).unwrap();
            s.insert_fact(
                &NewFact {
                    text: "The user's sister is Mei.".into(),
                    kind: FactKind::Fact,
                    valid_from: None,
                    source_conv: None,
                },
                t,
            )
            .unwrap();
        }
        runtime().block_on(async {
            let m = Memory::open(&paths, &Config::default()).unwrap();
            assert_eq!(m.facts_count().get(), 1);
            assert_eq!(
                m.profile_rows().await,
                [("people".to_owned(), "Sister Mei".to_owned())]
            );
            let r = m.recall("what's my sister's name", &now()).await;
            assert_eq!(r.lines.len(), 1, "{r:?}");
        });
    }

    /// An embedder that blocks until the test lets it go.
    struct Gated(std::sync::Mutex<std::sync::mpsc::Receiver<()>>);

    impl Embedder for Gated {
        fn name(&self) -> &'static str {
            "gated-test"
        }

        fn embed(&self, texts: &[&str]) -> Vec<Vector> {
            let _ = self.0.lock().unwrap().recv();
            HashEmbedder.embed(texts)
        }
    }

    #[test]
    fn remember_returns_before_the_embed() {
        runtime().block_on(async {
            let (go, wait) = std::sync::mpsc::channel();
            let gated: Arc<dyn Embedder> = Arc::new(Gated(std::sync::Mutex::new(wait)));
            let slot = EmbedderSlot::new(
                Box::new(move || Ok(Arc::clone(&gated))),
                Box::new(|| Some(4096)),
                IDLE_UNLOAD,
            );
            let m = Memory::from_parts(Store::open_in_memory().unwrap(), slot);
            loaded(&m).await;
            // Awaiting the embed would wait for `go` forever.
            let added = tokio::time::timeout(
                Duration::from_secs(5),
                m.remember("The user plays the cello.", FactKind::Fact),
            )
            .await
            .expect("remember waited for the embed")
            .unwrap();
            assert!(matches!(added, Remembered::Added(_)), "{added:?}");
            assert_eq!(m.facts_count().get(), 1);
            go.send(()).unwrap();
            let w = Arc::clone(&m.inner().unwrap().writer);
            let end = Instant::now() + Duration::from_secs(5);
            while !w
                .lock()
                .await
                .missing_vecs("gated-test", 10)
                .unwrap()
                .is_empty()
            {
                assert!(Instant::now() < end, "the vector never landed");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        });
    }

    #[test]
    fn a_locked_database_is_retried_by_tick() {
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths {
            config: dir.path().join("config"),
            state: dir.path().join("state"),
            cache: dir.path().join("cache"),
            runtime: dir.path().join("run"),
        };
        let path = paths.state.join("memory.db");
        drop(Store::open(&path).unwrap());
        let locker = rusqlite::Connection::open(&path).unwrap();
        locker
            .execute_batch("PRAGMA locking_mode = EXCLUSIVE; BEGIN EXCLUSIVE;")
            .unwrap();
        runtime().block_on(async {
            let m = Memory::open_or_disabled(&paths, &Config::default());
            let state = m.state();
            assert_eq!(state.get(), MemoryState::Disabled("busy"));
            assert_eq!(state.get().label(), "disabled: busy");
            assert!(!m.enabled());
            // Still locked: the tick's retry fails and memory stays off.
            m.tick().await;
            assert!(!m.enabled());
            locker.execute_batch("COMMIT").unwrap();
            drop(locker);
            m.tick().await;
            assert!(m.enabled());
            assert_eq!(state.get(), MemoryState::On);
            assert_eq!(state.get().label(), "on");
            assert!(matches!(
                m.remember("The user's sister is Mei.", FactKind::Fact)
                    .await
                    .unwrap(),
                Remembered::Added(_)
            ));
            assert_eq!(m.facts_count().get(), 1);
            let r = m.recall("what's my sister's name", &now()).await;
            assert_eq!(r.lines.len(), 1, "{r:?}");
        });
    }
}
