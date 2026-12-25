//! Embeddings (§11.4): the [`Embedder`] trait, the `potion-base-8M` static model, a hash
//! embedder for tests, verified model downloads, and [`EmbedderSlot`], which loads the model
//! lazily on its own thread and unloads it when idle.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use model2vec_rs::model::{StaticModel, TokenizerBackend};
use sha2::{Digest as _, Sha256};
use tokio::time::Instant;
use url::Url;

use super::{MemoryError, Store};
use crate::config::Paths;

/// Vector width.
pub const DIM: usize = 256;

/// One embedding, L2-normalised.
pub type Vector = [f32; DIM];

/// The embedder loads only with at least this much `MemAvailable`.
pub const MIN_RAM_MB: u64 = 1024;

/// How long a loaded model may go unused before [`EmbedderSlot::tick`] drops it.
pub const IDLE_UNLOAD: Duration = Duration::from_secs(600);

/// After a failed load, the next attempt waits at least this long.
pub const LOAD_RETRY: Duration = Duration::from_secs(600);

/// Facts embedded per [`backfill`] batch.
pub const BACKFILL_BATCH: usize = 64;

/// Where model files are fetched from.
pub const HF_BASE: &str = "https://huggingface.co";

/// Turns texts into vectors.
pub trait Embedder: Send + Sync {
    /// Stored with each vector; a vector from another name counts as missing.
    fn name(&self) -> &str;
    /// One L2-normalised vector per text, in order.
    fn embed(&self, texts: &[&str]) -> Vec<Vector>;
}

/// `potion-base-8M` through `model2vec-rs`, on the CPU.
pub struct Potion(StaticModel);

impl Potion {
    /// Loads the model from a local directory holding [`POTION`]'s files.
    ///
    /// # Errors
    /// [`MemoryError::Model`]: the files are missing or invalid, or the model isn't 256-d.
    pub fn load(dir: &Path) -> Result<Potion, MemoryError> {
        let model = StaticModel::from_pretrained(dir, None, Some(true), None)
            .map_err(|e| MemoryError::Model(format!("{e:#}")))?;
        if model.dim() != DIM {
            return Err(MemoryError::Model(format!(
                "{} dimensions, expected {DIM}",
                model.dim()
            )));
        }
        // The other backends `expect` on tokenizer errors, and release builds abort on panic.
        if model.tokenizer().backend() != TokenizerBackend::WordPiece {
            return Err(MemoryError::Model("tokenizer is not WordPiece".into()));
        }
        Ok(Potion(model))
    }
}

impl Embedder for Potion {
    fn name(&self) -> &str {
        POTION.name
    }

    /// One text at a time: the batch API would start the tokenizer's rayon pool, one
    /// thread per CPU, outside the runtime's thread cap.
    fn embed(&self, texts: &[&str]) -> Vec<Vector> {
        texts
            .iter()
            .map(|t| {
                let mut v = [0.0; DIM];
                for (o, x) in v.iter_mut().zip(self.0.encode_single(t)) {
                    *o = x;
                }
                normalized(v)
            })
            .collect()
    }
}

/// A deterministic embedder for tests: FNV-1a hashes of lowercase words and their character
/// trigrams, summed into signed buckets.
pub struct HashEmbedder;

impl Embedder for HashEmbedder {
    fn name(&self) -> &'static str {
        "hash-test"
    }

    fn embed(&self, texts: &[&str]) -> Vec<Vector> {
        texts.iter().map(|t| hash_vector(t)).collect()
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn hash_vector(text: &str) -> Vector {
    let mut v = [0.0; DIM];
    let mut add = |feature: &[u8]| {
        let h = fnv1a(feature);
        let i = usize::try_from(h % DIM as u64).unwrap_or(0);
        v[i] += if h >> 63 == 0 { 1.0 } else { -1.0 };
    };
    let lower = text.to_lowercase();
    for word in lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        add(word.as_bytes());
        let padded: Vec<char> = format!(" {word} ").chars().collect();
        for w in padded.windows(3) {
            add(w.iter().collect::<String>().as_bytes());
        }
    }
    normalized(v)
}

/// `v` scaled to unit length. A zero vector stays zero, and so does one with a NaN or
/// infinite component.
fn normalized(mut v: Vector) -> Vector {
    if !v.iter().all(|x| x.is_finite()) {
        return [0.0; DIM];
    }
    // f64, so squares of large components can't overflow.
    let n = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    if n > 0.0 {
        for x in &mut v {
            #[allow(clippy::cast_possible_truncation, reason = "|x / n| <= 1")]
            {
                *x = (f64::from(*x) / n) as f32;
            }
        }
    }
    v
}

/// One file of a pinned model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    /// File name inside the repo and the model directory.
    pub name: &'static str,
    /// Exact size in bytes.
    pub size: u64,
    /// Lowercase hex SHA-256.
    pub sha256: &'static str,
}

/// A model pinned to one repo revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    /// Directory name under `models/`, and the embedder name.
    pub name: &'static str,
    /// Hugging Face repo id.
    pub repo: &'static str,
    /// Git commit the files are fetched at.
    pub revision: &'static str,
    /// Every file the model needs.
    pub files: &'static [ModelFile],
}

/// `minishlab/potion-base-8M`, pinned.
pub const POTION: ModelSpec = ModelSpec {
    name: "potion-base-8M",
    repo: "minishlab/potion-base-8M",
    revision: "bf8b056651a2c21b8d2565580b8569da283cab23",
    files: &[
        ModelFile {
            name: "config.json",
            size: 202,
            sha256: "2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553",
        },
        ModelFile {
            name: "tokenizer.json",
            size: 683_666,
            sha256: "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
        },
        ModelFile {
            name: "model.safetensors",
            size: 30_236_760,
            sha256: "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
        },
    ],
};

/// `$XDG_CACHE_HOME/mono/models/<name>`.
#[must_use]
pub fn model_dir(paths: &Paths, name: &str) -> PathBuf {
    paths.cache.join("models").join(name)
}

/// Every file of `spec` exists in `dir` with its pinned size.
#[must_use]
pub fn model_present(dir: &Path, spec: &ModelSpec) -> bool {
    spec.files.iter().all(|f| {
        std::fs::metadata(dir.join(f.name)).is_ok_and(|m| m.is_file() && m.len() == f.size)
    })
}

/// Every file of `spec` exists in `dir` with its pinned size and SHA-256.
///
/// # Errors
/// A file exists but can't be read.
pub fn model_verified(dir: &Path, spec: &ModelSpec) -> Result<bool, MemoryError> {
    for f in spec.files {
        if !file_verified(&dir.join(f.name), f)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn io(what: &str, path: &Path, e: &std::io::Error) -> MemoryError {
    MemoryError::Io(format!("{what} {}: {e}", path.display()))
}

fn hex(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    digest.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// `path` has `f`'s size and SHA-256; a missing file is `false`.
fn file_verified(path: &Path, f: &ModelFile) -> Result<bool, MemoryError> {
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(io("opening", path, &e)),
    };
    let meta = file.metadata().map_err(|e| io("reading", path, &e))?;
    if !meta.is_file() || meta.len() != f.size {
        return Ok(false);
    }
    let mut hasher = Sha256::new();
    let mut buf = vec![0; 64 * 1024];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(io("reading", path, &e)),
        }
    }
    Ok(hex(&hasher.finalize()) == f.sha256)
}

/// `{base}/{repo}/resolve/{revision}/{file}`.
fn file_url(base: &Url, spec: &ModelSpec, f: &ModelFile) -> Result<Url, MemoryError> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| MemoryError::Invalid(format!("model base URL {base} has no path")))?
        .pop_if_empty()
        .extend(spec.repo.split('/'))
        .extend(["resolve", spec.revision, f.name]);
    Ok(url)
}

/// Numbers `.part` files within this process.
static PART_SEQ: AtomicU64 = AtomicU64::new(0);

/// Removes a `.part` file on drop unless it was renamed into place.
struct Part<'a>(&'a Path, bool);

impl Drop for Part<'_> {
    fn drop(&mut self) {
        if !self.1 {
            let _ = std::fs::remove_file(self.0);
        }
    }
}

async fn download(
    http: &reqwest::Client,
    url: Url,
    dest: &Path,
    f: &ModelFile,
) -> Result<(), MemoryError> {
    let model = |what: String| MemoryError::Model(format!("{}: {what}", f.name));
    // Unique per process and call, and created exclusively, so concurrent fetches into the
    // same directory never share a `.part` file.
    let mut part_name = dest.as_os_str().to_owned();
    part_name.push(format!(
        ".{}.{}.part",
        std::process::id(),
        PART_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let part_path = PathBuf::from(part_name);
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part_path)
        .map_err(|e| io("creating", &part_path, &e))?;
    let mut part = Part(&part_path, false);
    let mut resp = http
        .get(url)
        .send()
        .await
        .map_err(|e| model(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(model(format!("HTTP {}", resp.status())));
    }
    if let Some(n) = resp.content_length().filter(|n| *n != f.size) {
        return Err(model(format!("{n} bytes offered, expected {}", f.size)));
    }
    let mut hasher = Sha256::new();
    let mut got = 0u64;
    while let Some(chunk) = resp.chunk().await.map_err(|e| model(e.to_string()))? {
        got += chunk.len() as u64;
        if got > f.size {
            return Err(model(format!("more than {} bytes", f.size)));
        }
        hasher.update(&chunk);
        out.write_all(&chunk)
            .map_err(|e| io("writing", part.0, &e))?;
    }
    if got != f.size {
        return Err(model(format!("{got} bytes, expected {}", f.size)));
    }
    if hex(&hasher.finalize()) != f.sha256 {
        return Err(model("sha256 mismatch".into()));
    }
    out.sync_all().map_err(|e| io("syncing", part.0, &e))?;
    drop(out);
    std::fs::rename(part.0, dest).map_err(|e| io("renaming", part.0, &e))?;
    part.1 = true;
    Ok(())
}

/// Downloads `spec` into `dir` from `{base}/{repo}/resolve/{revision}/{file}`, skipping files
/// already there and verified. Each body streams to a unique `<file>.<pid>.<n>.part`, created
/// exclusively, while it is hashed; the size and SHA-256 are checked before the rename, and a
/// failed file leaves no `.part`. Concurrent runs never share a `.part`; the last rename wins.
///
/// Redirects follow `http`'s policy (Hugging Face answers with a CDN redirect; monoctl uses
/// [`download_redirect_policy`]). The writes are small sync writes: only `monoctl` calls
/// this, never monod.
///
/// # Errors
/// [`MemoryError::Model`] for a network failure, a bad status, or a size or hash mismatch;
/// [`MemoryError::Io`] for a file failure.
pub async fn fetch_model(
    http: &reqwest::Client,
    base: &Url,
    dir: &Path,
    spec: &ModelSpec,
) -> Result<(), MemoryError> {
    std::fs::create_dir_all(dir).map_err(|e| io("creating", dir, &e))?;
    for f in spec.files {
        let dest = dir.join(f.name);
        if file_verified(&dest, f)? {
            continue;
        }
        download(http, file_url(base, spec, f)?, &dest, f).await?;
    }
    Ok(())
}

/// Redirect policy for model downloads: at most 10 hops, each to an `https` URL.
#[must_use]
pub fn download_redirect_policy() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        if attempt.url().scheme() != "https" {
            attempt.error("refusing a redirect to a non-https URL")
        } else if attempt.previous().len() >= 10 {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    })
}

/// `MemAvailable` in MB from `/proc/meminfo` text.
#[must_use]
pub fn mem_available_mb(meminfo: &str) -> Option<u64> {
    let kb: u64 = meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kb / 1024)
}

/// The system's `MemAvailable` in MB, if `/proc/meminfo` is readable.
#[must_use]
pub fn system_mem_available_mb() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .as_deref()
        .and_then(mem_available_mb)
}

/// Builds an embedder; runs on the load thread.
pub type Loader = Box<dyn Fn() -> Result<Arc<dyn Embedder>, MemoryError> + Send + Sync>;

/// What the slot holds. The load thread sets `fresh` or `failed`; the next `get` or `tick`
/// turns them into times, so every time comes from the caller's (tokio) clock.
#[derive(Default)]
struct SlotState {
    model: Option<Arc<dyn Embedder>>,
    loading: bool,
    fresh: bool,
    failed: bool,
    last_use: Option<Instant>,
    retry_at: Option<Instant>,
    loads: u32,
}

impl SlotState {
    fn settle(&mut self, now: Instant) {
        if std::mem::take(&mut self.fresh) {
            self.last_use = Some(now);
        }
        if std::mem::take(&mut self.failed) {
            self.retry_at = Some(now + LOAD_RETRY);
        }
    }
}

/// The embedder's lifecycle: loaded on first use when RAM allows, dropped after `idle`.
///
/// Loads run on a dedicated thread, never the runtime's two blocking threads, and install
/// the model themselves. A failed load is logged once and retried after [`LOAD_RETRY`].
pub struct EmbedderSlot {
    state: Arc<Mutex<SlotState>>,
    loader: Arc<Loader>,
    ram: Box<dyn Fn() -> Option<u64>>,
    idle: Duration,
}

impl EmbedderSlot {
    /// A slot that loads with `loader` and reads free RAM in MB with `ram`.
    #[must_use]
    pub fn new(loader: Loader, ram: Box<dyn Fn() -> Option<u64>>, idle: Duration) -> Self {
        Self {
            state: Arc::default(),
            loader: Arc::new(loader),
            ram,
            idle,
        }
    }

    fn lock(&self) -> MutexGuard<'_, SlotState> {
        lock(&self.state)
    }

    /// The model if loaded, stamping its last use. Otherwise starts one load (on its own
    /// thread, when RAM is at least [`MIN_RAM_MB`] and no failure is fresh) and returns
    /// `None` meanwhile.
    #[must_use]
    pub fn get(&self) -> Option<Arc<dyn Embedder>> {
        let now = Instant::now();
        let mut st = self.lock();
        st.settle(now);
        if let Some(m) = &st.model {
            let m = Arc::clone(m);
            st.last_use = Some(now);
            return Some(m);
        }
        if st.loading || st.retry_at.is_some_and(|t| now < t) {
            return None;
        }
        let ram = (self.ram)();
        if ram.is_none_or(|mb| mb < MIN_RAM_MB) {
            tracing::debug!(?ram, "memory: too little free RAM to load the embedder");
            return None;
        }
        st.loading = true;
        st.loads += 1;
        st.retry_at = None;
        let (state, loader) = (Arc::clone(&self.state), Arc::clone(&self.loader));
        let spawned = std::thread::Builder::new()
            .name("mono-embed-load".into())
            .spawn(move || {
                let started = std::time::Instant::now();
                let result = loader();
                let mut st = lock(&state);
                st.loading = false;
                match result {
                    Ok(m) => {
                        tracing::info!(
                            model = m.name(),
                            ms = started.elapsed().as_millis(),
                            "memory: embedder loaded"
                        );
                        st.model = Some(m);
                        st.fresh = true;
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "memory: embedder load failed; retrying in 10 minutes");
                        st.failed = true;
                    }
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "memory: cannot start the embedder load thread");
            st.loading = false;
            st.retry_at = Some(now + LOAD_RETRY);
        }
        None
    }

    /// Drops the model after `idle` without use.
    pub fn tick(&self) {
        let now = Instant::now();
        let mut st = self.lock();
        st.settle(now);
        let idle = st
            .last_use
            .is_some_and(|t| now.saturating_duration_since(t) >= self.idle);
        if st.model.is_some() && idle {
            let model = st.model.take();
            st.last_use = None;
            drop(st);
            // Freed outside the lock; a running backfill keeps its own Arc until it ends.
            drop(model);
            tracing::info!("memory: embedder unloaded after idle");
        }
    }

    /// The model if loaded, without counting a use or starting a load, so background work
    /// never keeps an idle model alive.
    #[must_use]
    pub fn peek(&self) -> Option<Arc<dyn Embedder>> {
        self.lock().model.clone()
    }

    /// Whether a model is loaded.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.lock().model.is_some()
    }

    /// How many loads have started.
    #[must_use]
    pub fn loads(&self) -> u32 {
        self.lock().loads
    }

    /// Whether a load is running.
    #[cfg(test)]
    fn loading(&self) -> bool {
        self.lock().loading
    }
}

/// Embeds every valid fact lacking a vector from `emb`, [`BACKFILL_BATCH`] at a time, and
/// returns how many vectors it stored.
///
/// # Errors
/// SQLite fails, or the embedder returns the wrong number of vectors.
pub fn backfill(store: &mut Store, emb: &dyn Embedder) -> Result<usize, MemoryError> {
    let mut total = 0;
    loop {
        let batch = store.missing_vecs(emb.name(), BACKFILL_BATCH)?;
        if batch.is_empty() {
            return Ok(total);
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
        let stored = store.put_vecs(emb.name(), &rows)?;
        total += stored;
        // Facts forgotten meanwhile drop out of the next batch; never spin on a stuck one.
        if stored == 0 {
            return Ok(total);
        }
    }
}

/// A vector as 1024 little-endian bytes.
#[must_use]
pub fn to_blob(v: &Vector) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A vector from [`to_blob`] bytes; `None` for the wrong length.
#[must_use]
pub fn from_blob(b: &[u8]) -> Option<Vector> {
    if b.len() != DIM * 4 {
        return None;
    }
    let mut v = [0.0; DIM];
    for (o, c) in v.iter_mut().zip(b.chunks_exact(4)) {
        *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    Some(v)
}

fn lock(state: &Mutex<SlotState>) -> MutexGuard<'_, SlotState> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "the embedders are deterministic: equal input gives bit-identical vectors"
)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Router;
    use axum::extract::State;
    use axum::http::{StatusCode, header};
    use axum::response::{IntoResponse, Response};
    use axum::routing::get;
    use jiff::Timestamp;

    use super::*;
    use crate::memory::{FactKind, NewFact};

    fn norm(v: &Vector) -> f32 {
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    fn dot(a: &Vector, b: &Vector) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn hash_embedder_deterministic_unit() {
        let e = HashEmbedder;
        let a = e.embed(&["Sam lives in Lisbon", "Mei likes tea"]);
        let b = e.embed(&["Sam lives in Lisbon"]);
        assert_eq!(a.len(), 2);
        assert_eq!(a[0], b[0]);
        for v in &a {
            assert!((norm(v) - 1.0).abs() < 1e-5, "{}", norm(v));
        }
        assert_ne!(a[0], a[1]);
        // Case doesn't matter; shared words score higher than none.
        let c = e.embed(&["SAM LIVES IN LISBON", "Porto weather today"]);
        assert_eq!(a[0], c[0]);
        assert!(dot(&a[0], &e.embed(&["Sam lives in Porto"])[0]) > dot(&a[0], &c[1]));
        assert_eq!(e.name(), "hash-test");
    }

    #[test]
    fn blob_roundtrip() {
        let v = HashEmbedder.embed(&["Mei"])[0];
        let b = to_blob(&v);
        assert_eq!(b.len(), DIM * 4);
        assert_eq!(from_blob(&b), Some(v));
        assert_eq!(from_blob(&b[1..]), None);
    }

    #[test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    fn meminfo_parse() {
        let s = "MemTotal:       32000000 kB\nMemFree:  1 kB\nMemAvailable:   2048000 kB\n";
        assert_eq!(mem_available_mb(s), Some(2000));
        assert_eq!(mem_available_mb("MemTotal: 1 kB\n"), None);
        assert!(system_mem_available_mb().is_some());
    }

    #[test]
    fn model_dir_is_under_cache() {
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k/mono".into(),
            runtime: "/r".into(),
        };
        assert_eq!(
            model_dir(&paths, "potion-base-8M"),
            Path::new("/k/mono/models/potion-base-8M")
        );
    }

    /// Counts calls and records the loading thread's name.
    type Seen = Arc<Mutex<Vec<Option<String>>>>;

    fn counting_loader(fail: bool) -> (Loader, Arc<AtomicUsize>, Seen) {
        let calls = Arc::new(AtomicUsize::new(0));
        let threads = Arc::new(Mutex::new(Vec::new()));
        let (c, t) = (calls.clone(), threads.clone());
        let loader: Loader = Box::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
            t.lock()
                .unwrap()
                .push(std::thread::current().name().map(str::to_owned));
            if fail {
                Err(MemoryError::Model("no model".into()))
            } else {
                Ok(Arc::new(HashEmbedder) as Arc<dyn Embedder>)
            }
        });
        (loader, calls, threads)
    }

    /// Yields until no load is running (the loader runs on a real thread).
    async fn settle(slot: &EmbedderSlot) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while slot.loading() {
            assert!(std::time::Instant::now() < deadline, "load never finished");
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn slot_lazy_load_and_idle_unload() {
        let (loader, calls, threads) = counting_loader(false);
        let slot = EmbedderSlot::new(loader, Box::new(|| Some(4096)), IDLE_UNLOAD);
        assert!(!slot.is_loaded());
        assert!(slot.get().is_none());
        assert_eq!(slot.loads(), 1);
        // A second call while loading starts nothing.
        assert!(slot.get().is_none() || slot.is_loaded());
        settle(&slot).await;
        let e = slot.get().expect("loaded");
        assert_eq!(e.name(), "hash-test");
        assert_eq!(slot.loads(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // Its own thread, never the runtime's blocking pool.
        assert_eq!(
            threads.lock().unwrap().as_slice(),
            [Some("mono-embed-load".to_owned())]
        );
        drop(e);

        // Use keeps it loaded.
        tokio::time::advance(Duration::from_secs(9 * 60)).await;
        slot.tick();
        assert!(slot.get().is_some());
        tokio::time::advance(Duration::from_secs(9 * 60)).await;
        slot.tick();
        assert!(slot.is_loaded());

        tokio::time::advance(Duration::from_secs(60 + 1)).await;
        slot.tick();
        assert!(!slot.is_loaded());

        assert!(slot.get().is_none());
        assert_eq!(slot.loads(), 2);
        settle(&slot).await;
        assert!(slot.get().is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn slot_ram_gate_boundary() {
        let (loader, _, _) = counting_loader(false);
        let slot = EmbedderSlot::new(loader, Box::new(|| Some(MIN_RAM_MB - 1)), IDLE_UNLOAD);
        assert!(slot.get().is_none());
        assert_eq!(slot.loads(), 0);
        let (loader, _, _) = counting_loader(false);
        let slot = EmbedderSlot::new(loader, Box::new(|| Some(MIN_RAM_MB)), IDLE_UNLOAD);
        assert!(slot.get().is_none());
        assert_eq!(slot.loads(), 1);
        settle(&slot).await;
        assert!(slot.is_loaded());
    }

    #[tokio::test(start_paused = true)]
    async fn slot_idle_unload_frees_the_model() {
        let (loader, _, _) = counting_loader(false);
        let slot = EmbedderSlot::new(loader, Box::new(|| Some(4096)), IDLE_UNLOAD);
        assert!(slot.get().is_none());
        settle(&slot).await;
        let weak = Arc::downgrade(&slot.get().unwrap());
        assert!(weak.upgrade().is_some());
        tokio::time::advance(IDLE_UNLOAD + Duration::from_secs(1)).await;
        slot.tick();
        assert!(weak.upgrade().is_none(), "the slot still holds the model");
    }

    #[tokio::test(start_paused = true)]
    async fn slot_refuses_low_ram() {
        let (loader, calls, _) = counting_loader(false);
        let slot = EmbedderSlot::new(loader, Box::new(|| Some(900)), IDLE_UNLOAD);
        for _ in 0..3 {
            assert!(slot.get().is_none());
            tokio::task::yield_now().await;
        }
        assert_eq!(slot.loads(), 0);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        // Unknown RAM is not enough either.
        let (loader, _, _) = counting_loader(false);
        let slot = EmbedderSlot::new(loader, Box::new(|| None), IDLE_UNLOAD);
        assert!(slot.get().is_none());
        assert_eq!(slot.loads(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn slot_retries_failed_load_after_ten_minutes() {
        let (loader, calls, _) = counting_loader(true);
        let slot = EmbedderSlot::new(loader, Box::new(|| Some(4096)), IDLE_UNLOAD);
        assert!(slot.get().is_none());
        settle(&slot).await;
        assert!(slot.get().is_none());
        tokio::time::advance(Duration::from_secs(599)).await;
        assert!(slot.get().is_none());
        assert_eq!(slot.loads(), 1);
        tokio::time::advance(Duration::from_secs(2)).await;
        assert!(slot.get().is_none());
        assert_eq!(slot.loads(), 2);
        settle(&slot).await;
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(!slot.is_loaded());
    }

    fn fact(s: &mut Store, text: &str) -> i64 {
        let f = NewFact {
            text: text.into(),
            kind: FactKind::Fact,
            valid_from: None,
            source_conv: None,
        };
        s.insert_fact(&f, Timestamp::from_second(1_765_000_000).unwrap())
            .unwrap()
    }

    /// Wraps an embedder under another name and counts batch sizes.
    struct Renamed(&'static str, Mutex<Vec<usize>>);

    impl Embedder for Renamed {
        fn name(&self) -> &str {
            self.0
        }
        fn embed(&self, texts: &[&str]) -> Vec<Vector> {
            self.1.lock().unwrap().push(texts.len());
            HashEmbedder.embed(texts)
        }
    }

    #[test]
    fn backfill_reembeds_on_switch() {
        let mut s = Store::open_in_memory().unwrap();
        let ids = [
            fact(&mut s, "The user's sister is Mei"),
            fact(&mut s, "Lives in Lisbon"),
            fact(&mut s, "Prefers tea"),
        ];
        let gone = fact(&mut s, "Works in Porto");
        s.forget(&[gone], Timestamp::from_second(1_765_000_100).unwrap())
            .unwrap();

        assert_eq!(backfill(&mut s, &HashEmbedder).unwrap(), 3);
        assert!(s.missing_vecs("hash-test", 10).unwrap().is_empty());
        assert_eq!(backfill(&mut s, &HashEmbedder).unwrap(), 0);

        let missing = s.missing_vecs("other-model", 10).unwrap();
        assert_eq!(missing.iter().map(|m| m.0).collect::<Vec<_>>(), ids);
        assert_eq!(missing[1].1, "Lives in Lisbon");
        assert_eq!(s.missing_vecs("other-model", 2).unwrap().len(), 2);

        let other = Renamed("other-model", Mutex::default());
        assert_eq!(backfill(&mut s, &other).unwrap(), 3);
        assert!(s.missing_vecs("other-model", 10).unwrap().is_empty());
        assert_eq!(s.missing_vecs("hash-test", 10).unwrap().len(), 3);

        // A forgotten fact never gets a vector, even when asked directly.
        let v = HashEmbedder.embed(&["x"])[0];
        assert!(!s.put_vec(gone, "hash-test", &v).unwrap());
        assert!(s.put_vec(ids[0], "hash-test", &v).unwrap());
        let n: i64 = s
            .conn()
            .query_row(
                "SELECT count(*) FROM facts_vec WHERE fact_id = ?1",
                [gone],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(n, 0);
        let blob: Vec<u8> = s
            .conn()
            .query_row(
                "SELECT vec FROM facts_vec WHERE fact_id = ?1",
                [ids[0]],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(from_blob(&blob), Some(v));
    }

    #[test]
    fn backfill_batches_of_64() {
        let mut s = Store::open_in_memory().unwrap();
        for i in 0..130 {
            fact(&mut s, &format!("Fact number {i}"));
        }
        let e = Renamed("batch-test", Mutex::default());
        assert_eq!(backfill(&mut s, &e).unwrap(), 130);
        assert_eq!(*e.1.lock().unwrap(), [64, 64, 2]);
    }

    /// Returns too few vectors.
    struct Short;

    impl Embedder for Short {
        fn name(&self) -> &'static str {
            "short"
        }
        fn embed(&self, _: &[&str]) -> Vec<Vector> {
            Vec::new()
        }
    }

    /// Returns NaN vectors.
    struct Nan;

    impl Embedder for Nan {
        fn name(&self) -> &'static str {
            "nan"
        }
        fn embed(&self, texts: &[&str]) -> Vec<Vector> {
            vec![[f32::NAN; DIM]; texts.len()]
        }
    }

    #[test]
    fn non_finite_vectors_are_refused() {
        assert_eq!(normalized([f32::NAN; DIM]), [0.0; DIM]);
        let mut inf = [0.5; DIM];
        inf[3] = f32::INFINITY;
        assert_eq!(normalized(inf), [0.0; DIM]);
        let mut huge = [f32::MAX; DIM];
        huge[0] = 1.0;
        assert!(normalized(huge).iter().all(|x| x.is_finite()));

        let mut s = Store::open_in_memory().unwrap();
        let id = fact(&mut s, "Prefers tea");
        let err = s.put_vec(id, "nan", &[f32::NAN; DIM]).unwrap_err();
        assert!(matches!(err, MemoryError::Invalid(_)), "{err:?}");
        let ok = HashEmbedder.embed(&["tea"])[0];
        assert!(matches!(
            s.put_vecs("x", &[(id, ok), (id, inf)]),
            Err(MemoryError::Invalid(_))
        ));
        assert!(matches!(
            backfill(&mut s, &Nan),
            Err(MemoryError::Invalid(_))
        ));
        let n: i64 = s
            .conn()
            .query_row("SELECT count(*) FROM facts_vec", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn backfill_rejects_short_output() {
        let mut s = Store::open_in_memory().unwrap();
        fact(&mut s, "Prefers tea");
        assert!(matches!(
            backfill(&mut s, &Short),
            Err(MemoryError::Model(_))
        ));
    }

    // --- fetch ---

    struct Fake {
        port: u16,
        hits: AtomicUsize,
    }

    const A: &[u8] = b"{\"tiny\": true}";
    const B: &[u8] = &[7u8; 100_000];

    fn sha(b: &[u8]) -> &'static str {
        Box::leak(hex(&Sha256::digest(b)).into_boxed_str())
    }

    fn spec(repo: &'static str) -> ModelSpec {
        let files = vec![
            ModelFile {
                name: "a.json",
                size: A.len() as u64,
                sha256: sha(A),
            },
            ModelFile {
                name: "b.bin",
                size: B.len() as u64,
                sha256: sha(B),
            },
        ];
        ModelSpec {
            name: "tiny",
            repo,
            revision: "rev1",
            files: Box::leak(files.into_boxed_slice()),
        }
    }

    fn body(f: &Fake, bytes: Vec<u8>) -> Response {
        f.hits.fetch_add(1, Ordering::SeqCst);
        bytes.into_response()
    }

    async fn serve() -> (Arc<Fake>, Url) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        let fake = Arc::new(Fake {
            port,
            hits: AtomicUsize::new(0),
        });
        let app = Router::new()
            // A cross-host hop, like Hugging Face's CDN redirect.
            .route(
                "/org/tiny/resolve/rev1/a.json",
                get(|State(f): State<Arc<Fake>>| async move {
                    let to = format!("http://localhost:{}/cdn/a.json", f.port);
                    (StatusCode::FOUND, [(header::LOCATION, to)]).into_response()
                }),
            )
            .route(
                "/cdn/a.json",
                get(|State(f): State<Arc<Fake>>| async move { body(&f, A.to_vec()) }),
            )
            .route(
                "/org/tiny/resolve/rev1/b.bin",
                get(|State(f): State<Arc<Fake>>| async move { body(&f, B.to_vec()) }),
            )
            // Same size, one byte changed.
            .route(
                "/org/bad/resolve/rev1/a.json",
                get(|State(f): State<Arc<Fake>>| async move {
                    let mut a = A.to_vec();
                    a[0] ^= 1;
                    body(&f, a)
                }),
            )
            // Larger than pinned.
            .route(
                "/org/big/resolve/rev1/a.json",
                get(|State(f): State<Arc<Fake>>| async move { body(&f, vec![b'x'; 200_000]) }),
            )
            .route(
                "/org/slow/resolve/rev1/a.json",
                get(|State(f): State<Arc<Fake>>| async move { body(&f, A.to_vec()) }),
            )
            // Streams in small delayed chunks so concurrent fetches interleave.
            .route(
                "/org/slow/resolve/rev1/b.bin",
                get(|State(f): State<Arc<Fake>>| async move {
                    use futures_util::StreamExt as _;
                    f.hits.fetch_add(1, Ordering::SeqCst);
                    let chunks = B.chunks(5_000).map(axum::body::Bytes::from_static);
                    let s = futures_util::stream::iter(chunks).then(|c| async move {
                        tokio::time::sleep(Duration::from_millis(2)).await;
                        Ok::<_, std::convert::Infallible>(c)
                    });
                    axum::body::Body::from_stream(s).into_response()
                }),
            )
            .route(
                "/org/missing/resolve/rev1/a.json",
                get(|| async { StatusCode::NOT_FOUND }),
            )
            .with_state(fake.clone());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        let url = Url::parse(&format!("http://127.0.0.1:{port}/")).unwrap();
        (fake, url)
    }

    fn client() -> reqwest::Client {
        crate::llm::install_crypto();
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    #[tokio::test]
    async fn fetch_streams_and_verifies() {
        let (fake, base) = serve().await;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("models/tiny");
        let good = spec("org/tiny");
        assert!(!model_present(&dir, &good));
        fetch_model(&client(), &base, &dir, &good).await.unwrap();
        assert_eq!(names(&dir), ["a.json", "b.bin"]);
        assert_eq!(std::fs::read(dir.join("a.json")).unwrap(), A);
        assert!(model_present(&dir, &good));
        assert!(model_verified(&dir, &good).unwrap());
        assert_eq!(fake.hits.load(Ordering::SeqCst), 2);

        // Already there and verified: nothing is fetched.
        fetch_model(&client(), &base, &dir, &good).await.unwrap();
        assert_eq!(fake.hits.load(Ordering::SeqCst), 2);

        // A damaged file with the right size is present but not verified, and is refetched.
        let mut a = A.to_vec();
        a[1] ^= 1;
        std::fs::write(dir.join("a.json"), &a).unwrap();
        assert!(model_present(&dir, &good));
        assert!(!model_verified(&dir, &good).unwrap());
        fetch_model(&client(), &base, &dir, &good).await.unwrap();
        assert_eq!(fake.hits.load(Ordering::SeqCst), 3);
        assert!(model_verified(&dir, &good).unwrap());

        for repo in ["org/bad", "org/big", "org/missing"] {
            let dir = tmp.path().join(repo.replace('/', "-"));
            let err = fetch_model(&client(), &base, &dir, &spec(repo))
                .await
                .unwrap_err();
            assert!(matches!(err, MemoryError::Model(_)), "{repo}: {err:?}");
            assert!(names(&dir).is_empty(), "{repo}: {:?}", names(&dir));
        }
    }

    #[tokio::test]
    async fn concurrent_fetches_use_their_own_part_files() {
        let (_, base) = serve().await;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("models/slow");
        let slow = spec("org/slow");
        let http = client();
        let (a, b) = tokio::join!(
            fetch_model(&http, &base, &dir, &slow),
            fetch_model(&http, &base, &dir, &slow),
        );
        a.unwrap();
        b.unwrap();
        assert!(model_verified(&dir, &slow).unwrap());
        assert_eq!(names(&dir), ["a.json", "b.bin"]);
    }

    #[tokio::test]
    async fn download_policy_refuses_plain_http_hops() {
        let (_, base) = serve().await;
        crate::llm::install_crypto();
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(download_redirect_policy())
            .build()
            .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("tiny");
        // The base may be http (tests); the hop to http://localhost is refused.
        let err = fetch_model(&http, &base, &dir, &spec("org/tiny"))
            .await
            .unwrap_err();
        assert!(matches!(err, MemoryError::Model(_)), "{err:?}");
        assert!(names(&dir).is_empty());
        // A direct http base with no hop still works.
        fetch_model(&http, &base, &dir, &spec("org/slow"))
            .await
            .unwrap();
    }

    #[test]
    fn potion_spec_is_pinned() {
        assert_eq!(POTION.name, "potion-base-8M");
        assert_eq!(POTION.files.len(), 3);
        for f in POTION.files {
            assert_eq!(f.sha256.len(), 64, "{}", f.name);
            assert!(
                f.sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            );
        }
    }

    // --- tiny model on disk ---

    const TOKENIZER: &str = r###"{
      "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
      "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true,
                     "strip_accents": null, "lowercase": true},
      "pre_tokenizer": {"type": "BertPreTokenizer"},
      "post_processor": null, "decoder": null,
      "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"[UNK]": 0, "sam": 1, "mei": 2, "lisbon": 3, "tea": 4}}
    }"###;

    /// Writes a 5-token model2vec model with `dim`-wide rows into `dir`.
    fn tiny_model(dir: &Path, dim: usize) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "model2vec", "normalize": true}"#,
        )
        .unwrap();
        std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
        let rows = 5;
        let data: Vec<u8> = (0..rows * dim)
            .flat_map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let x = ((i * 7919) % 101) as f32 - 50.0;
                x.to_le_bytes()
            })
            .collect();
        let mut header = format!(
            r#"{{"embeddings":{{"dtype":"F32","shape":[{rows},{dim}],"data_offsets":[0,{}]}}}}"#,
            data.len()
        );
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let mut st = (header.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(header.as_bytes());
        st.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), st).unwrap();
    }

    #[test]
    fn potion_loads_a_tiny_model() {
        let tmp = tempfile::tempdir().unwrap();
        tiny_model(tmp.path(), DIM);
        let p = Potion::load(tmp.path()).unwrap();
        assert_eq!(p.name(), "potion-base-8M");
        let v = p.embed(&["Sam and Mei", "Lisbon tea", ""]);
        assert_eq!(v.len(), 3);
        assert!((norm(&v[0]) - 1.0).abs() < 1e-5);
        assert!((norm(&v[1]) - 1.0).abs() < 1e-5);
        // No known tokens: a zero vector, never NaN.
        assert!(v[2].iter().all(|x| *x == 0.0));
        assert_eq!(p.embed(&["Sam and Mei"])[0], v[0]);
    }

    #[test]
    fn potion_rejects_other_widths_and_missing_files() {
        let tmp = tempfile::tempdir().unwrap();
        tiny_model(tmp.path(), 8);
        assert!(matches!(
            Potion::load(tmp.path()),
            Err(MemoryError::Model(_))
        ));
        let empty = tempfile::tempdir().unwrap();
        assert!(matches!(
            Potion::load(empty.path()),
            Err(MemoryError::Model(_))
        ));
    }

    fn threads() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .unwrap()
            .lines()
            .find_map(|l| l.strip_prefix("Threads:"))
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    }

    /// Reads the real model from the cache (`monoctl memory fetch-model`). Run with
    /// `cargo nextest run --run-ignored only potion_loads --no-capture`.
    #[test]
    #[ignore = "needs the real model in ~/.cache/mono/models"]
    fn potion_loads() {
        let dir = model_dir(&Paths::from_env().unwrap(), POTION.name);
        assert!(
            model_verified(&dir, &POTION).unwrap(),
            "run monoctl memory fetch-model"
        );
        let rss0 = crate::state::rss_mb();
        let t0 = threads();
        let started = std::time::Instant::now();
        let p = Potion::load(&dir).unwrap();
        let load_ms = started.elapsed().as_millis();
        let rss1 = crate::state::rss_mb();
        let t1 = threads();
        let v = p.embed(&[
            "My sister Mei lives in Lisbon.",
            "Mei, my sister, is based in Lisbon.",
            "The train to Porto leaves at nine.",
        ]);
        let many: Vec<String> = (0..200)
            .map(|i| format!("Fact number {i} about tea"))
            .collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        let started = std::time::Instant::now();
        assert_eq!(p.embed(&many).len(), 200);
        let embed_us = started.elapsed().as_micros() / 200;
        let t2 = threads();
        eprintln!(
            "potion: load {load_ms} ms, rss {rss0} -> {rss1} MB, threads {t0} -> {t1} -> {t2}, \
             {embed_us} us/text, paraphrase {:.3}, unrelated {:.3}",
            dot(&v[0], &v[1]),
            dot(&v[0], &v[2])
        );
        for x in &v {
            assert!((norm(x) - 1.0).abs() < 1e-4);
        }
        assert!(dot(&v[0], &v[1]) > dot(&v[0], &v[2]));
        // One text at a time: the tokenizer's rayon pool never starts.
        assert_eq!(t2, t0);
    }

    /// RSS through a load, idle unload and reload cycle of the real model, for the RAM budget.
    /// Run with `cargo nextest run --run-ignored only potion_slot_rss_cycle --no-capture`.
    #[tokio::test]
    #[ignore = "needs the real model in ~/.cache/mono/models"]
    async fn potion_slot_rss_cycle() {
        let dir = model_dir(&Paths::from_env().unwrap(), POTION.name);
        assert!(
            model_present(&dir, &POTION),
            "run monoctl memory fetch-model"
        );
        let loader: Loader =
            Box::new(move || Ok(Arc::new(Potion::load(&dir)?) as Arc<dyn Embedder>));
        // Zero idle: every tick unloads.
        let slot = EmbedderSlot::new(loader, Box::new(system_mem_available_mb), Duration::ZERO);
        let rss = crate::state::rss_mb;
        let mut seen = vec![("start", rss())];
        for round in ["first", "second"] {
            assert!(slot.get().is_none());
            settle(&slot).await;
            let e = slot.get().unwrap();
            assert_eq!(e.embed(&["Mei lives in Lisbon"]).len(), 1);
            drop(e);
            seen.push((round, rss()));
            slot.tick();
            assert!(!slot.is_loaded());
            seen.push(("unloaded", rss()));
        }
        eprintln!("potion slot rss MB: {seen:?}, threads {}", threads());
        assert_eq!(slot.loads(), 2);
    }
}
