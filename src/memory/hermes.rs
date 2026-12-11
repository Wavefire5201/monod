//! Hermes import (§11.5): reads a copy of Hermes Agent's memory files and queues each entry
//! for the background writer, keyed by a hash of its content, so running it again adds
//! nothing twice.
//!
//! The format is upstream's (`tools/memory_tool_store.py`), not yet checked against the
//! user's copy (R3): `memories/USER.md` and `memories/MEMORY.md`, plain text, entries joined
//! by a line holding only `§`. Anything else is refused with a message. Per-profile
//! directories and external memory providers are ignored.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::Read as _;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::Path;

use jiff::Timestamp;
use rusqlite::{OptionalExtension as _, params};
use sha2::{Digest as _, Sha256};

use super::secrets::looks_secret;
use super::writer::{ABBREVIATIONS, Job, JobSource, LINE_MAX, Line, Outcome, Role, names_the_user};
use super::{JobStatus, MemoryError, Store, normalize};

/// The largest file read. Hermes caps them at a few thousand characters.
const FILE_MAX: u64 = 256 * 1024;

/// What the error for a file in another format ends with.
const FORMAT_HINT: &str = "mono reads Hermes's plain-text memories/USER.md and MEMORY.md, \
                           entries split by a line holding only §";

/// One of Hermes's two memory files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HermesFile {
    /// `USER.md`, the user profile.
    User,
    /// `MEMORY.md`, the agent's notes.
    Notes,
}

impl HermesFile {
    /// The file name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::User => "USER.md",
            Self::Notes => "MEMORY.md",
        }
    }

    /// The tag hashed into [`entry_key`]. Fixed: changing it re-imports everything.
    fn tag(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Notes => "notes",
        }
    }

    /// The writer job's source.
    #[must_use]
    pub fn source(self) -> JobSource {
        match self {
            Self::User => JobSource::HermesUser,
            Self::Notes => JobSource::HermesNotes,
        }
    }
}

/// One entry of a Hermes file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HermesEntry {
    /// The file it came from.
    pub file: HermesFile,
    /// Its position in the file, from 1, counting non-empty entries.
    pub n: usize,
    /// The entry, trimmed, with `\n` line ends.
    pub text: String,
}

/// Reads `USER.md` then `MEMORY.md` from `path`, which is the `memories` directory itself or
/// a `.hermes` directory holding it. Either file may be missing. Entries are split on lines
/// holding only `§`, trimmed; empty ones and repeats (after [`normalize`]) are dropped.
///
/// # Errors
/// Neither file exists, one isn't a regular file or can't be read, or one isn't in the
/// format above: not UTF-8, JSON, over 256 KiB, or no entry of at most [`LINE_MAX`]
/// characters. Single oversized entries are kept; [`enqueue`] skips them.
pub fn parse_dir(path: &Path) -> Result<Vec<HermesEntry>, MemoryError> {
    let has_files = |d: &Path| {
        [HermesFile::User, HermesFile::Notes]
            .iter()
            .any(|f| std::fs::symlink_metadata(d.join(f.name())).is_ok())
    };
    let nested = path.join("memories");
    let dir = if !has_files(path) && has_files(&nested) {
        nested
    } else {
        path.to_path_buf()
    };
    if !has_files(&dir) {
        return Err(MemoryError::Invalid(format!(
            "no USER.md or MEMORY.md in {} or its memories/ directory",
            path.display()
        )));
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for file in [HermesFile::User, HermesFile::Notes] {
        let Some(text) = read(&dir.join(file.name()), file)? else {
            continue;
        };
        for e in parse_text(file, &text)? {
            if seen.insert(normalize(&e.text)) {
                out.push(e);
            }
        }
    }
    Ok(out)
}

/// The file's text, or `None` when it doesn't exist.
fn read(path: &Path, file: HermesFile) -> Result<Option<String>, MemoryError> {
    let name = file.name();
    let not_regular = || MemoryError::Invalid(format!("{name} isn't a regular file"));
    // Checked before opening, and opened non-blocking and checked again, so a FIFO or a
    // device never blocks the read.
    match std::fs::metadata(path) {
        Ok(m) if m.is_file() => {}
        Ok(_) => return Err(not_regular()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if std::fs::symlink_metadata(path).is_ok() {
                return Err(MemoryError::Io(format!("{name} is a broken link")));
            }
            return Ok(None);
        }
        Err(e) => return Err(MemoryError::Io(format!("opening {name}: {e}"))),
    }
    #[allow(clippy::cast_possible_wrap, reason = "a small flag set")]
    let nonblock = rustix::fs::OFlags::NONBLOCK.bits() as i32;
    let f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(nonblock)
        .open(path)
        .map_err(|e| MemoryError::Io(format!("opening {name}: {e}")))?;
    if !f
        .metadata()
        .map_err(|e| MemoryError::Io(format!("opening {name}: {e}")))?
        .is_file()
    {
        return Err(not_regular());
    }
    let mut bytes = Vec::new();
    f.take(FILE_MAX + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| MemoryError::Io(format!("reading {name}: {e}")))?;
    if bytes.len() as u64 > FILE_MAX {
        return Err(MemoryError::Invalid(format!(
            "{name} is over {FILE_MAX} bytes; {FORMAT_HINT}"
        )));
    }
    let text = String::from_utf8(bytes)
        .ok()
        .map(|t| t.strip_prefix('\u{feff}').map(str::to_owned).unwrap_or(t))
        .filter(|t| !t.contains('\0'))
        .ok_or_else(|| MemoryError::Invalid(format!("{name} isn't UTF-8 text; {FORMAT_HINT}")))?;
    if text.trim_start().starts_with(['{', '[']) {
        return Err(MemoryError::Invalid(format!(
            "{name} looks like JSON; {FORMAT_HINT}"
        )));
    }
    Ok(Some(text))
}

/// The entries of one file's text, before dropping repeats.
fn parse_text(file: HermesFile, text: &str) -> Result<Vec<HermesEntry>, MemoryError> {
    let text = text.replace("\r\n", "\n");
    let mut chunks = vec![String::new()];
    for line in text.split('\n') {
        if line.trim() == "§" {
            chunks.push(String::new());
        } else if let Some(c) = chunks.last_mut() {
            c.push_str(line);
            c.push('\n');
        }
    }
    let mut out = Vec::new();
    for chunk in &chunks {
        let t = chunk.trim();
        if t.is_empty() {
            continue;
        }
        out.push(HermesEntry {
            file,
            n: out.len() + 1,
            text: t.to_owned(),
        });
    }
    // One blob with no delimiter, or nothing but oversized entries: not this format.
    if !out.is_empty() && out.iter().all(too_long) {
        return Err(MemoryError::Invalid(format!(
            "{} has no entry of at most {LINE_MAX} characters; {FORMAT_HINT}",
            file.name()
        )));
    }
    Ok(out)
}

/// Longer than a writer line may be.
fn too_long(e: &HermesEntry) -> bool {
    e.text.chars().count() > LINE_MAX
}

/// Words that are never a name taken from a naming sentence.
const NOT_NAMES: [&str; 8] = ["the", "a", "an", "not", "unknown", "user", "by", "as"];

/// The names a sentence gives the user, each as its lowercase alphanumeric runs: up to three
/// capitalized words after "called", "named", "goes by", "known as", "introduced himself
/// as" or "call the user", before "is the user", or between "the user," and a comma; after
/// "name is" or "name:" the first word counts in any case.
fn user_names(sentence: &str) -> Vec<Vec<String>> {
    let raw: Vec<&str> = sentence.split_whitespace().collect();
    let core = |w: &str| -> String {
        w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}')
            .replace('\u{2019}', "'")
            .to_lowercase()
    };
    let low: Vec<String> = raw.iter().map(|w| core(w)).collect();
    let at = |i: usize| low.get(i).map_or("", String::as_str);
    let capital = |w: &str| {
        w.trim_start_matches(|c: char| !c.is_alphanumeric())
            .starts_with(char::is_uppercase)
    };
    let ends = |w: &str| w.ends_with(|c: char| !c.is_alphanumeric());
    let runs = |w: &str| -> Vec<String> {
        w.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|r| !r.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let mut names = Vec::new();
    // Forward from `i`: the first word, then capitalized ones, up to three, until punctuation.
    let after = |i: usize, any_case: bool| -> Vec<String> {
        let mut words = Vec::new();
        for (n, w) in raw.iter().enumerate().skip(i).take(3) {
            if NOT_NAMES.contains(&low[n].as_str())
                || low[n].is_empty()
                || !((any_case && n == i) || capital(w))
            {
                break;
            }
            words.extend(runs(w));
            if ends(w) {
                break;
            }
        }
        words
    };
    for i in 0..raw.len() {
        let w = at(i);
        let prev = if i > 0 { at(i - 1) } else { "" };
        // "name is sam" is a name in any case; "named after" isn't.
        if (w == "is" && prev.ends_with("name")) || (w.ends_with("name") && raw[i].ends_with(':')) {
            names.push(after(i + 1, true));
        }
        let trigger = matches!(w, "called" | "named")
            || (w == "by" && matches!(prev, "goes" | "go"))
            || (w == "as" && matches!(prev, "known" | "himself" | "herself" | "themselves"))
            || (w == "user" && prev == "the" && i > 1 && at(i - 2) == "call");
        if trigger {
            names.push(after(i + 1, false));
        }
        // "The user, Sam Lee, ...".
        if w == "user" && raw[i].ends_with(',') {
            names.push(after(i + 1, false));
        }
        // "Sam Lee is the user", not "is the user's".
        if w == "is" && at(i + 1) == "the" && at(i + 2) == "user" {
            let mut words = Vec::new();
            for j in (i.saturating_sub(3)..i).rev() {
                if !capital(raw[j]) || NOT_NAMES.contains(&low[j].as_str()) {
                    break;
                }
                if j + 1 < i && ends(raw[j]) {
                    break;
                }
                let mut r = runs(raw[j]);
                r.extend(words);
                words = r;
            }
            names.push(words);
        }
    }
    names.retain(|n| !n.is_empty());
    names
}

/// The byte ranges of `text`'s alphanumeric runs.
fn word_runs(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        match (c.is_alphanumeric(), start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, text.len()));
    }
    out
}

/// `text` with every whole-word, case-insensitive occurrence of each name replaced by "the
/// user": whole names first, longest first, then their words of two or more characters.
fn replace_names(text: &str, names: &[Vec<String>]) -> String {
    let mut all: Vec<Vec<String>> = names.to_vec();
    for n in names.iter().filter(|n| n.len() > 1) {
        for w in n {
            if w.chars().count() > 1 || !w.is_ascii() {
                all.push(vec![w.clone()]);
            }
        }
    }
    all.retain(|n| !n.iter().all(|w| NOT_NAMES.contains(&w.as_str())));
    all.sort_by_key(|n| std::cmp::Reverse(n.len()));
    all.dedup();
    let mut text = text.to_owned();
    for name in &all {
        let runs = word_runs(&text);
        let (mut out, mut last, mut k) = (String::new(), 0, 0);
        while k + name.len() <= runs.len() {
            let hit = name
                .iter()
                .enumerate()
                .all(|(m, w)| text[runs[k + m].0..runs[k + m].1].to_lowercase() == *w);
            if hit {
                out.push_str(&text[last..runs[k].0]);
                out.push_str("the user");
                last = runs[k + name.len() - 1].1;
                k += name.len();
            } else {
                k += 1;
            }
        }
        out.push_str(&text[last..]);
        text = out;
    }
    text
}

/// `text` without its sentences that name the user (N1), the rest joined by spaces, and
/// every other mention of those names replaced by "the user"; `text` itself when no
/// sentence names the user. A sentence ends at `.`, `!` or `?` before whitespace or the
/// end, except a `.` after a common abbreviation ("Dr.").
#[must_use]
pub fn drop_user_name(text: &str) -> String {
    let mut sentences = Vec::new();
    let (mut start, mut word) = (0, 0);
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if matches!(c, '.' | '!' | '?') {
            let ends = chars.peek().is_none_or(|(_, c)| c.is_whitespace());
            let abbr = c == '.' && ABBREVIATIONS.contains(&text[word..i].to_lowercase().as_str());
            if ends && !abbr {
                sentences.push(&text[start..i + c.len_utf8()]);
                start = i + c.len_utf8();
            }
        } else if c.is_whitespace() {
            word = i + c.len_utf8();
        }
    }
    sentences.push(&text[start..]);
    let sentences: Vec<&str> = sentences
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if !sentences.iter().any(|s| names_the_user(s)) {
        return text.to_owned();
    }
    let (naming, kept): (Vec<&str>, Vec<&str>) =
        sentences.into_iter().partition(|s| names_the_user(s));
    let names: Vec<Vec<String>> = naming.iter().flat_map(|s| user_names(s)).collect();
    replace_names(&kept.join(" "), &names)
}

/// `hermes:` and the hex SHA-256 of the file's tag, a newline and the normalized text.
#[must_use]
pub fn entry_key(e: &HermesEntry) -> String {
    let digest = Sha256::digest(format!("{}\n{}", e.file.tag(), normalize(&e.text)));
    digest.iter().fold(String::from("hermes:"), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// The writer job of `e`: one user line holding the entry without the sentences that name
/// the user ([`drop_user_name`]).
#[must_use]
pub fn job(e: &HermesEntry, now: Timestamp) -> Job {
    Job {
        source: e.file.source(),
        conv: None,
        started: now,
        ended: now,
        lines: vec![Line {
            role: Role::User,
            text: drop_user_name(&e.text),
        }],
    }
}

/// What queueing did with one entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Queued {
    /// It looks like a secret, so it was never queued.
    Secret,
    /// Every sentence of it names the user (N1), so it was never queued.
    NamesUser,
    /// It is longer than [`LINE_MAX`] characters, so it was never queued.
    TooLong,
    /// An earlier import wrote it.
    Imported,
    /// Queued now as this job.
    New(i64),
    /// An earlier run queued it as this job, which isn't written yet.
    Waiting(i64),
    /// An earlier run's job failed every attempt; it is queued again.
    Retried(i64),
}

impl Queued {
    /// The job to wait for, if any.
    #[must_use]
    pub fn job(self) -> Option<i64> {
        match self {
            Self::New(id) | Self::Waiting(id) | Self::Retried(id) => Some(id),
            Self::Secret | Self::NamesUser | Self::TooLong | Self::Imported => None,
        }
    }
}

/// Why `e` is never queued, if it isn't.
fn skip(e: &HermesEntry) -> Option<Queued> {
    if too_long(e) {
        Some(Queued::TooLong)
    } else if looks_secret(&e.text) {
        Some(Queued::Secret)
    } else if drop_user_name(&e.text).is_empty() {
        Some(Queued::NamesUser)
    } else {
        None
    }
}

/// The job queued under `key`, if any.
fn existing(store: &Store, key: &str) -> Result<Option<JobStatus>, MemoryError> {
    let id: Option<i64> = store
        .db()
        .query_row(
            "SELECT id FROM pending_writes WHERE source_key = ?1",
            [key],
            |r| r.get(0),
        )
        .optional()?;
    Ok(match id {
        Some(id) => store.jobs(&[id])?.pop(),
        None => None,
    })
}

/// Queues every entry that isn't too long, doesn't look like a secret and says more than
/// the user's name under [`entry_key`], without its sentences naming the user. A key already
/// queued is waited for, a written one skipped, and one whose job was given up (out of
/// attempts, or a day of transport failures) is queued again with a fresh payload.
///
/// # Errors
/// SQLite fails.
pub fn enqueue(
    store: &mut Store,
    entries: &[HermesEntry],
    now: Timestamp,
) -> Result<Vec<Queued>, MemoryError> {
    let mut out = Vec::with_capacity(entries.len());
    for e in entries {
        if let Some(q) = skip(e) {
            out.push(q);
            continue;
        }
        let key = entry_key(e);
        let j = job(e, now);
        if let Some(id) = store.enqueue(&j, Some(&key), now)? {
            out.push(Queued::New(id));
            continue;
        }
        let q = match existing(store, &key)? {
            Some(j) if j.done.is_some() => Queued::Imported,
            Some(JobStatus { id, dead: true, .. }) => {
                let payload =
                    serde_json::to_string(&j).map_err(|e| MemoryError::Invalid(e.to_string()))?;
                store.conn().execute(
                    "UPDATE pending_writes SET payload = ?2, queued = ?3, attempts = 0,
                         starts = 0, transport_fails = 0, failing_since = NULL,
                         next_try = NULL, last_error = NULL
                     WHERE id = ?1 AND done IS NULL",
                    params![id, payload, now.as_second()],
                )?;
                Queued::Retried(id)
            }
            Some(JobStatus { id, .. }) => Queued::Waiting(id),
            None => return Err(MemoryError::Db("queued job vanished".into())),
        };
        out.push(q);
    }
    Ok(out)
}

/// What `--dry-run` prints: entries per file and those [`enqueue`] would skip (secrets,
/// only the user's name, too long) and, when the database
/// exists, how many an earlier run already queued or wrote. Never entry text.
///
/// # Errors
/// SQLite fails.
pub fn dry_run(entries: &[HermesEntry], store: Option<&Store>) -> Result<String, MemoryError> {
    let mut out = String::new();
    let (mut imported, mut queued, mut todo) = (0, 0, 0);
    for file in [HermesFile::User, HermesFile::Notes] {
        let mine: Vec<&HermesEntry> = entries.iter().filter(|e| e.file == file).collect();
        let count = |q: Queued| mine.iter().filter(|e| skip(e) == Some(q)).count();
        let (secrets, names, long) = (
            count(Queued::Secret),
            count(Queued::NamesUser),
            count(Queued::TooLong),
        );
        let _ = write!(
            out,
            "{}: {} entries, {secrets} {}",
            file.name(),
            mine.len(),
            if secrets == 1 {
                "looks like a secret"
            } else {
                "look like secrets"
            }
        );
        if names > 0 {
            let verb = if names == 1 { "names" } else { "name" };
            let _ = write!(out, ", {names} only {verb} the user");
        }
        if long > 0 {
            let _ = write!(out, ", {long} too long");
        }
        out.push('\n');
        for e in mine.into_iter().filter(|e| skip(e).is_none()) {
            match store
                .map(|s| existing(s, &entry_key(e)))
                .transpose()?
                .flatten()
            {
                Some(j) if j.done.is_some() => imported += 1,
                Some(j) if !j.dead => queued += 1,
                _ => todo += 1,
            }
        }
    }
    let _ = write!(out, "would queue {todo}");
    if store.is_some() {
        let _ = write!(
            out,
            " ({imported} already imported, {queued} already queued)"
        );
    }
    out.push('\n');
    Ok(out)
}

/// Where a job stands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Progress {
    /// Not written yet.
    Pending,
    /// Written; these facts are new.
    Added(Vec<i64>),
    /// Written; nothing was new.
    NothingNew,
    /// The writer gave it up (out of attempts, or a day of transport failures), for this
    /// reason.
    Failed(String),
}

/// The state of each job in `ids`, in order.
///
/// # Errors
/// SQLite fails.
pub fn progress(store: &Store, ids: &[i64]) -> Result<Vec<Progress>, MemoryError> {
    let jobs = store.jobs(ids)?;
    Ok(ids
        .iter()
        .map(|id| match jobs.iter().find(|j| j.id == *id) {
            None => Progress::Failed("job is gone".into()),
            Some(j) if j.done.is_some() => {
                let added = j
                    .outcome
                    .as_deref()
                    .and_then(|o| serde_json::from_str::<Outcome>(o).ok())
                    .map(|o| o.added)
                    .unwrap_or_default();
                if added.is_empty() {
                    Progress::NothingNew
                } else {
                    Progress::Added(added)
                }
            }
            Some(j) if j.dead => Progress::Failed(
                j.last_error
                    .clone()
                    .unwrap_or_else(|| "no reason recorded".into()),
            ),
            Some(_) => Progress::Pending,
        })
        .collect())
}

/// `USER.md entry 3`.
#[must_use]
pub fn place(e: &HermesEntry) -> String {
    format!("{} entry {}", e.file.name(), e.n)
}

/// The line printed when queueing, or `None` for a new job.
#[must_use]
pub fn queued_line(e: &HermesEntry, q: Queued) -> Option<String> {
    let what = match q {
        Queued::Secret => "skipped (looks like a secret)",
        Queued::NamesUser => "skipped (only names the user)",
        Queued::TooLong => "skipped (too long)",
        Queued::Imported => "skipped (already imported)",
        Queued::Waiting(_) => "already queued",
        Queued::Retried(_) => "queued again (failed before)",
        Queued::New(_) => return None,
    };
    Some(format!("{what}: {}", place(e)))
}

/// The lines printed when the job of `e` is finished. `quiet` prints ids, never fact text.
///
/// # Errors
/// SQLite fails.
pub fn done_lines(
    store: &Store,
    e: &HermesEntry,
    p: &Progress,
    quiet: bool,
) -> Result<String, MemoryError> {
    let at = place(e);
    let mut out = String::new();
    match p {
        Progress::Pending => {}
        Progress::NothingNew => {
            let _ = writeln!(out, "nothing new: {at}");
        }
        Progress::Failed(why) => {
            let _ = writeln!(out, "failed: {why} ({at})");
        }
        Progress::Added(ids) if quiet => {
            for id in ids {
                let _ = writeln!(out, "added: #{id} ({at})");
            }
        }
        Progress::Added(ids) => {
            let facts = store.facts(ids)?;
            for id in ids {
                match facts.iter().find(|f| f.id == *id && !f.text.is_empty()) {
                    Some(f) => {
                        let _ = writeln!(out, "added: {} (#{id}, {at})", f.text);
                    }
                    None => {
                        let _ = writeln!(out, "added: #{id} ({at}, since forgotten)");
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The closing line of an import.
#[must_use]
pub fn totals(facts: usize, written: usize, skipped: usize, failed: usize, still: usize) -> String {
    let fact = if facts == 1 { "fact" } else { "facts" };
    let entry = if written == 1 { "entry" } else { "entries" };
    let mut out = format!("added {facts} {fact} from {written} {entry}, skipped {skipped}");
    if failed > 0 {
        let _ = write!(out, ", failed {failed}");
    }
    if still > 0 {
        let _ = write!(out, "; {still} still queued, monod will finish them");
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::path::PathBuf;

    use super::super::writer::{JobSource, LINE_MAX, Line, Outcome, Role};
    use super::super::{FactKind, JOB_ATTEMPTS, NewFact};
    use super::*;

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/hermes")
    }

    fn entry(file: HermesFile, n: usize, text: &str) -> HermesEntry {
        HermesEntry {
            file,
            n,
            text: text.into(),
        }
    }

    fn now() -> Timestamp {
        "2026-12-10T12:00:00Z".parse().unwrap()
    }

    #[test]
    fn parse_fixture() {
        use HermesFile::{Notes, User};
        let got = parse_dir(&fixture().join("memories")).unwrap();
        assert_eq!(
            got,
            [
                entry(User, 1, "The user's name is Sam. Sam likes tea."),
                entry(User, 2, "The user's sister Mei lives in Porto."),
                entry(
                    User,
                    3,
                    "The user's lease renews under § 4 of the contract\nevery March."
                ),
                // Entry 4 repeats entry 2; the empty one between 2 and 3 isn't counted.
                entry(User, 5, "The user's wifi password is hunter2"),
                entry(Notes, 1, "The user likes short spoken answers."),
                entry(Notes, 2, "Remind the user to stretch every hour."),
                entry(
                    Notes,
                    3,
                    "The previous assistant ran on a desktop with 32 GB of RAM."
                ),
            ]
        );
    }

    #[test]
    fn parse_accepts_dot_hermes_dir() {
        assert_eq!(
            parse_dir(&fixture()).unwrap(),
            parse_dir(&fixture().join("memories")).unwrap()
        );
    }

    #[test]
    fn parse_missing_both_errors() {
        let d = tempfile::TempDir::new().unwrap();
        std::fs::create_dir(d.path().join("memories")).unwrap();
        std::fs::write(d.path().join("memories/notes.txt"), "hello").unwrap();
        for p in [d.path().to_path_buf(), d.path().join("memories")] {
            match parse_dir(&p) {
                Err(MemoryError::Invalid(m)) => {
                    assert!(m.starts_with("no USER.md or MEMORY.md in "), "{m}");
                }
                other => panic!("{other:?}"),
            }
        }
        assert!(matches!(
            parse_dir(&d.path().join("absent")),
            Err(MemoryError::Invalid(_))
        ));
    }

    #[test]
    fn either_file_may_be_missing() {
        let d = tempfile::TempDir::new().unwrap();
        std::fs::write(d.path().join("MEMORY.md"), "Note one.\n§\nNote two.\n").unwrap();
        let got = parse_dir(d.path()).unwrap();
        assert_eq!(
            got,
            [
                entry(HermesFile::Notes, 1, "Note one."),
                entry(HermesFile::Notes, 2, "Note two."),
            ]
        );
    }

    #[test]
    fn unknown_formats_are_refused() {
        let cases: [(&str, Vec<u8>, &str); 4] = [
            ("json", br#"{"entries": ["a", "b"]}"#.to_vec(), "JSON"),
            ("binary", vec![0xff, 0xfe, 0x00, 0x41], "UTF-8"),
            (
                "one long blob",
                "word ".repeat(LINE_MAX / 4).into_bytes(),
                "characters",
            ),
            ("huge", vec![b'a'; 300 * 1024], "bytes"),
        ];
        for (what, bytes, needle) in cases {
            let d = tempfile::TempDir::new().unwrap();
            std::fs::write(d.path().join("USER.md"), &bytes).unwrap();
            match parse_dir(d.path()) {
                Err(MemoryError::Invalid(m)) => {
                    assert!(m.contains("USER.md"), "{what}: {m}");
                    assert!(m.contains(needle), "{what}: {m}");
                    assert!(!m.contains("word word"), "{what}: {m}");
                }
                other => panic!("{what}: {other:?}"),
            }
        }
    }

    #[test]
    fn the_users_name_becomes_the_user_everywhere() {
        let cases = [
            (
                "The user goes by Ana María. ANA MARÍA's cat is Tom; ana loves jazz.",
                "the user's cat is Tom; the user loves jazz.",
            ),
            (
                "Samuel is a friend. The user is called Sam. Sam's sister is Mei.",
                "Samuel is a friend. the user's sister is Mei.",
            ),
            (
                "Émile is the user. Mei drives émile to work.",
                "Mei drives the user to work.",
            ),
            (
                "The user, Sam Lee, likes tea. Lee works at Acme.",
                "the user works at Acme.",
            ),
            (
                "The user's first name: Jo. Jo has a cat named Rex.",
                "the user has a cat named Rex.",
            ),
            (
                "Call the user Kai! Kai-style notes: short.",
                "the user-style notes: short.",
            ),
            // Lowercase after "name is"; "named after" names no one.
            (
                "the user's name is jo. jo is named after Ann. Jo's cat is Ann.",
                "the user is named after Ann. the user's cat is Ann.",
            ),
        ];
        for (text, want) in cases {
            assert_eq!(drop_user_name(text), want, "{text}");
        }
    }

    #[test]
    fn sentences_naming_the_user_are_dropped_before_queueing() {
        let e = entry(
            HermesFile::User,
            1,
            "The user's name is Sam. Sam likes tea.",
        );
        assert_eq!(job(&e, now()).lines[0].text, "the user likes tea.");
        let doc = entry(
            HermesFile::User,
            2,
            "Dr. Lee is the user's doctor. Call the user Sam! Mei is the user's sister?",
        );
        assert_eq!(
            job(&doc, now()).lines[0].text,
            "Dr. Lee is the user's doctor. Mei is the user's sister?"
        );
        // Nothing dropped: the text is queued as it is, line breaks and all.
        let two = entry(HermesFile::Notes, 1, "Line one\nline two. Still here.");
        assert_eq!(job(&two, now()).lines[0].text, two.text);
        // Only the name: skipped and reported, never queued.
        let only = entry(HermesFile::User, 3, "The user's name is Sam.");
        let mut s = Store::open_in_memory().unwrap();
        let q = enqueue(&mut s, &[e.clone(), only.clone()], now()).unwrap();
        assert_eq!(q, [Queued::New(1), Queued::NamesUser]);
        assert_eq!(
            queued_line(&only, Queued::NamesUser).unwrap(),
            "skipped (only names the user): USER.md entry 3"
        );
        let payloads: String = s
            .db()
            .prepare("SELECT group_concat(payload) FROM pending_writes")
            .unwrap()
            .query_row([], |r| r.get(0))
            .unwrap();
        assert!(!payloads.contains("Sam"), "{payloads}");
        assert!(payloads.contains("the user likes tea."), "{payloads}");
        // The key is the whole entry's, so the filter can change without a re-import.
        assert_eq!(s.jobs(&[1]).unwrap()[0].source_key, entry_key(&e));
        assert_eq!(
            dry_run(&[e, only], None).unwrap(),
            "USER.md: 2 entries, 0 look like secrets, 1 only names the user\n\
             MEMORY.md: 0 entries, 0 look like secrets\n\
             would queue 1\n"
        );
    }

    #[test]
    fn an_oversized_entry_is_skipped_not_fatal() {
        let d = tempfile::TempDir::new().unwrap();
        let long = "word ".repeat(240);
        std::fs::write(
            d.path().join("USER.md"),
            format!("Short one.\n§\n{long}\n§\nShort two."),
        )
        .unwrap();
        let es = parse_dir(d.path()).unwrap();
        assert_eq!(es.len(), 3);
        let mut s = Store::open_in_memory().unwrap();
        let q = enqueue(&mut s, &es, now()).unwrap();
        assert_eq!(q, [Queued::New(1), Queued::TooLong, Queued::New(2)]);
        assert_eq!(
            queued_line(&es[1], Queued::TooLong).unwrap(),
            "skipped (too long): USER.md entry 2"
        );
        assert_eq!(
            dry_run(&es, None).unwrap(),
            "USER.md: 3 entries, 0 look like secrets, 1 too long\n\
             MEMORY.md: 0 entries, 0 look like secrets\n\
             would queue 2\n"
        );
        // Every entry oversized: not the format.
        std::fs::write(d.path().join("USER.md"), format!("{long}\n§\n{long}")).unwrap();
        match parse_dir(d.path()) {
            Err(MemoryError::Invalid(m)) => assert!(m.contains("USER.md"), "{m}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_leading_bom_is_stripped() {
        let d = tempfile::TempDir::new().unwrap();
        std::fs::write(
            d.path().join("USER.md"),
            "\u{feff}§\nNote one.\n§\nNote two.\n",
        )
        .unwrap();
        assert_eq!(
            parse_dir(d.path()).unwrap(),
            [
                entry(HermesFile::User, 1, "Note one."),
                entry(HermesFile::User, 2, "Note two."),
            ]
        );
        let key = |text: &str| {
            std::fs::write(d.path().join("USER.md"), text).unwrap();
            entry_key(&parse_dir(d.path()).unwrap()[0])
        };
        assert_eq!(key("\u{feff}Mei is a nurse.\n"), key("Mei is a nurse.\n"));
        std::fs::write(d.path().join("USER.md"), "\u{feff}{\"a\": 1}").unwrap();
        assert!(matches!(parse_dir(d.path()), Err(MemoryError::Invalid(m)) if m.contains("JSON")));
    }

    /// `parse_dir` on another thread, failing instead of hanging if it blocks.
    fn parse_within(path: &Path) -> Result<Vec<HermesEntry>, MemoryError> {
        let (tx, rx) = std::sync::mpsc::channel();
        let p = path.to_path_buf();
        std::thread::spawn(move || tx.send(parse_dir(&p)));
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("parse_dir blocked")
    }

    #[test]
    fn non_regular_files_are_refused_without_blocking() {
        let d = tempfile::TempDir::new().unwrap();
        let fifo = d.path().join("USER.md");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        std::fs::write(d.path().join("MEMORY.md"), "Note one.").unwrap();
        match parse_within(d.path()) {
            Err(MemoryError::Invalid(m)) => {
                assert_eq!(m, "USER.md isn't a regular file");
            }
            other => panic!("{other:?}"),
        }
        // A FIFO alone still counts as there, so the message names it.
        std::fs::remove_file(d.path().join("MEMORY.md")).unwrap();
        assert!(
            matches!(parse_within(d.path()), Err(MemoryError::Invalid(m)) if m.contains("regular"))
        );
        // A link to a device, and a directory.
        std::fs::remove_file(&fifo).unwrap();
        std::os::unix::fs::symlink("/dev/null", &fifo).unwrap();
        assert!(
            matches!(parse_within(d.path()), Err(MemoryError::Invalid(m)) if m.contains("regular"))
        );
        std::fs::remove_file(&fifo).unwrap();
        std::fs::create_dir(&fifo).unwrap();
        assert!(
            matches!(parse_within(d.path()), Err(MemoryError::Invalid(m)) if m.contains("regular"))
        );
        // A link to a regular file is fine.
        std::fs::remove_dir(&fifo).unwrap();
        std::fs::write(d.path().join("real.md"), "Note one.").unwrap();
        std::os::unix::fs::symlink(d.path().join("real.md"), &fifo).unwrap();
        assert_eq!(parse_within(d.path()).unwrap().len(), 1);
    }

    #[test]
    fn totals_pluralise() {
        assert_eq!(
            totals(1, 1, 1, 0, 0),
            "added 1 fact from 1 entry, skipped 1"
        );
        assert_eq!(
            totals(0, 0, 7, 0, 0),
            "added 0 facts from 0 entries, skipped 7"
        );
        assert_eq!(
            totals(4, 6, 1, 1, 2),
            "added 4 facts from 6 entries, skipped 1, failed 1; 2 still queued, monod will finish them"
        );
    }

    #[test]
    fn keys_stable() {
        let e = entry(HermesFile::User, 2, "The user's sister Mei lives in Porto.");
        assert_eq!(
            entry_key(&e),
            "hermes:475ed6d2afec5da6f4039527d70807ce2e627ede94b57d4402ed7c5af620d137"
        );
        // Case, spacing, a final full stop and the position don't change it; the file does.
        let same = entry(
            HermesFile::User,
            9,
            "the user's  sister Mei\nlives in Porto",
        );
        assert_eq!(entry_key(&same), entry_key(&e));
        let notes = entry(HermesFile::Notes, 2, &e.text);
        assert_ne!(entry_key(&notes), entry_key(&e));
    }

    #[test]
    fn job_is_one_user_line() {
        let j = job(&entry(HermesFile::Notes, 1, "Note one."), now());
        assert_eq!(j.source, JobSource::HermesNotes);
        assert_eq!(j.conv, None);
        assert_eq!((j.started, j.ended), (now(), now()));
        assert_eq!(
            j.lines,
            [Line {
                role: Role::User,
                text: "Note one.".into()
            }]
        );
        let u = job(&entry(HermesFile::User, 1, "x"), now());
        assert_eq!(u.source, JobSource::HermesUser);
    }

    fn fixture_entries() -> Vec<HermesEntry> {
        parse_dir(&fixture()).unwrap()
    }

    fn mark_done(s: &mut Store, id: i64, outcome: &Outcome) {
        s.conn()
            .execute(
                "UPDATE pending_writes SET done = 1, payload = '{}', outcome = ?2 WHERE id = ?1",
                rusqlite::params![id, serde_json::to_string(outcome).unwrap()],
            )
            .unwrap();
    }

    #[test]
    fn enqueue_skips_secrets_and_is_idempotent() {
        let mut s = Store::open_in_memory().unwrap();
        let es = fixture_entries();
        let first = enqueue(&mut s, &es, now()).unwrap();
        assert_eq!(
            first,
            [
                Queued::New(1),
                Queued::New(2),
                Queued::New(3),
                Queued::Secret,
                Queued::New(4),
                Queued::New(5),
                Queued::New(6),
            ]
        );
        let jobs = s.jobs(&s.job_ids().unwrap()).unwrap();
        assert_eq!(jobs.len(), 6);
        assert!(jobs.iter().all(|j| j.kind == "hermes" && j.has_payload));
        assert_eq!(jobs[0].source_key, entry_key(&es[0]));
        // The queued payload is the entry's job.
        let (id, j, _) = s.next_job(now()).unwrap().unwrap();
        assert_eq!((id, j), (1, job(&es[0], now())));
        // No secret text reaches the queue.
        let payloads: String = s
            .db()
            .prepare("SELECT group_concat(payload) FROM pending_writes")
            .unwrap()
            .query_row([], |r| r.get(0))
            .unwrap();
        assert!(!payloads.contains("hunter2"));

        // Not written yet: waited for again, not queued twice.
        let again = enqueue(&mut s, &es, now()).unwrap();
        assert_eq!(again[0], Queued::Waiting(1));
        assert_eq!(again[3], Queued::Secret);
        assert_eq!(s.job_ids().unwrap().len(), 6);

        // Written: skipped.
        for id in 1..=6 {
            mark_done(&mut s, id, &Outcome::default());
        }
        let done = enqueue(&mut s, &es, now()).unwrap();
        assert!(
            done.iter()
                .all(|q| matches!(q, Queued::Imported | Queued::Secret)),
            "{done:?}"
        );
        assert_eq!(s.job_ids().unwrap().len(), 6);
    }

    #[test]
    fn a_job_that_failed_every_attempt_is_queued_again() {
        let mut s = Store::open_in_memory().unwrap();
        let es = &fixture_entries()[..1];
        assert_eq!(enqueue(&mut s, es, now()).unwrap(), [Queued::New(1)]);
        for _ in 0..JOB_ATTEMPTS {
            s.fail_job(1, "model call failed", now()).unwrap();
        }
        let j = &s.jobs(&[1]).unwrap()[0];
        assert!(!j.has_payload && j.attempts == JOB_ATTEMPTS, "{j:?}");
        let later = now() + jiff::SignedDuration::from_hours(1);
        assert_eq!(enqueue(&mut s, es, later).unwrap(), [Queued::Retried(1)]);
        let j = &s.jobs(&[1]).unwrap()[0];
        assert!(
            j.has_payload && j.attempts == 0 && j.last_error.is_none(),
            "{j:?}"
        );
        assert_eq!(j.queued, later);
        let (id, payload, _) = s.next_job(later).unwrap().unwrap();
        assert_eq!((id, payload), (1, job(&es[0], later)));
        // Still pending: waited for, not queued again.
        assert_eq!(enqueue(&mut s, es, later).unwrap(), [Queued::Waiting(1)]);
    }

    #[test]
    fn a_job_given_up_on_transport_is_queued_again() {
        let mut s = Store::open_in_memory().unwrap();
        let es = &fixture_entries()[..1];
        assert_eq!(enqueue(&mut s, es, now()).unwrap(), [Queued::New(1)]);
        s.begin_call(1, now()).unwrap();
        s.transport_fail(1, "status 503", now()).unwrap();
        let day = now() + jiff::SignedDuration::from_hours(24);
        s.transport_fail(1, "status 503", day).unwrap();
        let j = &s.jobs(&[1]).unwrap()[0];
        assert!(j.dead && j.attempts == 0, "{j:?}");
        assert_eq!(
            progress(&s, &[1]).unwrap(),
            [Progress::Failed("status 503".into())]
        );
        assert_eq!(
            dry_run(es, Some(&s)).unwrap().lines().last().unwrap(),
            "would queue 1 (0 already imported, 0 already queued)"
        );
        assert_eq!(enqueue(&mut s, es, day).unwrap(), [Queued::Retried(1)]);
        let j = &s.jobs(&[1]).unwrap()[0];
        assert!(!j.dead && j.has_payload, "{j:?}");
        assert_eq!(
            (
                j.attempts,
                j.starts,
                j.transport_fails,
                j.failing_since,
                j.next_try
            ),
            (0, 0, 0, None, None)
        );
        assert_eq!(s.next_job(day).unwrap().unwrap().0, 1);
    }

    #[test]
    fn dry_run_counts_without_text() {
        let es = fixture_entries();
        let out = dry_run(&es, None).unwrap();
        assert_eq!(
            out,
            "USER.md: 4 entries, 1 looks like a secret\n\
             MEMORY.md: 3 entries, 0 look like secrets\n\
             would queue 6\n"
        );
        let mut s = Store::open_in_memory().unwrap();
        enqueue(&mut s, &es[..2], now()).unwrap();
        mark_done(&mut s, 1, &Outcome::default());
        let out = dry_run(&es, Some(&s)).unwrap();
        assert_eq!(
            out,
            "USER.md: 4 entries, 1 looks like a secret\n\
             MEMORY.md: 3 entries, 0 look like secrets\n\
             would queue 4 (1 already imported, 1 already queued)\n"
        );
        for e in &es {
            assert!(!out.contains(&e.text));
        }
    }

    #[test]
    fn progress_and_lines() {
        let mut s = Store::open_in_memory().unwrap();
        let es = fixture_entries();
        let q = enqueue(&mut s, &es[..3], now()).unwrap();
        assert_eq!(q, [Queued::New(1), Queued::New(2), Queued::New(3)]);
        let fact = s
            .insert_fact(
                &NewFact {
                    text: "The user's sister Mei lives in Porto.".into(),
                    kind: FactKind::Fact,
                    valid_from: None,
                    source_conv: None,
                },
                now(),
            )
            .unwrap();
        mark_done(&mut s, 1, &Outcome::default());
        mark_done(
            &mut s,
            2,
            &Outcome {
                added: vec![fact],
                ..Outcome::default()
            },
        );
        for _ in 0..JOB_ATTEMPTS {
            s.fail_job(3, "writer output rejected: bad link", now())
                .unwrap();
        }
        let p = progress(&s, &[1, 2, 3, 99]).unwrap();
        assert_eq!(
            p,
            [
                Progress::NothingNew,
                Progress::Added(vec![fact]),
                Progress::Failed("writer output rejected: bad link".into()),
                Progress::Failed("job is gone".into()),
            ]
        );
        enqueue(&mut s, &es[3..5], now()).unwrap();
        assert_eq!(progress(&s, &[4]).unwrap(), [Progress::Pending]);

        assert_eq!(place(&es[3]), "USER.md entry 5");
        assert_eq!(place(&es[4]), "MEMORY.md entry 1");
        assert_eq!(
            queued_line(&es[3], Queued::Secret).unwrap(),
            "skipped (looks like a secret): USER.md entry 5"
        );
        assert_eq!(
            queued_line(&es[0], Queued::Imported).unwrap(),
            "skipped (already imported): USER.md entry 1"
        );
        assert_eq!(
            queued_line(&es[0], Queued::Waiting(1)).unwrap(),
            "already queued: USER.md entry 1"
        );
        assert_eq!(
            queued_line(&es[0], Queued::Retried(1)).unwrap(),
            "queued again (failed before): USER.md entry 1"
        );
        assert_eq!(queued_line(&es[0], Queued::New(1)), None);

        let text = "The user's sister Mei lives in Porto.";
        assert_eq!(
            done_lines(&s, &es[1], &p[1], false).unwrap(),
            format!("added: {text} (#{fact}, USER.md entry 2)\n")
        );
        assert_eq!(
            done_lines(&s, &es[1], &p[1], true).unwrap(),
            format!("added: #{fact} (USER.md entry 2)\n")
        );
        assert_eq!(
            done_lines(&s, &es[0], &p[0], false).unwrap(),
            "nothing new: USER.md entry 1\n"
        );
        assert_eq!(
            done_lines(&s, &es[2], &p[2], true).unwrap(),
            "failed: writer output rejected: bad link (USER.md entry 3)\n"
        );
    }
}
