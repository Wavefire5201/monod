//! What `monoctl memory` prints. These functions take a [`Store`] and return text or JSON, so
//! tests can drive them without a process. `monoctl` opens the database directly (WAL), so it
//! works while monod runs and when it doesn't.
//!
//! Forgotten facts are id tombstones (R4): they are listed as `(forgotten DATE)` and exported
//! as `{id, forgotten}`, never with text.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::{BufRead, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use jiff::Timestamp;
use jiff::tz::TimeZone;
use rusqlite::params;
use serde_json::{Map, Value, json};

use super::embed::{
    Embedder, MIN_RAM_MB, ModelSpec, Potion, model_dir, model_present, model_verified,
    system_mem_available_mb,
};
use super::recall::{Hit, RecallOpts, recall, render};
use super::{Fact, MemoryError, Store};
use crate::config::Paths;

/// Where `memory.db` lives.
#[must_use]
pub fn db_path(paths: &Paths) -> PathBuf {
    paths.state.join("memory.db")
}

/// A read-only view of the database, or `None` when no file exists yet (nothing is created).
///
/// # Errors
/// The file exists but won't open or has another schema version.
pub fn open_existing(path: &Path) -> Result<Option<Store>, MemoryError> {
    if !path.exists() {
        return Ok(None);
    }
    Store::open_reader(path).map(Some)
}

fn date(t: Timestamp, tz: &TimeZone) -> String {
    t.to_zoned(tz.clone()).date().to_string()
}

/// One line per fact, newest first: `#12  2026-03-01  fact  The user's sister is Mei.`.
/// With `all`, ended facts carry `(until DATE, → #19)` and forgotten ones show as
/// `#12  (forgotten DATE)`.
#[must_use]
pub fn list_text(facts: &[Fact], tz: &TimeZone) -> String {
    if facts.is_empty() {
        return "No memories yet.\n".into();
    }
    let mut out = String::new();
    for f in facts {
        if let Some(t) = f.forgotten {
            let _ = writeln!(out, "#{}  (forgotten {})", f.id, date(t, tz));
            continue;
        }
        let _ = write!(
            out,
            "#{}  {}  {}  {}",
            f.id,
            date(f.valid_from, tz),
            f.kind.as_str(),
            f.text
        );
        if let Some(t) = f.valid_to {
            match f.superseded_by {
                Some(n) => {
                    let _ = write!(out, "  (until {}, → #{n})", date(t, tz));
                }
                None => {
                    let _ = write!(out, "  (until {})", date(t, tz));
                }
            }
        }
        out.push('\n');
    }
    out
}

fn fact_json(f: &Fact) -> Value {
    if let Some(t) = f.forgotten {
        return json!({"id": f.id, "forgotten": t.to_string()});
    }
    json!({
        "id": f.id,
        "text": f.text,
        "kind": f.kind.as_str(),
        "created": f.created.to_string(),
        "valid_from": f.valid_from.to_string(),
        "valid_to": f.valid_to.map(|t| t.to_string()),
        "superseded_by": f.superseded_by,
        "source_conv": f.source_conv,
    })
}

/// `list --json`: an array of fact objects (tombstones are `{id, forgotten}`).
#[must_use]
pub fn list_json(facts: &[Fact]) -> Value {
    Value::Array(facts.iter().map(fact_json).collect())
}

/// Recalls up to `k` facts for `query` as of now, with the vector leg only when `emb` is set.
///
/// # Errors
/// SQLite fails.
pub fn search(
    store: &Store,
    emb: Option<&dyn Embedder>,
    query: &str,
) -> Result<Vec<Hit>, MemoryError> {
    recall(store, emb, query, &RecallOpts::new(Timestamp::now()))
}

/// `#12  0.033  fv   2026-03-01: The user's sister is Mei.` per hit: id, score, the legs that
/// found it (`f` keyword, `v` vector, `e` entity) and the line recall would give the model.
#[must_use]
pub fn search_text(hits: &[Hit], tz: &TimeZone) -> String {
    if hits.is_empty() {
        return "No matches.\n".into();
    }
    let mut out = String::new();
    for h in hits {
        let via: String = [(h.via.fts, 'f'), (h.via.vec, 'v'), (h.via.entity, 'e')]
            .into_iter()
            .filter_map(|(on, c)| on.then_some(c))
            .collect();
        let line = render(std::slice::from_ref(h), tz, usize::MAX)
            .pop()
            .unwrap_or_default();
        let _ = writeln!(out, "#{}  {:.3}  {:<3}  {line}", h.fact.id, h.score, via);
    }
    out
}

/// The potion embedder when its files are present and RAM allows, else `None` and why.
#[must_use]
pub fn load_embedder(paths: &Paths, spec: &ModelSpec) -> (Option<Box<dyn Embedder>>, String) {
    let dir = model_dir(paths, spec.name);
    if !model_present(&dir, spec) {
        return (
            None,
            "model not fetched (run monoctl memory fetch-model)".into(),
        );
    }
    if system_mem_available_mb().is_some_and(|mb| mb < MIN_RAM_MB) {
        return (None, "not enough free RAM to load the model".into());
    }
    match Potion::load(&dir) {
        Ok(p) => (Some(Box::new(p)), String::new()),
        Err(e) => (None, e.to_string()),
    }
}

/// The whole memory as JSON: `{version: 1, facts, entities, relations, episodes, profile}`.
/// No vectors and no queued writer payloads; forgotten facts are `{id, forgotten}`.
///
/// # Errors
/// SQLite fails.
pub fn export(store: &Store) -> Result<Value, MemoryError> {
    // One snapshot for every query, so a writer committing mid-export can't tear it.
    let _snapshot = store.db().unchecked_transaction()?;
    let facts = store.list(true)?;
    let entities: Vec<Value> = store
        .entities()?
        .into_iter()
        .map(|e| json!({"id": e.id, "name": e.name, "kind": e.kind.as_str(), "aliases": e.aliases}))
        .collect();
    let db = store.db();
    let mut relations = Vec::new();
    let mut st = db.prepare(
        "SELECT r.id, s.name, r.pred, o.name, r.valid_from, r.valid_to, r.fact_id
         FROM relations r JOIN entities s ON s.id = r.subj_id JOIN entities o ON o.id = r.obj_id
         ORDER BY r.id",
    )?;
    let rows = st.query_map([], |r| {
        let ts = |i| -> rusqlite::Result<Option<String>> {
            Ok(r.get::<_, Option<i64>>(i)?
                .and_then(|s| Timestamp::from_second(s).ok())
                .map(|t| t.to_string()))
        };
        Ok(json!({
            "id": r.get::<_, i64>(0)?,
            "subject": r.get::<_, String>(1)?,
            "predicate": r.get::<_, String>(2)?,
            "object": r.get::<_, String>(3)?,
            "valid_from": ts(4)?,
            "valid_to": ts(5)?,
            "fact_id": r.get::<_, Option<i64>>(6)?,
        }))
    })?;
    for row in rows {
        relations.push(row?);
    }
    let mut episodes = Vec::new();
    let mut st =
        db.prepare("SELECT id, conv, started, ended, summary FROM episodes ORDER BY id")?;
    let rows = st.query_map([], |r| {
        let ts = |i| -> rusqlite::Result<Option<String>> {
            Ok(r.get::<_, Option<i64>>(i)?
                .and_then(|s| Timestamp::from_second(s).ok())
                .map(|t| t.to_string()))
        };
        Ok(json!({
            "id": r.get::<_, i64>(0)?,
            "conv": r.get::<_, Option<String>>(1)?,
            "started": ts(2)?,
            "ended": ts(3)?,
            "summary": r.get::<_, Option<String>>(4)?,
        }))
    })?;
    for row in rows {
        episodes.push(row?);
    }
    let profile: Map<String, Value> = store
        .profile()?
        .into_iter()
        .map(|(k, v)| (k, Value::String(v)))
        .collect();
    Ok(json!({
        "version": 1,
        "facts": list_json(&facts),
        "entities": entities,
        "relations": relations,
        "episodes": episodes,
        "profile": profile,
    }))
}

/// Writes `json` to `path`, created 0600. An existing file is an error unless `force`; then
/// a 0600 temp file in the same directory is renamed over it. Nothing follows a symlink.
///
/// # Errors
/// [`MemoryError::Io`]: the file exists (without `force`), is a symlink, or can't be written.
pub fn write_export(path: &Path, json: &Value, force: bool) -> Result<(), MemoryError> {
    let io =
        |what: &str, e: &std::io::Error| MemoryError::Io(format!("{what} {}: {e}", path.display()));
    if std::fs::symlink_metadata(path).is_ok_and(|m| m.is_symlink()) {
        return Err(MemoryError::Io(format!("{} is a symlink", path.display())));
    }
    let mut text =
        serde_json::to_string_pretty(json).map_err(|e| MemoryError::Invalid(e.to_string()))?;
    text.push('\n');
    #[allow(clippy::cast_possible_wrap, reason = "a small flag set")]
    let nofollow = rustix::fs::OFlags::NOFOLLOW.bits() as i32;
    let create = |p: &Path| {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(nofollow)
            .open(p)
    };
    let write = |p: &Path| -> Result<(), MemoryError> {
        let mut f = create(p).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                MemoryError::Io(format!("{} exists; use --force", path.display()))
            } else {
                io("creating", &e)
            }
        })?;
        f.write_all(text.as_bytes())
            .map_err(|e| io("writing", &e))?;
        f.sync_all().map_err(|e| io("syncing", &e))
    };
    if !force {
        return write(path);
    }
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let result =
        write(&tmp).and_then(|()| std::fs::rename(&tmp, path).map_err(|e| io("replacing", &e)));
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// One line from `input`; only `y`/`yes` (any case) is yes. EOF and errors are no.
pub fn read_yes<R: BufRead + ?Sized>(input: &mut R) -> bool {
    let mut line = String::new();
    input.read_line(&mut line).is_ok_and(|n| n > 0)
        && matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

/// How `forget` gets its go-ahead.
pub enum Consent<'a> {
    /// `--yes`.
    Yes,
    /// A terminal: ask `[y/N]` and read the answer here.
    Ask(&'a mut dyn BufRead),
    /// No terminal and no `--yes`: refuse.
    Unavailable,
}

/// What `forget` did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Forgot {
    /// This many rows were erased (the named facts and their earlier versions).
    Done {
        /// Rows erased.
        erased: usize,
        /// The WAL checkpoint was blocked, so text may stay on disk for now.
        text_may_remain: bool,
    },
    /// The answer wasn't yes; nothing changed.
    Declined,
    /// Needs `--yes` or a terminal; nothing changed.
    NeedsYes,
    /// These ids are not memories (or already forgotten); nothing changed.
    Unknown(Vec<i64>),
}

/// Forgets `ids` and their earlier versions (the same hard delete monod runs), after naming
/// the facts and getting consent. All-or-nothing: one unknown id stops the lot.
///
/// # Errors
/// SQLite fails, or `out` can't be written.
pub fn forget(
    store: &mut Store,
    ids: &[i64],
    consent: Consent<'_>,
    out: &mut dyn Write,
) -> Result<Forgot, MemoryError> {
    let io = |e: std::io::Error| MemoryError::Io(e.to_string());
    let want: BTreeSet<i64> = ids.iter().copied().collect();
    let found = store.facts(&ids_vec(&want))?;
    let unknown: Vec<i64> = want
        .iter()
        .copied()
        .filter(|id| !found.iter().any(|f| f.id == *id && f.forgotten.is_none()))
        .collect();
    if !unknown.is_empty() {
        return Ok(Forgot::Unknown(unknown));
    }
    if matches!(consent, Consent::Unavailable) {
        return Ok(Forgot::NeedsYes);
    }
    let chain = store.chain_ids(ids)?;
    let tz = TimeZone::system();
    for f in store.facts(&ids_vec(&chain))? {
        let note = if want.contains(&f.id) {
            ""
        } else {
            "  (earlier version)"
        };
        writeln!(
            out,
            "#{}  {}  {}{note}",
            f.id,
            date(f.valid_from, &tz),
            f.text
        )
        .map_err(io)?;
    }
    if let Consent::Ask(input) = consent {
        write!(out, "Forget these? [y/N] ").map_err(io)?;
        out.flush().map_err(io)?;
        if !read_yes(input) {
            return Ok(Forgot::Declined);
        }
    }
    let r = store.forget_report(ids, Timestamp::now())?;
    Ok(Forgot::Done {
        erased: r.erased,
        text_may_remain: r.text_may_remain,
    })
}

fn ids_vec(set: &BTreeSet<i64>) -> Vec<i64> {
    set.iter().copied().collect()
}

/// What `doctor` learns from `memory.db` without changing it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbInfo {
    /// Valid facts.
    pub facts: u64,
    /// Writer jobs not done yet.
    pub pending: u64,
    /// Files or the directory that are group- or world-accessible, as `name mode`.
    pub loose: Vec<String>,
}

/// Opens `memory.db` read-only and counts. `None` when it doesn't exist (doctor never
/// creates or migrates it).
///
/// # Errors
/// The file won't open or is not at this build's schema.
pub fn inspect(path: &Path) -> Result<Option<DbInfo>, MemoryError> {
    let Some(store) = open_existing(path)? else {
        return Ok(None);
    };
    let facts = store.count_valid()?;
    let pending: i64 = store.db().query_row(
        "SELECT count(*) FROM pending_writes WHERE done IS NULL",
        params![],
        |r| r.get(0),
    )?;
    let mut loose = Vec::new();
    let mut names = vec![path.to_path_buf()];
    for suffix in ["-wal", "-shm"] {
        let mut s = path.as_os_str().to_owned();
        s.push(suffix);
        names.push(PathBuf::from(s));
    }
    if let Some(dir) = path.parent() {
        names.push(dir.to_path_buf());
    }
    for p in names {
        if let Ok(m) = std::fs::metadata(&p) {
            let mode = m.mode() & 0o777;
            if mode & 0o077 != 0 {
                let name = p
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                loose.push(format!("{name} mode {mode:04o}"));
            }
        }
    }
    Ok(Some(DbInfo {
        facts,
        pending: u64::try_from(pending).unwrap_or(0),
        loose,
    }))
}

/// When the pinned model is already in `dir` and verified, prints its files and `ok` and
/// returns `true`; the caller then has nothing to fetch.
///
/// # Errors
/// A file exists but can't be read, or `out` can't be written.
pub fn report_if_present(
    dir: &Path,
    spec: &ModelSpec,
    out: &mut dyn Write,
) -> Result<bool, MemoryError> {
    let io = |e: std::io::Error| MemoryError::Io(e.to_string());
    if !model_verified(dir, spec)? {
        return Ok(false);
    }
    writeln!(out, "{} already present in {}", spec.name, dir.display()).map_err(io)?;
    print_files(spec, out).map_err(io)?;
    writeln!(out, "ok").map_err(io)?;
    Ok(true)
}

/// One `SIZE  NAME` line per model file.
///
/// # Errors
/// `out` can't be written.
pub fn print_files(spec: &ModelSpec, out: &mut dyn Write) -> std::io::Result<()> {
    for f in spec.files {
        writeln!(out, "{:>10}  {}", f.size, f.name)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::io::Cursor;
    use std::os::unix::fs::PermissionsExt;

    use super::*;
    use crate::memory::embed::{ModelFile, model_dir};
    use crate::memory::{FactKind, NewFact};

    fn nf(text: &str) -> NewFact {
        NewFact {
            text: text.into(),
            kind: FactKind::Fact,
            valid_from: None,
            source_conv: Some("c1".into()),
        }
    }

    fn at(day: &str) -> Timestamp {
        format!("{day}T12:00:00Z").parse().unwrap()
    }

    #[test]
    fn list_has_ids_dates_kinds_and_markers() {
        let mut s = Store::open_in_memory().unwrap();
        let sis = s
            .insert_fact(&nf("The user's sister is Mei."), at("2026-03-01"))
            .unwrap();
        let old = s
            .insert_fact(&nf("The user lives in Porto."), at("2026-01-01"))
            .unwrap();
        let new = s
            .insert_fact(&nf("The user lives in Lisbon."), at("2026-02-01"))
            .unwrap();
        s.supersede(old, new, at("2026-02-01")).unwrap();
        let tz = TimeZone::UTC;
        let now = list_text(&s.list(false).unwrap(), &tz);
        assert_eq!(
            now,
            format!(
                "#{sis}  2026-03-01  fact  The user's sister is Mei.\n#{new}  2026-02-01  fact  The user lives in Lisbon.\n"
            )
        );
        let all = list_text(&s.list(true).unwrap(), &tz);
        assert!(
            all.contains(&format!(
                "#{old}  2026-01-01  fact  The user lives in Porto.  (until 2026-02-01, → #{new})"
            )),
            "{all}"
        );
    }

    #[test]
    fn empty_store_says_so() {
        let s = Store::open_in_memory().unwrap();
        assert_eq!(
            list_text(&s.list(false).unwrap(), &TimeZone::UTC),
            "No memories yet.\n"
        );
    }

    #[test]
    fn forgotten_rows_are_tombstones_in_text_json_and_export() {
        let mut s = Store::open_in_memory().unwrap();
        let a = s
            .insert_fact(&nf("Secret sauce is oat milk."), at("2026-03-01"))
            .unwrap();
        s.insert_fact(&nf("The user likes tea."), at("2026-03-02"))
            .unwrap();
        s.forget(&[a], at("2026-04-01")).unwrap();
        let tz = TimeZone::UTC;
        let facts = s.list(true).unwrap();
        let text = list_text(&facts, &tz);
        assert!(
            text.contains(&format!("#{a}  (forgotten 2026-04-01)\n")),
            "{text}"
        );
        let everything = format!("{text}{}{}", list_json(&facts), export(&s).unwrap());
        assert!(!everything.contains("oat milk"), "{everything}");
        let tomb = &export(&s).unwrap()["facts"];
        assert!(
            tomb.as_array()
                .unwrap()
                .iter()
                .any(|f| f["id"] == a && f.get("text").is_none())
        );
    }

    #[test]
    fn forget_needs_consent_and_names_the_facts() {
        let mut s = Store::open_in_memory().unwrap();
        let old = s
            .insert_fact(&nf("The user lives in Porto."), at("2026-01-01"))
            .unwrap();
        let new = s
            .insert_fact(&nf("The user lives in Lisbon."), at("2026-02-01"))
            .unwrap();
        s.supersede(old, new, at("2026-02-01")).unwrap();
        let mut out = Vec::new();
        assert_eq!(
            forget(&mut s, &[new], Consent::Unavailable, &mut out).unwrap(),
            Forgot::NeedsYes
        );
        assert_eq!(s.count_valid().unwrap(), 1);
        // EOF is a no.
        let mut eof = Cursor::new(Vec::new());
        assert_eq!(
            forget(&mut s, &[new], Consent::Ask(&mut eof), &mut out).unwrap(),
            Forgot::Declined
        );
        let mut no = Cursor::new(b"n\n".to_vec());
        assert_eq!(
            forget(&mut s, &[new], Consent::Ask(&mut no), &mut out).unwrap(),
            Forgot::Declined
        );
        assert_eq!(s.count_valid().unwrap(), 1);
        let shown = String::from_utf8(out).unwrap();
        assert!(shown.contains("The user lives in Lisbon."), "{shown}");
        assert!(
            shown.contains("The user lives in Porto.  (earlier version)"),
            "{shown}"
        );
        assert!(shown.contains("Forget these? [y/N] "), "{shown}");
        let mut yes = Cursor::new(b"Y\n".to_vec());
        let r = forget(&mut s, &[new], Consent::Ask(&mut yes), &mut Vec::new()).unwrap();
        assert_eq!(
            r,
            Forgot::Done {
                erased: 2,
                text_may_remain: false
            }
        );
        assert_eq!(s.count_valid().unwrap(), 0);
    }

    #[test]
    fn unknown_and_already_forgotten_ids_stop_everything() {
        let mut s = Store::open_in_memory().unwrap();
        let a = s
            .insert_fact(&nf("The user likes tea."), at("2026-03-01"))
            .unwrap();
        let b = s
            .insert_fact(&nf("The user likes jazz."), at("2026-03-01"))
            .unwrap();
        s.forget(&[b], at("2026-03-02")).unwrap();
        let r = forget(&mut s, &[a, b, 999], Consent::Yes, &mut Vec::new()).unwrap();
        assert_eq!(r, Forgot::Unknown(vec![b, 999]));
        assert_eq!(s.count_valid().unwrap(), 1);
    }

    #[test]
    fn export_writes_private_files_and_refuses_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("out.json");
        let j = json!({"version": 1});
        write_export(&p, &j, false).unwrap();
        assert_eq!(std::fs::metadata(&p).unwrap().mode() & 0o777, 0o600);
        let e = write_export(&p, &j, false).unwrap_err();
        assert!(e.to_string().contains("--force"), "{e}");
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_export(&p, &json!({"version": 1, "n": 2}), true).unwrap();
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, ["out.json"], "no temp file left behind");
        assert_eq!(std::fs::metadata(&p).unwrap().mode() & 0o777, 0o600);
        let back: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        assert_eq!(back["n"], 2);
        let link = dir.path().join("link.json");
        std::os::unix::fs::symlink(&p, &link).unwrap();
        assert!(write_export(&link, &j, true).is_err());
    }

    #[test]
    fn search_text_shows_legs() {
        let mut s = Store::open_in_memory().unwrap();
        s.insert_fact(&nf("The user's sister is Mei."), at("2026-03-01"))
            .unwrap();
        let hits = search(&s, None, "sister").unwrap();
        let text = search_text(&hits, &TimeZone::UTC);
        assert!(
            text.contains("f    2026-03-01: The user's sister is Mei."),
            "{text}"
        );
    }

    const HELLO: ModelSpec = ModelSpec {
        name: "test-model",
        repo: "test/test",
        revision: "0",
        files: &[ModelFile {
            name: "hello.txt",
            size: 5,
            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        }],
    };

    #[test]
    fn fetch_model_already_present_does_nothing() {
        let paths = Paths {
            config: "/nonexistent".into(),
            state: "/nonexistent".into(),
            cache: tempfile::tempdir().unwrap().keep(),
            runtime: "/nonexistent".into(),
        };
        let dir = model_dir(&paths, HELLO.name);
        let mut out = Vec::new();
        assert!(!report_if_present(&dir, &HELLO, &mut out).unwrap());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("hello.txt"), "hello").unwrap();
        assert!(report_if_present(&dir, &HELLO, &mut out).unwrap());
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("test-model already present in"), "{text}");
        assert!(text.contains("         5  hello.txt"), "{text}");
        assert!(text.ends_with("ok\n"), "{text}");
        // A corrupted file is not "present".
        std::fs::write(dir.join("hello.txt"), "jello").unwrap();
        assert!(!report_if_present(&dir, &HELLO, &mut Vec::new()).unwrap());
        std::fs::remove_dir_all(&paths.cache).unwrap();
    }

    #[test]
    fn inspect_counts_and_flags_loose_modes() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("mono/memory.db");
        assert_eq!(inspect(&p).unwrap(), None);
        assert!(!p.exists(), "doctor must not create the db");
        let mut s = Store::open(&p).unwrap();
        s.insert_fact(&nf("The user likes tea."), at("2026-03-01"))
            .unwrap();
        let info = inspect(&p).unwrap().unwrap();
        assert_eq!((info.facts, info.pending), (1, 0));
        assert!(info.loose.is_empty(), "{:?}", info.loose);
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        let info = inspect(&p).unwrap().unwrap();
        assert_eq!(info.loose, ["memory.db mode 0644"]);
        for (name, m) in [("memory.db-wal", 0o640), ("memory.db-shm", 0o664)] {
            let f = dir.path().join("mono").join(name);
            assert!(f.exists(), "{name} exists while the store is open");
            std::fs::set_permissions(&f, std::fs::Permissions::from_mode(m)).unwrap();
        }
        std::fs::set_permissions(
            dir.path().join("mono"),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        let info = inspect(&p).unwrap().unwrap();
        assert_eq!(
            info.loose,
            [
                "memory.db mode 0644",
                "memory.db-wal mode 0640",
                "memory.db-shm mode 0664",
                "mono mode 0755"
            ]
        );
        std::fs::set_permissions(
            dir.path().join("mono"),
            std::fs::Permissions::from_mode(0o700),
        )
        .unwrap();
    }
}
