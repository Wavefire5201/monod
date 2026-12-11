//! Schema migrations, tracked by `PRAGMA user_version`.
//!
//! Times are INTEGER unix seconds. Forgotten facts stay as id tombstones (`text` and `norm`
//! NULL) so ids are never reused and `superseded_by` links stay valid. While a write queued
//! before the forget is unfinished, a tombstone keeps `forgot_hash`, the SHA-256 of its
//! normalized text, so that write can't bring the fact back; then it is set NULL.

use rusqlite::{Connection, TransactionBehavior};

use super::MemoryError;

/// The schema version this build writes.
pub const VERSION: i64 = 1;

/// Schema v1 (§11.1 plus the plan's additions).
const V1: &str = "
CREATE TABLE facts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    text          TEXT,
    norm          TEXT,
    kind          TEXT NOT NULL CHECK (kind IN ('preference', 'fact', 'event', 'instruction')),
    created       INTEGER NOT NULL,
    valid_from    INTEGER NOT NULL,
    valid_to      INTEGER,
    source_conv   TEXT,
    superseded_by INTEGER REFERENCES facts(id),
    forgotten     INTEGER,
    forgot_hash   TEXT
);
CREATE INDEX facts_norm ON facts(norm);
CREATE INDEX facts_forgot_hash ON facts(forgot_hash) WHERE forgot_hash IS NOT NULL;
CREATE INDEX facts_superseded_by ON facts(superseded_by);

CREATE VIRTUAL TABLE facts_fts USING fts5(
    text,
    content = 'facts',
    content_rowid = 'id',
    tokenize = 'porter unicode61 remove_diacritics 2'
);
-- Facts are never edited in place; only forget may blank the text.
CREATE TRIGGER facts_text_frozen BEFORE UPDATE OF text ON facts
WHEN new.text IS NOT NULL AND new.text IS NOT old.text BEGIN
    SELECT RAISE(ABORT, 'fact text is never edited in place');
END;
CREATE TRIGGER facts_fts_insert AFTER INSERT ON facts WHEN new.text IS NOT NULL BEGIN
    INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER facts_fts_delete AFTER DELETE ON facts WHEN old.text IS NOT NULL BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER facts_fts_update AFTER UPDATE OF text ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text)
        SELECT 'delete', old.id, old.text WHERE old.text IS NOT NULL;
    INSERT INTO facts_fts(rowid, text) SELECT new.id, new.text WHERE new.text IS NOT NULL;
END;

-- 256 x f32 little-endian per row; KNN is a dot-product scan in Rust.
CREATE TABLE facts_vec (
    fact_id INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
    model   TEXT NOT NULL,
    vec     BLOB NOT NULL
);

CREATE TABLE entities (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    name    TEXT NOT NULL,
    kind    TEXT NOT NULL CHECK (kind IN ('person', 'place', 'org', 'thing', 'app')),
    aliases TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(aliases) AND json_type(aliases) = 'array')
);
CREATE UNIQUE INDEX entities_name ON entities(lower(name));

CREATE TABLE fact_entities (
    fact_id   INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    PRIMARY KEY (fact_id, entity_id)
) WITHOUT ROWID;
CREATE INDEX fact_entities_entity ON fact_entities(entity_id);

CREATE TABLE relations (
    id         INTEGER PRIMARY KEY,
    subj_id    INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    pred       TEXT NOT NULL,
    obj_id     INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    valid_from INTEGER NOT NULL,
    valid_to   INTEGER,
    fact_id    INTEGER REFERENCES facts(id) ON DELETE CASCADE
);
CREATE INDEX relations_subj ON relations(subj_id);
CREATE INDEX relations_obj ON relations(obj_id);
CREATE INDEX relations_fact ON relations(fact_id);

CREATE TABLE episodes (
    id      INTEGER PRIMARY KEY,
    conv    TEXT,
    started INTEGER NOT NULL,
    ended   INTEGER,
    summary TEXT
);
CREATE INDEX episodes_conv ON episodes(conv);

CREATE TABLE profile (
    key     TEXT PRIMARY KEY,
    value   TEXT NOT NULL,
    updated INTEGER NOT NULL
);

CREATE TABLE pending_writes (
    id         INTEGER PRIMARY KEY,
    kind       TEXT NOT NULL CHECK (kind IN ('conversation', 'hermes')),
    source_key TEXT NOT NULL UNIQUE,
    payload    TEXT,
    queued     INTEGER NOT NULL,
    attempts   INTEGER NOT NULL DEFAULT 0,
    starts     INTEGER NOT NULL DEFAULT 0,
    transport_fails INTEGER NOT NULL DEFAULT 0,
    failing_since INTEGER,
    next_try   INTEGER,
    last_error TEXT,
    done       INTEGER,
    outcome    TEXT
);
CREATE INDEX pending_writes_todo ON pending_writes(done, next_try);

INSERT INTO entities(name, kind) VALUES ('user', 'person');
";

/// Brings the database up to [`VERSION`] in one immediate transaction. Running it again is
/// a no-op.
///
/// # Errors
/// SQLite failed, or the file was written by a newer mono.
pub fn migrate(conn: &mut Connection) -> Result<(), MemoryError> {
    // Immediate: a second process opening at the same time waits, then sees the new version.
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let version: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
    match version {
        0 => {
            tx.execute_batch(V1)?;
            tx.pragma_update(None, "user_version", VERSION)?;
        }
        VERSION => {}
        v if v > VERSION => {
            return Err(MemoryError::Invalid(format!(
                "schema version {v} is newer than this build ({VERSION})"
            )));
        }
        v => return Err(MemoryError::Invalid(format!("unknown schema version {v}"))),
    }
    tx.commit()?;
    Ok(())
}
