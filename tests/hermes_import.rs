//! `monoctl memory import-hermes` over the fixture in `tests/data/hermes`, as a subprocess in a
//! temp XDG tree, with and without a real monod whose writer talks to the fake model.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/fake_llm.rs"]
mod fake_llm;

#[path = "support/daemon.rs"]
mod daemon;

use std::collections::BTreeSet;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use daemon::{Daemon, spawn_in};
use fake_llm::{Fake, Script};
use mono::memory::Store;
use serde_json::{Value, json};
use tempfile::TempDir;

const WRITER: &str = "memory_writer = true\nwriter_poll = 0.05\nfake_embedder = true\n";
const MEI: &str = "The user's sister Mei lives in Porto.";
const LEASE: &str = "The user's lease renews under § 4 of the contract every March.";
const SHORT: &str = "The user likes short spoken answers.";
const STRETCH: &str = "Remind the user to stretch every hour.";
/// Words of every fixture entry, none of which may be printed without being a new fact.
const ENTRY_WORDS: [&str; 7] = [
    "Sam",
    "Mei",
    "lease",
    "hunter2",
    "short spoken",
    "stretch",
    "32 GB",
];

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/hermes")
}

fn monoctl(dir: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_monoctl"));
    c.env_clear()
        .env("PATH", dir.join("nobin"))
        .env("TZ", "UTC")
        .env("HOME", dir.join("home"))
        .env("XDG_RUNTIME_DIR", dir.join("run"))
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .env("XDG_STATE_HOME", dir.join("state"))
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .stdin(Stdio::null());
    c
}

/// `monoctl memory import-hermes ARGS… FIXTURE` without blocking the fake's runtime.
async fn import(dir: &Path, args: &[&str]) -> Output {
    tokio::process::Command::from(monoctl(dir))
        .args(["memory", "import-hermes"])
        .args(args)
        .arg(fixture())
        .output()
        .await
        .unwrap()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// A `save_memory` call adding one fact (no fact for `None`).
fn save(fact: Option<(&str, &str)>, entity: Option<&str>) -> Script {
    let facts = fact.map_or_else(Vec::new, |(text, kind)| {
        vec![
            json!({"text": text, "kind": kind, "entities": entity.into_iter().collect::<Vec<_>>()}),
        ]
    });
    let entities: Vec<Value> = entity
        .into_iter()
        .map(|n| json!({"name": n, "kind": "person", "aliases": []}))
        .collect();
    let args = json!({
        "facts": facts,
        "entities": entities,
        "relations": [],
        "profile": [],
        "episode": "",
    });
    Script::tool("save_memory", &args.to_string())
}

/// The fake's answer to each queued entry, in queue order.
fn answers() -> Vec<Script> {
    vec![
        // USER.md 1: the model breaks N1; the writer must drop it.
        save(Some(("The user's name is Sam.", "fact")), None),
        save(Some((MEI, "fact")), Some("Mei")),
        save(Some((LEASE, "fact")), None),
        // USER.md 5 is a secret and never queued.
        save(Some((SHORT, "preference")), None),
        save(Some((STRETCH, "instruction")), None),
        // MEMORY.md 3, the old assistant's machine: nothing kept.
        save(None, None),
    ]
}

fn spawn_writer(fake: &Fake) -> Daemon {
    spawn_in(
        TempDir::new().unwrap(),
        fake,
        5.0,
        &json!([]),
        None,
        "false",
        WRITER,
    )
}

fn reader(dir: &Path) -> Store {
    Store::open_reader(&dir.join("state/mono/memory.db")).unwrap()
}

fn facts(dir: &Path) -> BTreeSet<String> {
    reader(dir)
        .list(true)
        .unwrap()
        .into_iter()
        .map(|f| f.text)
        .collect()
}

#[tokio::test]
async fn import_idempotent() {
    let fake = Fake::start_seq(answers()).await;
    let d = spawn_writer(&fake);
    let dir = d.dir.path();

    let o = import(dir, &[]).await;
    let text = out(&o);
    assert!(o.status.success(), "{text}\n{}", err(&o));
    for line in [
        "skipped (looks like a secret): USER.md entry 5\n",
        "nothing new: USER.md entry 1\n",
        &format!("added: {MEI} (#1, USER.md entry 2)\n"),
        &format!("added: {LEASE} (#2, USER.md entry 3)\n"),
        &format!("added: {SHORT} (#3, MEMORY.md entry 1)\n"),
        &format!("added: {STRETCH} (#4, MEMORY.md entry 2)\n"),
        "nothing new: MEMORY.md entry 3\n",
    ] {
        assert!(text.contains(line), "{line:?} not in\n{text}");
    }
    assert!(
        text.ends_with("added 4 facts from 6 entries, skipped 1\n"),
        "{text}"
    );
    for word in ["Sam", "hunter2", "32 GB"] {
        assert!(!text.contains(word), "{word} in\n{text}");
    }

    // N1: the name never became a fact or a profile row; the secret never reached the model.
    assert_eq!(
        facts(dir),
        [MEI, LEASE, SHORT, STRETCH]
            .map(str::to_owned)
            .into_iter()
            .collect()
    );
    assert!(reader(dir).profile().unwrap().is_empty());
    let reqs = fake.requests();
    assert_eq!(reqs.len(), 6);
    let sources: Vec<(String, String)> = reqs
        .iter()
        .map(|r| {
            let input: Value =
                serde_json::from_str(r["messages"][1]["content"].as_str().unwrap()).unwrap();
            assert_eq!(input["transcript"].as_array().unwrap().len(), 1);
            assert_eq!(input["transcript"][0]["role"], "user");
            (
                input["source"].as_str().unwrap().to_owned(),
                input["transcript"][0]["text"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert_eq!(sources[0], ("hermes_user".into(), "Sam likes tea.".into()));
    assert_eq!(
        sources[2].1,
        "The user's lease renews under § 4 of the contract\nevery March."
    );
    assert_eq!(sources[3], ("hermes_notes".into(), SHORT.into()));
    for r in &reqs {
        let body = r.to_string();
        assert!(
            !body.contains("hunter2") && !body.contains("name is Sam"),
            "{body}"
        );
    }

    // Again: every entry was imported, and the model hears nothing more.
    let o = import(dir, &[]).await;
    let text = out(&o);
    assert!(o.status.success(), "{text}\n{}", err(&o));
    assert_eq!(
        text,
        "skipped (already imported): USER.md entry 1\n\
         skipped (already imported): USER.md entry 2\n\
         skipped (already imported): USER.md entry 3\n\
         skipped (looks like a secret): USER.md entry 5\n\
         skipped (already imported): MEMORY.md entry 1\n\
         skipped (already imported): MEMORY.md entry 2\n\
         skipped (already imported): MEMORY.md entry 3\n\
         added 0 facts from 0 entries, skipped 7\n"
    );
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(fake.requests().len(), 6);
    assert_eq!(facts(dir).len(), 4);
}

#[tokio::test]
async fn import_quiet_and_no_wait() {
    // The first write takes 1.5 s, so the second run finds every job still queued.
    let mut slow = answers();
    slow[0].chunks[0].0 = Duration::from_millis(1500);
    let fake = Fake::start_seq(slow).await;
    let d = spawn_writer(&fake);
    let dir = d.dir.path();

    let start = Instant::now();
    let o = import(dir, &["--no-wait", "--quiet"]).await;
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(
        out(&o),
        "skipped (looks like a secret): USER.md entry 5\nqueued 6\n"
    );
    assert!(start.elapsed() < Duration::from_secs(2));

    // A later run waits for the jobs already queued, and prints ids, never text.
    let o = import(dir, &["--quiet"]).await;
    let text = out(&o);
    assert!(o.status.success(), "{text}\n{}", err(&o));
    for line in [
        "already queued: USER.md entry 1\n",
        "already queued: MEMORY.md entry 3\n",
        "added: #1 (USER.md entry 2)\n",
        "added: #4 (MEMORY.md entry 2)\n",
        "nothing new: MEMORY.md entry 3\n",
    ] {
        assert!(text.contains(line), "{line:?} not in\n{text}");
    }
    assert!(
        text.ends_with("added 4 facts from 6 entries, skipped 1\n"),
        "{text}"
    );
    for word in ENTRY_WORDS {
        assert!(!text.contains(word), "{word} in\n{text}");
    }
    assert_eq!(facts(dir).len(), 4);
}

#[tokio::test]
async fn import_dry_run_prints_no_text() {
    let dir = TempDir::new().unwrap();
    let o = import(dir.path(), &["--dry-run"]).await;
    assert!(o.status.success(), "{}", err(&o));
    let text = out(&o);
    assert_eq!(
        text,
        "USER.md: 4 entries, 1 looks like a secret\n\
         MEMORY.md: 3 entries, 0 look like secrets\n\
         would queue 6\n"
    );
    for word in ENTRY_WORDS {
        assert!(!text.contains(word), "{word} in\n{text}");
    }
    assert!(!err(&o).contains("Mei"));
    // Nothing is created.
    assert!(!dir.path().join("state").exists());
}

#[tokio::test]
async fn import_without_monod() {
    let dir = TempDir::new().unwrap();
    let o = import(dir.path(), &[]).await;
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(
        out(&o),
        "skipped (looks like a secret): USER.md entry 5\n\
         queued 6; monod will write them when it runs\n"
    );
    let db = dir.path().join("state/mono/memory.db");
    assert_eq!(
        std::fs::metadata(&db).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let s = reader(dir.path());
    let jobs = s.jobs(&s.job_ids().unwrap()).unwrap();
    assert_eq!(jobs.len(), 6);
    assert!(
        jobs.iter()
            .all(|j| j.kind == "hermes" && j.done.is_none() && j.has_payload && j.attempts == 0),
        "{jobs:?}"
    );
    assert!(jobs.iter().all(|j| j.source_key.starts_with("hermes:")));
}

#[tokio::test]
async fn import_refuses_what_it_cannot_read() {
    let dir = TempDir::new().unwrap();
    let o = tokio::process::Command::from(monoctl(dir.path()))
        .args(["memory", "import-hermes"])
        .arg(dir.path().join("nothing-here"))
        .output()
        .await
        .unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", out(&o));
    assert!(
        err(&o).contains("no USER.md or MEMORY.md in"),
        "{}",
        err(&o)
    );
    let o = tokio::process::Command::from(monoctl(dir.path()))
        .args(["memory", "import-hermes"])
        .output()
        .await
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(err(&o).contains("import-hermes PATH"), "{}", err(&o));
    assert!(!dir.path().join("state").exists());
}
