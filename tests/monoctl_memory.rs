//! `monoctl memory` and the doctor memory lines, as a subprocess in a temp XDG tree. Nothing
//! here touches the real state directory, the installed monod or any real model server.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/fake_llm.rs"]
mod fake_llm;

#[path = "support/daemon.rs"]
mod daemon;

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use daemon::spawn_in;
use fake_llm::{Fake, Script};
use jiff::Timestamp;
use mono::memory::{FactKind, NewFact, Store};
use serde_json::{Value, json};
use tempfile::TempDir;

const SISTER: &str = "The user's sister is Mei.";

fn fact(text: &str) -> NewFact {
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

/// A tree whose `memory.db` holds: #1 sister, #2 Porto (ended, replaced by #3 Lisbon), #4
/// forgotten, a profile row and one entity with a relation.
fn seeded() -> TempDir {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state/mono");
    std::fs::create_dir_all(&state).unwrap();
    let mut s = Store::open(&state.join("memory.db")).unwrap();
    s.insert_fact(&fact(SISTER), at("2026-03-01")).unwrap();
    let old = s
        .insert_fact(&fact("The user lived in Porto."), at("2026-01-01"))
        .unwrap();
    let new = s
        .insert_fact(&fact("The user lives in Lisbon."), at("2026-02-01"))
        .unwrap();
    s.supersede(old, new, at("2026-02-01")).unwrap();
    let gone = s
        .insert_fact(&fact("The user dislikes oat milk."), at("2026-03-05"))
        .unwrap();
    s.forget(&[gone], at("2026-03-06")).unwrap();
    s.set_profile("people", Some("Sister Mei"), at("2026-03-01"))
        .unwrap();
    let mei = s
        .upsert_entity("Mei", mono::memory::EntityKind::Person, &[])
        .unwrap();
    s.link(1, mei).unwrap();
    let user = s
        .entities()
        .unwrap()
        .into_iter()
        .find(|e| e.name == "user")
        .unwrap()
        .id;
    s.relate(user, "sister", mei, 1, at("2026-03-01")).unwrap();
    dir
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

fn run(dir: &Path, args: &[&str]) -> Output {
    monoctl(dir).args(args).output().unwrap()
}

/// [`run`] without blocking the runtime that serves the fake model.
async fn run_async(dir: &Path, args: &[&str]) -> Output {
    tokio::process::Command::from(monoctl(dir))
        .args(args)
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

#[test]
fn memory_list_and_all() {
    let d = seeded();
    let o = run(d.path(), &["memory", "list"]);
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(
        out(&o),
        "#1  2026-03-01  fact  The user's sister is Mei.\n#3  2026-02-01  fact  The user lives in Lisbon.\n"
    );
    let o = run(d.path(), &["memory", "list", "--all"]);
    assert_eq!(
        out(&o),
        "#4  (forgotten 2026-03-06)\n\
         #1  2026-03-01  fact  The user's sister is Mei.\n\
         #3  2026-02-01  fact  The user lives in Lisbon.\n\
         #2  2026-01-01  fact  The user lived in Porto.  (until 2026-02-01, \u{2192} #3)\n"
    );
    assert!(!out(&o).contains("oat milk"));
    let o = run(d.path(), &["memory", "list", "--json"]);
    let v: Value = serde_json::from_str(&out(&o)).unwrap();
    assert_eq!(v.as_array().unwrap().len(), 2);
    assert_eq!(v[0]["text"], SISTER);
}

#[test]
fn memory_list_empty_or_missing_db_creates_nothing() {
    let d = TempDir::new().unwrap();
    let o = run(d.path(), &["memory", "list"]);
    assert_eq!(out(&o), "No memories yet.\n");
    assert!(o.status.success());
    assert!(!d.path().join("state/mono/memory.db").exists());
    let d = TempDir::new().unwrap();
    Store::open(&{
        std::fs::create_dir_all(d.path().join("state/mono")).unwrap();
        d.path().join("state/mono/memory.db")
    })
    .unwrap();
    assert_eq!(
        out(&run(d.path(), &["memory", "list"])),
        "No memories yet.\n"
    );
}

#[test]
fn memory_forget_requires_yes() {
    let d = seeded();
    let o = run(d.path(), &["memory", "forget", "1"]);
    assert_eq!(o.status.code(), Some(2), "{}", err(&o));
    assert!(err(&o).contains("--yes"), "{}", err(&o));
    let o = run(d.path(), &["memory", "list"]);
    assert!(out(&o).contains(SISTER));
    let o = run(d.path(), &["memory", "forget", "--yes", "1"]);
    assert!(o.status.success(), "{}", err(&o));
    assert!(
        err(&o).contains(SISTER),
        "names the fact on stderr: {}",
        err(&o)
    );
    assert_eq!(out(&o), "Forgot 1.\n", "stdout is only the result");
    // Unrelated facts survive.
    let rest = out(&run(d.path(), &["memory", "list"]));
    assert!(rest.contains("The user lives in Lisbon."), "{rest}");
    let o = run(d.path(), &["memory", "list"]);
    assert!(!out(&o).contains(SISTER), "{}", out(&o));
    let o = run(d.path(), &["memory", "list", "--all"]);
    assert!(out(&o).contains("#1  (forgotten "), "{}", out(&o));
}

#[test]
fn memory_forget_unknown_ids_exit_1_and_change_nothing() {
    let d = seeded();
    let o = run(d.path(), &["memory", "forget", "--yes", "1", "77", "#4"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(
        err(&o).contains("#4") && err(&o).contains("#77"),
        "{}",
        err(&o)
    );
    assert!(out(&run(d.path(), &["memory", "list"])).contains(SISTER));
    let o = run(d.path(), &["memory", "forget", "--yes", "nope"]);
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn memory_forget_takes_earlier_versions_along() {
    let d = seeded();
    let o = run(d.path(), &["memory", "forget", "--yes", "3"]);
    assert!(
        err(&o).contains("The user lived in Porto.  (earlier version)"),
        "{}",
        err(&o)
    );
    assert!(out(&run(d.path(), &["memory", "list"])).contains(SISTER));
    assert!(out(&o).contains("Forgot 2."), "{}", out(&o));
}

#[tokio::test]
async fn memory_forget_while_monod_runs() {
    let fake = Fake::start(Script::text(&["ok"])).await;
    let dir = seeded();
    let d = spawn_in(
        dir,
        &fake,
        5.0,
        &json!([["wpctl", "get-volume", "Volume: 0.30\n"]]),
        None,
        "false",
        "fake_embedder = true\n",
    );
    let started = Instant::now();
    let o = run_async(d.dir.path(), &["memory", "forget", "--yes", "1"]).await;
    assert!(o.status.success(), "{}", err(&o));
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    let s = Store::open(&d.state_dir().join("memory.db")).unwrap();
    let f = s.facts(&[1]).unwrap();
    assert!(f[0].forgotten.is_some() && f[0].text.is_empty(), "{f:?}");
    // monod keeps running and reads the same file.
    assert!(std::os::unix::net::UnixStream::connect(d.sock()).is_ok());
}

fn keys(v: &Value, found: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                found.push(k.clone());
                keys(x, found);
            }
        }
        Value::Array(a) => a.iter().for_each(|x| keys(x, found)),
        _ => {}
    }
}

#[test]
fn memory_export_roundtrip() {
    let d = seeded();
    let path = d.path().join("export.json");
    let o = run(d.path(), &["memory", "export", path.to_str().unwrap()]);
    assert!(o.status.success(), "{}", err(&o));
    assert!(
        out(&o).is_empty(),
        "file output stays off stdout: {}",
        out(&o)
    );
    let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
    let text = std::fs::read_to_string(&path).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["version"], 1);
    // 4 fact rows: 2 valid, 1 ended with history, 1 tombstone.
    assert_eq!(v["facts"].as_array().unwrap().len(), 4);
    let ended = v["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["id"] == 2)
        .unwrap();
    assert_eq!(ended["superseded_by"], 3);
    assert!(ended["valid_to"].is_string());
    let tomb = v["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["id"] == 4)
        .unwrap();
    assert!(
        tomb["forgotten"].is_string() && tomb.get("text").is_none(),
        "{tomb}"
    );
    assert!(!text.contains("oat milk"));
    assert_eq!(v["entities"].as_array().unwrap().len(), 2, "user + Mei");
    assert_eq!(v["relations"].as_array().unwrap().len(), 1);
    assert_eq!(v["relations"][0]["predicate"], "sister");
    assert_eq!(v["profile"]["people"], "Sister Mei");
    assert!(v["episodes"].is_array());
    let mut found = Vec::new();
    keys(&v, &mut found);
    for k in &found {
        assert!(!k.contains("vec") && !k.contains("payload"), "key {k}");
    }
    // No second write without --force; --force replaces and keeps 0600.
    let o = run(d.path(), &["memory", "export", path.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(err(&o).contains("--force"), "{}", err(&o));
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
    let o = run(
        d.path(),
        &["memory", "export", "--force", path.to_str().unwrap()],
    );
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    // No PATH: stdout.
    let o = run(d.path(), &["memory", "export"]);
    let v2: Value = serde_json::from_str(&out(&o)).unwrap();
    assert_eq!(v2["facts"].as_array().unwrap().len(), 4);
}

#[test]
fn memory_search_fts_only() {
    let d = seeded();
    let o = run(d.path(), &["memory", "search", "sister"]);
    assert!(o.status.success(), "{}", err(&o));
    let so = out(&o);
    assert!(so.starts_with("#1  "), "{so}");
    assert!(so.contains('f') && so.contains(SISTER), "{so}");
    assert!(err(&o).contains("keyword search only"), "{}", err(&o));
    assert!(err(&o).contains("fetch-model"), "{}", err(&o));
    let o = run(d.path(), &["memory", "search", "zebra"]);
    assert_eq!(out(&o), "No matches.\n");
}

/// A config with no providers to probe: doctor must never reach a real model server.
fn quiet_config(dir: &Path) {
    std::fs::create_dir_all(dir.join("config/mono")).unwrap();
    std::fs::write(dir.join("config/mono/config.toml"), "[llm]\norder = []\n").unwrap();
}

fn line<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    text.lines().find(|l| l.starts_with(&format!("{name}:")))
}

#[test]
fn doctor_memory_lines() {
    let d = seeded();
    quiet_config(d.path());
    {
        let s = rusqlite::Connection::open(d.path().join("state/mono/memory.db")).unwrap();
        s.execute(
            "INSERT INTO pending_writes(kind, source_key, payload, queued) VALUES ('conversation', 'k1', '{}', 1)",
            [],
        )
        .unwrap();
    }
    let o = run(d.path(), &["doctor"]);
    let so = out(&o);
    // 2 valid facts after the seed's supersede and forget.
    assert_eq!(
        line(&so, "memory"),
        Some("memory: ok (2 facts, 1 pending)"),
        "{so}"
    );
    assert_eq!(
        line(&so, "embedder"),
        Some("embedder: missing (run monoctl memory fetch-model)"),
        "{so}"
    );
    // Model files of the pinned sizes make it present (sparse files; only sizes are checked).
    let model = d.path().join("cache/mono/models/potion-base-8M");
    std::fs::create_dir_all(&model).unwrap();
    for (name, size) in [
        ("config.json", 202),
        ("tokenizer.json", 683_666),
        ("model.safetensors", 30_236_760),
    ] {
        std::fs::File::create(model.join(name))
            .unwrap()
            .set_len(size)
            .unwrap();
    }
    let so = out(&run(d.path(), &["doctor"]));
    assert_eq!(line(&so, "embedder"), Some("embedder: ok"), "{so}");
    // Loose modes are a warning, not a failure.
    std::fs::set_permissions(
        d.path().join("state/mono/memory.db"),
        std::fs::Permissions::from_mode(0o644),
    )
    .unwrap();
    let so = out(&run(d.path(), &["doctor"]));
    assert!(
        line(&so, "memory")
            .unwrap()
            .starts_with("memory: warn (2 facts, 1 pending; memory.db mode 0644"),
        "{so}"
    );
    // No monod: no "monod memory" line.
    assert!(line(&so, "monod memory").is_none(), "{so}");
}

#[test]
fn doctor_without_a_database_does_not_create_one() {
    let d = TempDir::new().unwrap();
    quiet_config(d.path());
    let so = out(&run(d.path(), &["doctor"]));
    assert_eq!(
        line(&so, "memory"),
        Some("memory: none yet (monod hasn't run)"),
        "{so}"
    );
    assert!(!d.path().join("state/mono/memory.db").exists());
}

#[tokio::test]
async fn doctor_reports_monods_memory_state() {
    let d = TempDir::new().unwrap();
    let state = d.path().join("state/mono");
    std::fs::create_dir_all(&state).unwrap();
    std::fs::write(
        state.join("memory.db"),
        b"not a database at all, just junk bytes",
    )
    .unwrap();
    std::fs::set_permissions(
        state.join("memory.db"),
        std::fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    let fake = Fake::start(Script::text(&["ok"])).await;
    let dm = spawn_in(
        d,
        &fake,
        5.0,
        &json!([]),
        None,
        "false",
        "fake_embedder = true\n",
    );
    let o = run_async(dm.dir.path(), &["doctor"]).await;
    let so = out(&o);
    assert!(
        line(&so, "memory").unwrap().starts_with("memory: fail"),
        "{so}"
    );
    assert_eq!(
        line(&so, "monod memory"),
        Some("monod memory: fail (disabled: database)"),
        "{so}"
    );
    assert_eq!(o.status.code(), Some(1));
}
