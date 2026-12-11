//! Memory in turns: recall into the last user message over the real `monod`, the DB profile
//! kept out of the system prompt, and in process the 150 ms recall deadline.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/fake_llm.rs"]
mod fake_llm;

#[path = "support/daemon.rs"]
mod daemon;

use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use daemon::{Client, Daemon, spawn_in};
use fake_llm::{Fake, Script};
use mono::agent::{AgentCtx, TurnReport, run_turn};
use mono::config::{Config, Paths};
use mono::llm::{Client as LlmClient, Router};
use mono::memory::embed::{Embedder, EmbedderSlot, HashEmbedder, IDLE_UNLOAD};
use mono::memory::{FactKind, Memory, NewFact, Store};
use mono::protocol::{ClientMsg, ServerMsg, Timings};
use mono::tools::{FakeRunner, Registry, ToolCtx};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

const SISTER: &str = "The user's sister is Mei.";

fn fact(text: &str) -> NewFact {
    NewFact {
        text: text.into(),
        kind: FactKind::Fact,
        valid_from: None,
        source_conv: None,
    }
}

/// A temp dir whose `memory.db` holds three valid facts, one ended one and a profile row.
fn seeded_dir() -> TempDir {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state/mono");
    std::fs::create_dir_all(&state).unwrap();
    let mut s = Store::open(&state.join("memory.db")).unwrap();
    let t = jiff::Timestamp::now();
    s.insert_fact(&fact(SISTER), t).unwrap();
    s.insert_fact(&fact("Mei works as a nurse."), t).unwrap();
    let old = s.insert_fact(&fact("The user lived in Porto."), t).unwrap();
    let new = s
        .insert_fact(&fact("The user lives in Lisbon."), t)
        .unwrap();
    s.supersede(old, new, t).unwrap();
    s.set_profile("people", Some("Sister Mei, a nurse"), t)
        .unwrap();
    s.set_profile("voice", Some("Speak like a pirate"), t)
        .unwrap();
    dir
}

fn spawn_seeded(fake: &Fake) -> Daemon {
    spawn_in(
        seeded_dir(),
        fake,
        5.0,
        &json!([["wpctl", "get-volume", "Volume: 0.30\n"]]),
        None,
        "false",
        "fake_embedder = true\n",
    )
}

fn messages(fake: &Fake, i: usize) -> Vec<Value> {
    fake.requests()[i]["messages"].as_array().unwrap().clone()
}

fn content(m: &Value) -> &str {
    m["content"].as_str().unwrap()
}

fn timings(msgs: &[ServerMsg]) -> Timings {
    match msgs.last() {
        Some(ServerMsg::Done { timings, .. }) => timings.clone(),
        other => panic!("expected done, got {other:?}"),
    }
}

async fn status(c: &mut Client) -> mono::protocol::StatusInfo {
    c.send(&ClientMsg::Status).await;
    match c.recv().await {
        ServerMsg::Status(s) => s,
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn recall_reaches_the_model() {
    let fake = Fake::start(Script::text(&["Her name is Mei."])).await;
    let d = spawn_seeded(&fake);
    let mut c = Client::connect(&d.sock()).await;
    let s = status(&mut c).await;
    assert_eq!((s.memory_facts, s.memory.as_str()), (3, "on"));
    c.ask("c1", "what's my sister's name").await;
    let t = timings(&c.turn().await);
    let msgs = messages(&fake, 0);
    let last = content(msgs.last().unwrap());
    assert_eq!(msgs.last().unwrap()["role"], "user");
    assert!(last.contains("memories:\n"), "{last}");
    assert!(last.contains(SISTER), "{last}");
    assert!(
        last.ends_with("</context>\nwhat's my sister's name"),
        "{last}"
    );
    let system = content(&msgs[0]);
    assert!(
        !system.contains("memories:") && !system.contains("Mei"),
        "{system}"
    );
    // Reported, and not counted as overhead.
    let recall = t.recall_ms.expect("recall measured");
    assert!(t.overhead_ms <= t.total_ms - recall, "{t:?}");
    assert_eq!(status(&mut c).await.memory_facts, 3);
}

#[tokio::test]
async fn db_profile_never_in_system_prompt() {
    let fake = Fake::start(Script::text(&["Hi."])).await;
    let d = spawn_seeded(&fake);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "hello").await;
    c.turn().await;
    let msgs = messages(&fake, 0);
    let system = content(&msgs[0]);
    for row in ["Sister Mei", "pirate", "people:", "voice:"] {
        assert!(!system.contains(row), "{row} in {system}");
    }
}

#[tokio::test]
async fn memories_stay_out_of_history() {
    let fake = Fake::start_seq(vec![
        Script::text(&["Her name is Mei."]),
        Script::text(&["She is a nurse."]),
    ])
    .await;
    let d = spawn_seeded(&fake);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "what's my sister's name").await;
    c.turn().await;
    c.ask("c1", "what does Mei do for work").await;
    c.turn().await;
    let msgs = messages(&fake, 1);
    let roles: Vec<&str> = msgs.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["system", "user", "assistant", "user"]);
    assert!(
        !content(&msgs[1]).contains("memories:"),
        "{}",
        content(&msgs[1])
    );
    assert!(content(&msgs[1]).ends_with("what's my sister's name"));
    let last = content(&msgs[3]);
    assert!(
        last.contains("memories:\n") && last.contains("nurse"),
        "{last}"
    );
}

#[tokio::test]
async fn fast_path_skips_recall() {
    let fake = Fake::start(Script::text(&["unused"])).await;
    let d = spawn_seeded(&fake);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "volume 30").await;
    let t = timings(&c.turn().await);
    assert_eq!(t.recall_ms, None, "{t:?}");
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn unreadable_memory_db_leaves_monod_running() {
    let fake = Fake::start(Script::text(&["Hi."])).await;
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state/mono");
    std::fs::create_dir_all(&state).unwrap();
    std::fs::write(state.join("memory.db"), b"not a database, just junk bytes").unwrap();
    let d = spawn_in(dir, &fake, 5.0, &json!([]), None, "false", "");
    let mut c = Client::connect(&d.sock()).await;
    let s = status(&mut c).await;
    assert_eq!(
        (s.memory_facts, s.memory.as_str()),
        (0, "disabled: database")
    );
    c.ask("c1", "hello").await;
    let t = timings(&c.turn().await);
    assert_eq!(t.recall_ms, None, "{t:?}");
    assert!(!content(messages(&fake, 0).last().unwrap()).contains("memories:"));
}

// In process: the deadline inside a turn.

fn agent(fake: &Fake, memory: Memory) -> Rc<AgentCtx> {
    let dir = TempDir::new().unwrap();
    let p = dir.path().join("config.toml");
    std::fs::write(
        &p,
        format!(
            "[llm]\norder = [\"local\"]\n[llm.local]\nurl = \"{}\"\nmodel = \"qwen4\"\n",
            fake.base_url()
        ),
    )
    .unwrap();
    let config = Config::load(Some(&p)).unwrap();
    let paths = Paths {
        config: "/c".into(),
        state: "/s".into(),
        cache: "/k".into(),
        runtime: "/r".into(),
    };
    let ctx = ToolCtx::new(
        Rc::new(FakeRunner::new()),
        Rc::new(config.clone()),
        Rc::new(paths),
    )
    .unwrap();
    let router = Router::new(LlmClient::new().unwrap(), config.llm.clone());
    Rc::new(
        AgentCtx::new(router, Registry::new(Vec::new()), ctx, &config).with_memory(Rc::new(memory)),
    )
}

fn memory() -> Memory {
    let mut s = Store::open_in_memory().unwrap();
    s.insert_fact(&fact(SISTER), jiff::Timestamp::now())
        .unwrap();
    let slot = EmbedderSlot::new(
        Box::new(|| Ok(Arc::new(HashEmbedder) as Arc<dyn Embedder>)),
        Box::new(|| Some(4096)),
        IDLE_UNLOAD,
    );
    Memory::from_parts(s, slot)
}

async fn turn(a: &Rc<AgentCtx>, text: &str) -> TurnReport {
    let (tx, mut rx) = mpsc::channel(64);
    let confirm = || {
        let (t, r) = oneshot::channel();
        let _ = t.send(false);
        (1, r)
    };
    let mut history = VecDeque::new();
    let r = run_turn(
        a,
        &mut history,
        text,
        &tx,
        "c1",
        CancellationToken::new(),
        &confirm,
    )
    .await
    .unwrap();
    drop(tx);
    while rx.recv().await.is_some() {}
    r
}

/// Holds `m`'s recall lock on another thread for `hold`; returns once it is held.
fn hold(m: &Memory, hold: Duration) -> std::thread::JoinHandle<()> {
    let lock = m.reader_lock().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let h = std::thread::spawn(move || {
        let g = lock.blocking_lock();
        tx.send(()).unwrap();
        std::thread::sleep(hold);
        drop(g);
    });
    rx.recv().unwrap();
    h
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(2)
        .build()
        .unwrap()
}

#[test]
fn blocked_recall_lets_the_turn_go_on() {
    runtime().block_on(async {
        let fake = Fake::start(Script::text(&["I don't know."])).await;
        let m = memory();
        let held = hold(&m, Duration::from_secs(2));
        let a = agent(&fake, m);
        let t = Instant::now();
        let r = turn(&a, "what's my sister's name").await;
        // Only guards against waiting out the 2 s hold.
        assert!(
            t.elapsed() < Duration::from_millis(1500),
            "{:?}",
            t.elapsed()
        );
        let ms = r.timings.recall_ms.expect("recall measured");
        assert!((150..1000).contains(&ms), "{:?}", r.timings);
        let last = fake.requests()[0]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(!last.contains("memories:"), "{last}");
        held.join().unwrap();

        // Unblocked, the same question carries the fact.
        let fake2 = Fake::start(Script::text(&["Mei."])).await;
        let a2 = agent(&fake2, memory());
        turn(&a2, "what's my sister's name").await;
        let last = fake2.requests()[0]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(last.contains(SISTER), "{last}");
    });
}

#[test]
fn fast_turn_never_waits_for_memory() {
    runtime().block_on(async {
        let fake = Fake::start(Script::text(&["unused"])).await;
        let m = memory();
        let held = hold(&m, Duration::from_secs(1));
        // Both blocking threads busy too.
        let busy: Vec<_> = (0..2)
            .map(|_| tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_millis(500))))
            .collect();
        let a = agent(&fake, m);
        let r = turn(&a, "what time is it").await;
        assert_eq!(r.timings.recall_ms, None, "{:?}", r.timings);
        assert!(fake.requests().is_empty());
        for b in busy {
            b.await.unwrap();
        }
        held.join().unwrap();
    });
}
