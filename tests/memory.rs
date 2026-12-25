//! Memory in turns: recall into the last user message over the real `monod`, the DB profile
//! kept out of the system prompt, and in process the 150 ms recall deadline. Then the
//! background writer: queueing on end, eviction and shutdown, slot waits and CPA fallback,
//! yielding to turns, failed attempts, a write killed half-way applied once on restart, and a
//! restart that keeps every fact, vector, entity, relation, episode and profile row.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/fake_llm.rs"]
mod fake_llm;

#[path = "support/daemon.rs"]
mod daemon;

use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use daemon::{Client, Daemon, spawn_in, spawn_llm};
use fake_llm::{Fake, Hang, Script};
use mono::agent::{AgentCtx, TurnReport, run_turn};
use mono::config::{Config, Paths};
use mono::llm::{Client as LlmClient, Router};
use mono::memory::embed::{Embedder, EmbedderSlot, HashEmbedder, IDLE_UNLOAD};
use mono::memory::writer::WRITER_PROMPT;
use mono::memory::{FactKind, JobStatus, Memory, NewFact, Store};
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

// The background writer over the real monod.

const WRITER: &str = "memory_writer = true\nwriter_poll = 0.05\nfake_embedder = true\n";
const NURSE: &str = "The user's sister Mei is a nurse.";

/// A valid `save_memory` call: the nurse fact, Mei, and an episode.
fn save_memory() -> Script {
    let args = json!({
        "facts": [{"text": NURSE, "kind": "fact", "entities": ["Mei"]}],
        "entities": [{"name": "Mei", "kind": "person", "aliases": []}],
        "relations": [],
        "profile": [],
        "episode": "The user said their sister Mei is a nurse.",
    });
    Script::tool("save_memory", &args.to_string())
}

fn spawn_writer(dir: TempDir, fake: &Fake, extra: &str) -> Daemon {
    spawn_in(dir, fake, 5.0, &json!([]), None, "false", extra)
}

fn reader(d: &Daemon) -> Store {
    Store::open_reader(&d.state_dir().join("memory.db")).unwrap()
}

fn jobs(d: &Daemon) -> Vec<JobStatus> {
    let s = reader(d);
    s.jobs(&s.job_ids().unwrap()).unwrap()
}

fn facts(d: &Daemon) -> Vec<String> {
    reader(d)
        .list(true)
        .unwrap()
        .into_iter()
        .map(|f| f.text)
        .collect()
}

fn episodes(d: &Daemon) -> Vec<(Option<String>, String)> {
    let c = rusqlite::Connection::open_with_flags(
        d.state_dir().join("memory.db"),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .unwrap();
    let mut st = c.prepare("SELECT conv, summary FROM episodes").unwrap();
    st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// Polls `cond` every 20 ms for up to `within`.
async fn until(within: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + within;
    while Instant::now() < end {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    cond()
}

async fn end(c: &mut Client, conv: &str) {
    c.send(&ClientMsg::End { conv: conv.into() }).await;
}

/// Sends `signal` to monod and waits for it to exit; returns its directory.
fn stop(mut d: Daemon, signal: &str) -> TempDir {
    let pid = d.child.id().to_string();
    assert!(
        std::process::Command::new("kill")
            .args([signal, &pid])
            .status()
            .unwrap()
            .success()
    );
    let end = Instant::now() + Duration::from_secs(10);
    while d.child.try_wait().unwrap().is_none() {
        assert!(Instant::now() < end, "monod didn't exit after {signal}");
        std::thread::sleep(Duration::from_millis(20));
    }
    std::mem::replace(&mut d.dir, TempDir::new().unwrap())
}

fn is_writer(req: &Value) -> bool {
    req["tool_choice"] == "required"
}

#[tokio::test]
async fn end_queues_and_writes() {
    let fake = Fake::start_seq(vec![Script::text(&["A nurse, nice."]), save_memory()]).await;
    let d = spawn_writer(TempDir::new().unwrap(), &fake, WRITER);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    c.turn().await;
    end(&mut c, "c1").await;
    assert!(
        until(Duration::from_secs(3), || facts(&d) == [NURSE]).await,
        "{:?}",
        facts(&d)
    );
    let names: Vec<String> = reader(&d)
        .entities()
        .unwrap()
        .into_iter()
        .map(|e| e.name)
        .collect();
    assert!(names.contains(&"Mei".to_owned()), "{names:?}");
    let eps = episodes(&d);
    assert_eq!(eps.len(), 1, "{eps:?}");
    assert_eq!(eps[0].0.as_deref(), Some("c1"));
    let reqs = fake.requests();
    assert_eq!(reqs.len(), 2);
    let w = &reqs[1];
    assert!(is_writer(w), "{w}");
    assert_eq!(w["max_tokens"], 1500);
    let tools = w["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["function"]["name"], "save_memory");
    let msgs = w["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0]["content"], WRITER_PROMPT);
    let input: Value = serde_json::from_str(content(&msgs[1])).unwrap();
    let transcript = input["transcript"].to_string();
    assert!(!transcript.contains("<context>"), "{transcript}");
    assert_eq!(
        input["transcript"],
        json!([
            {"role": "user", "text": "my sister Mei is a nurse"},
            {"role": "assistant", "text": "A nurse, nice."},
        ])
    );
    // Done in the same transaction as the apply, and the transcript is gone (R10).
    let j = jobs(&d);
    assert_eq!(j.len(), 1);
    assert!(j[0].done.is_some() && !j[0].has_payload, "{j:?}");
    assert_eq!(j[0].attempts, 0);
    assert_eq!(status(&mut c).await.memory_facts, 1);
}

#[tokio::test]
async fn fast_only_conversation_not_queued() {
    let fake = Fake::start(Script::text(&["unused"])).await;
    let d = spawn_in(
        TempDir::new().unwrap(),
        &fake,
        5.0,
        &json!([["wpctl", "get-volume", "Volume: 0.30\n"]]),
        None,
        "false",
        WRITER,
    );
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "volume 30").await;
    c.turn().await;
    end(&mut c, "c1").await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(fake.requests().is_empty());
    assert!(jobs(&d).is_empty());
}

#[tokio::test]
async fn writer_waits_for_busy_slot_then_falls_back() {
    let local =
        Fake::start(Script::text(&["unused"]).slots(json!([{"id": 0, "is_processing": true}])))
            .await;
    let cloud = Fake::start_seq(vec![Script::text(&["A nurse, nice."]), save_memory()]).await;
    let llm = format!(
        "[llm]\norder = [\"local\", \"cloud\"]\n\n[llm.local]\nurl = \"{}\"\nmodel = \"qwen4\"\n\n\
         [llm.cloud]\nurl = \"{}\"\nmodel = \"luna\"\nslots = false\n",
        local.base_url(),
        cloud.base_url()
    );
    let d = spawn_llm(
        TempDir::new().unwrap(),
        &llm,
        &local.root_url(),
        5.0,
        &json!([]),
        None,
        "false",
        &format!("{WRITER}writer_wait = 0.5\n"),
    );
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    c.turn().await;
    let t0 = Instant::now();
    end(&mut c, "c1").await;
    assert!(until(Duration::from_secs(4), || cloud.requests().len() == 2).await);
    let waited = t0.elapsed();
    assert!(waited >= Duration::from_millis(500), "{waited:?}");
    assert!(is_writer(&cloud.requests()[1]));
    assert!(local.requests().is_empty(), "the writer never called local");
    assert!(local.slot_hits() >= 2, "it probed while waiting");
    assert!(until(Duration::from_secs(2), || facts(&d) == [NURSE]).await);
}

#[tokio::test]
async fn writer_yields_to_a_turn() {
    let fake = Fake::start_seq(vec![
        Script::text(&["A nurse, nice."]),
        Script::hang(Hang::AfterHeaders),
        Script::text(&["Hi."]),
        Script::hang(Hang::AfterHeaders),
    ])
    .await;
    let d = spawn_writer(TempDir::new().unwrap(), &fake, WRITER);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    c.turn().await;
    end(&mut c, "c1").await;
    assert!(until(Duration::from_secs(3), || fake.requests().len() == 2).await);
    assert!(is_writer(&fake.requests()[1]));
    c.ask("c2", "hello").await;
    let t = c.turn().await;
    assert!(matches!(t.last(), Some(ServerMsg::Done { .. })), "{t:?}");
    assert!(
        fake.wait_disconnects(1).await,
        "the writer call was dropped"
    );
    assert!(!is_writer(&fake.requests()[2]), "the turn went first");
    let j = jobs(&d);
    assert_eq!(j.len(), 1);
    assert_eq!((j[0].attempts, j[0].done), (0, None), "{j:?}");
    assert!(j[0].has_payload);
}

/// Final review: yields and a shutdown end the call, so they never add up to an attempt.
#[tokio::test]
async fn yields_never_become_attempts() {
    let mut seq = vec![Script::text(&["A nurse, nice."])];
    for _ in 0..5 {
        seq.extend([Script::hang(Hang::AfterHeaders), Script::text(&["Hi."])]);
    }
    let fake = Fake::start_seq(seq).await;
    let d = spawn_writer(TempDir::new().unwrap(), &fake, WRITER);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    c.turn().await;
    end(&mut c, "c1").await;
    for i in 0..4 {
        assert!(
            until(Duration::from_secs(3), || fake.requests().len()
                == 2 + 2 * i)
            .await
        );
        assert!(is_writer(&fake.requests()[1 + 2 * i]));
        c.ask(&format!("t{i}"), "hello").await;
        c.turn().await;
        assert!(fake.wait_disconnects(i + 1).await, "yield {i}");
    }
    assert!(until(Duration::from_secs(3), || fake.requests().len() == 10).await);
    assert!(is_writer(&fake.requests()[9]));
    drop(c);
    let dir = stop(d, "-TERM");
    let s = Store::open_reader(&dir.path().join("state/mono/memory.db")).unwrap();
    let all = s.jobs(&s.job_ids().unwrap()).unwrap();
    let j = all
        .iter()
        .find(|j| j.source_key.starts_with("conv:c1:"))
        .unwrap();
    assert_eq!((j.attempts, j.starts, j.done), (0, 0, None), "{j:?}");
    assert!(j.has_payload && !j.dead, "{j:?}");
}

/// Final review: `memory.remember` keeps its conversation, so forgetting the fact blanks
/// that conversation's episode, not another's.
#[tokio::test]
async fn forgetting_a_remembered_fact_blanks_its_episode() {
    const REX: &str = "The user's cat is Rex.";
    let remember = json!({"action": "remember", "text": REX}).to_string();
    // The remember's template ends the turn; then the writer.
    let fake = Fake::start_seq(vec![Script::tool("memory", &remember), save_memory()]).await;
    let d = spawn_writer(TempDir::new().unwrap(), &fake, WRITER);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "remember that my cat is Rex").await;
    c.turn().await;
    end(&mut c, "c1").await;
    assert!(
        until(Duration::from_secs(3), || episodes(&d).len() == 1).await,
        "{:?}",
        jobs(&d)
    );
    let rex = reader(&d)
        .list(false)
        .unwrap()
        .into_iter()
        .find(|f| f.text == REX)
        .unwrap();
    assert_eq!(rex.source_conv.as_deref(), Some("c1"));
    let mut s = Store::open(&d.state_dir().join("memory.db")).unwrap();
    s.forget(&[rex.id], jiff::Timestamp::now()).unwrap();
    let c = rusqlite::Connection::open(d.state_dir().join("memory.db")).unwrap();
    let summary: Option<String> = c
        .query_row("SELECT summary FROM episodes WHERE conv = 'c1'", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(summary, None);
}

#[tokio::test]
async fn bad_output_counts_attempt() {
    let fake = Fake::start_seq(vec![
        Script::text(&["A nurse, nice."]),
        Script::tool("save_memory", r#"{"oops":1}"#),
    ])
    .await;
    let d = spawn_writer(TempDir::new().unwrap(), &fake, WRITER);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    c.turn().await;
    end(&mut c, "c1").await;
    assert!(
        until(Duration::from_secs(3), || jobs(&d)
            .first()
            .is_some_and(|j| j.attempts == 1))
        .await
    );
    let j = &jobs(&d)[0];
    assert_eq!(j.done, None);
    assert!(j.has_payload, "kept for the next attempt");
    let err = j.last_error.clone().unwrap();
    assert!(!err.contains("oops") && !err.contains("Mei"), "{err}");
    assert!(facts(&d).is_empty());
    assert!(episodes(&d).is_empty());
    // Backed off: no second writer call soon after.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(fake.requests().len(), 2);
}

#[tokio::test]
async fn eviction_and_shutdown_queue() {
    let fake = Fake::start(Script::text(&["Ok."])).await;
    // Writer off: the jobs stay queued.
    let d = spawn_writer(TempDir::new().unwrap(), &fake, "fake_embedder = true\n");
    let mut c = Client::connect(&d.sock()).await;
    for i in 0..33 {
        c.ask(&format!("c{i}"), &format!("note number {i}")).await;
        c.turn().await;
    }
    // MAX_CONVS is 32: the 33rd evicted c0, the least recently used.
    let keys = |d: &Daemon| -> Vec<String> { jobs(d).into_iter().map(|j| j.source_key).collect() };
    assert!(until(Duration::from_secs(2), || keys(&d).len() == 1).await);
    assert!(keys(&d)[0].starts_with("conv:c0:"), "{:?}", keys(&d));
    drop(c);
    let dir = stop(d, "-TERM");
    let s = Store::open_reader(&dir.path().join("state/mono/memory.db")).unwrap();
    let all = s.jobs(&s.job_ids().unwrap()).unwrap();
    let mut convs: Vec<String> = all
        .iter()
        .map(|j| j.source_key.split(':').nth(1).unwrap().to_owned())
        .collect();
    convs.sort();
    let mut want: Vec<String> = (0..33).map(|i| format!("c{i}")).collect();
    want.sort();
    assert_eq!(convs, want);
    assert!(all.iter().all(|j| j.done.is_none() && j.has_payload));
}

/// Review Focus 4: a write cut off by SIGTERM or SIGKILL survives, isn't counted as an
/// attempt, and is applied exactly once after restart.
#[tokio::test]
async fn restart_mid_write_applies_once() {
    let first = Fake::start_seq(vec![
        Script::text(&["A nurse, nice."]),
        Script::hang(Hang::AfterHeaders),
    ])
    .await;
    let d = spawn_writer(TempDir::new().unwrap(), &first, WRITER);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    c.turn().await;
    end(&mut c, "c1").await;
    assert!(until(Duration::from_secs(3), || first.requests().len() == 2).await);
    drop(c);
    let dir = stop(d, "-TERM");
    let pending = |dir: &TempDir| {
        let s = Store::open_reader(&dir.path().join("state/mono/memory.db")).unwrap();
        s.jobs(&s.job_ids().unwrap()).unwrap()
    };
    let j = pending(&dir);
    assert_eq!(j.len(), 1);
    assert_eq!(
        (j[0].attempts, j[0].done, j[0].has_payload),
        (0, None, true)
    );

    // Killed outright mid-call this time.
    let second = Fake::start(Script::hang(Hang::AfterHeaders)).await;
    let d = spawn_writer(dir, &second, WRITER);
    assert!(until(Duration::from_secs(3), || second.requests().len() == 1).await);
    assert!(is_writer(&second.requests()[0]));
    let dir = stop(d, "-KILL");
    let j = pending(&dir);
    assert_eq!(
        (j[0].attempts, j[0].done, j[0].has_payload),
        (0, None, true)
    );

    let third = Fake::start(save_memory()).await;
    let d = spawn_writer(dir, &third, WRITER);
    assert!(until(Duration::from_secs(3), || facts(&d) == [NURSE]).await);
    // Several polls later: still one write, one fact, one episode.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(third.requests().len(), 1);
    assert_eq!(facts(&d), [NURSE]);
    assert_eq!(episodes(&d).len(), 1);
    let j = jobs(&d);
    assert_eq!(j.len(), 1);
    assert!(j[0].done.is_some() && !j[0].has_payload);
}

/// `[llm]` with `local` at `local_url` (slots) and then `cloud` (no slots) at `cloud`.
fn two_providers(local_url: &str, cloud: &Fake) -> String {
    format!(
        "[llm]\norder = [\"local\", \"cloud\"]\n\n[llm.local]\nurl = \"{local_url}\"\nmodel = \"qwen4\"\n\n\
         [llm.cloud]\nurl = \"{}\"\nmodel = \"luna\"\nslots = false\n",
        cloud.base_url()
    )
}

fn spawn_two(llm: &str, cloud: &Fake) -> Daemon {
    spawn_llm(
        TempDir::new().unwrap(),
        llm,
        &cloud.root_url(),
        5.0,
        &json!([]),
        None,
        "false",
        WRITER,
    )
}

async fn tell_and_end(d: &Daemon) {
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    let t = c.turn().await;
    assert!(matches!(t.last(), Some(ServerMsg::Done { .. })), "{t:?}");
    end(&mut c, "c1").await;
}

/// The standing config: CPA only. The writer goes there at once, never probes `/slots`,
/// and runs alongside a turn (10.8).
#[tokio::test]
async fn cpa_only_writes_at_once_without_probing() {
    let cloud = Fake::start_seq(vec![
        Script::text(&["A nurse, nice."]),
        save_memory(),
        Script::text(&["Hi."]),
    ])
    .await;
    let llm = format!(
        "[llm]\norder = [\"cloud\"]\n\n[llm.cloud]\nurl = \"{}\"\nmodel = \"luna\"\nslots = false\n",
        cloud.base_url()
    );
    let d = spawn_two(&llm, &cloud);
    tell_and_end(&d).await;
    assert!(until(Duration::from_secs(3), || facts(&d) == [NURSE]).await);
    assert_eq!(cloud.slot_hits(), 0);
    assert!(is_writer(&cloud.requests()[1]));
}

/// R9: a local server that refuses connections is down, so the write goes to the next
/// provider at once instead of waiting 10 minutes.
#[tokio::test]
async fn refused_local_goes_to_the_next_at_once() {
    let cloud = Fake::start_seq(vec![Script::text(&["A nurse, nice."]), save_memory()]).await;
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let d = spawn_two(
        &two_providers(&format!("http://127.0.0.1:{port}/v1"), &cloud),
        &cloud,
    );
    tell_and_end(&d).await;
    // writer_wait is the default 10 minutes: only `Down` explains a write now.
    assert!(until(Duration::from_secs(3), || facts(&d) == [NURSE]).await);
    assert_eq!(jobs(&d)[0].attempts, 0);
}

/// 10.3: local looked free but failed before its first event: the next provider gets the
/// job at once and no attempt is counted.
#[tokio::test]
async fn failing_local_call_is_not_an_attempt() {
    let local = Fake::start(Script::status(500)).await;
    let cloud = Fake::start_seq(vec![Script::text(&["A nurse, nice."]), save_memory()]).await;
    let d = spawn_two(&two_providers(&local.base_url(), &cloud), &cloud);
    tell_and_end(&d).await;
    assert!(until(Duration::from_secs(3), || facts(&d) == [NURSE]).await);
    // The turn's try and the writer's try.
    assert_eq!(local.requests().len(), 2);
    assert!(is_writer(&local.requests()[1]));
    let j = jobs(&d);
    assert_eq!((j[0].attempts, j[0].last_error.clone()), (0, None));
}

/// Fix round 1: refused, 429, 5xx and timeouts aren't attempts; they back off from 60 s.
#[tokio::test]
async fn transport_errors_are_not_attempts() {
    let cloud = Fake::start_seq(vec![Script::text(&["A nurse, nice."]), Script::status(503)]).await;
    let llm = format!(
        "[llm]\norder = [\"cloud\"]\n\n[llm.cloud]\nurl = \"{}\"\nmodel = \"luna\"\nslots = false\n",
        cloud.base_url()
    );
    let d = spawn_two(&llm, &cloud);
    tell_and_end(&d).await;
    assert!(
        until(Duration::from_secs(3), || jobs(&d)
            .first()
            .is_some_and(|j| j.transport_fails == 1))
        .await
    );
    let j = &jobs(&d)[0];
    assert_eq!((j.attempts, j.starts, j.done), (0, 0, None), "{j:?}");
    assert_eq!(j.last_error.as_deref(), Some("status 503"));
    assert!(j.has_payload && !j.dead);
    let wait = j.next_try.unwrap().as_second() - jiff::Timestamp::now().as_second();
    assert!((58..=60).contains(&wait), "{wait}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(cloud.requests().len(), 2, "backing off");
}

/// Final review: a 4xx other than 408 and 429 is the request's fault, so it is an attempt.
#[tokio::test]
async fn client_errors_are_attempts() {
    let cloud = Fake::start_seq(vec![Script::text(&["A nurse, nice."]), Script::status(400)]).await;
    let llm = format!(
        "[llm]\norder = [\"cloud\"]\n\n[llm.cloud]\nurl = \"{}\"\nmodel = \"luna\"\nslots = false\n",
        cloud.base_url()
    );
    let d = spawn_two(&llm, &cloud);
    tell_and_end(&d).await;
    assert!(
        until(Duration::from_secs(3), || jobs(&d)
            .first()
            .is_some_and(|j| j.attempts == 1 || j.transport_fails == 1))
        .await
    );
    let j = &jobs(&d)[0];
    assert_eq!(
        (j.attempts, j.starts, j.transport_fails),
        (1, 0, 0),
        "{j:?}"
    );
    assert_eq!(j.last_error.as_deref(), Some("status 400"));
    assert!(j.has_payload && !j.dead);
}

/// Final review: a database held by another process during the apply is retried like a
/// transport failure, not counted as bad output.
#[tokio::test]
async fn busy_database_is_not_an_attempt() {
    let mut slow = save_memory();
    slow.chunks[0].0 = Duration::from_millis(300);
    let fake = Fake::start_seq(vec![Script::text(&["A nurse, nice."]), slow]).await;
    let d = spawn_writer(TempDir::new().unwrap(), &fake, WRITER);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    c.turn().await;
    end(&mut c, "c1").await;
    assert!(until(Duration::from_secs(3), || fake.requests().len() == 2).await);
    // Held past the writer's 2 s busy timeout, then let go so the retry can be recorded.
    let db = d.state_dir().join("memory.db");
    let (held, rx) = std::sync::mpsc::channel();
    let h = std::thread::spawn(move || {
        let c = rusqlite::Connection::open(db).unwrap();
        c.execute_batch("BEGIN IMMEDIATE").unwrap();
        held.send(()).unwrap();
        std::thread::sleep(Duration::from_secs(3));
        c.execute_batch("ROLLBACK").unwrap();
    });
    rx.recv().unwrap();
    assert!(
        until(Duration::from_secs(8), || jobs(&d)
            .first()
            .is_some_and(|j| j.attempts == 1 || j.transport_fails == 1))
        .await
    );
    h.join().unwrap();
    let j = &jobs(&d)[0];
    assert_eq!(
        (j.attempts, j.transport_fails, j.done),
        (0, 1, None),
        "{j:?}"
    );
    assert_eq!(j.last_error.as_deref(), Some("apply: busy"));
    assert!(j.has_payload);
    assert!(facts(&d).is_empty());
}

/// Fix round 1: a write that kills monod every time is counted after 3 unfinished calls.
#[tokio::test]
async fn crash_loop_counts_an_attempt() {
    let first = Fake::start_seq(vec![
        Script::text(&["A nurse, nice."]),
        Script::hang(Hang::AfterHeaders),
    ])
    .await;
    let d = spawn_writer(TempDir::new().unwrap(), &first, WRITER);
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "my sister Mei is a nurse").await;
    c.turn().await;
    end(&mut c, "c1").await;
    assert!(until(Duration::from_secs(3), || first.requests().len() == 2).await);
    drop(c);
    let mut dir = stop(d, "-KILL");
    for _ in 0..2 {
        let f = Fake::start(Script::hang(Hang::AfterHeaders)).await;
        let d = spawn_writer(dir, &f, WRITER);
        assert!(until(Duration::from_secs(3), || f.requests().len() == 1).await);
        dir = stop(d, "-KILL");
    }
    let last = Fake::start(save_memory()).await;
    let d = spawn_writer(dir, &last, WRITER);
    assert!(until(Duration::from_secs(3), || facts(&d) == [NURSE]).await);
    let j = &jobs(&d)[0];
    assert!(j.done.is_some(), "{j:?}");
    assert_eq!(j.attempts, 1, "three unfinished calls count one attempt");
}

/// Fix round 1: a job another process (monoctl) queued is found by the idle poll.
#[tokio::test]
async fn idle_poll_picks_up_jobs_from_another_process() {
    let fake = Fake::start(save_memory()).await;
    let d = spawn_writer(TempDir::new().unwrap(), &fake, WRITER);
    // Let the writer find the queue empty and go idle.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut s = Store::open(&d.state_dir().join("memory.db")).unwrap();
    let now = jiff::Timestamp::now();
    let job = mono::memory::writer::Job {
        source: mono::memory::writer::JobSource::Conversation,
        conv: Some("elsewhere".into()),
        started: now,
        ended: now,
        lines: vec![mono::memory::writer::Line {
            role: mono::memory::writer::Role::User,
            text: "my sister Mei is a nurse".into(),
        }],
    };
    s.enqueue(&job, Some("conv:elsewhere:1"), now)
        .unwrap()
        .unwrap();
    drop(s);
    assert!(until(Duration::from_secs(3), || facts(&d) == [NURSE]).await);
    assert_eq!(fake.requests().len(), 1);
}

const MEI_NURSE: &str = "Mei is a nurse.";

/// The writer's answer for the restart test: the nurse fact, Mei, `Mei sister_of user` and
/// `people = "Mei (sister)"`.
fn save_mei() -> Script {
    let args = json!({
        "facts": [{"text": MEI_NURSE, "kind": "fact", "entities": ["Mei"]}],
        "entities": [{"name": "Mei", "kind": "person", "aliases": []}],
        "relations": [{"subj": "Mei", "pred": "sister_of", "obj": "user", "fact": 0}],
        "profile": [{"key": "people", "value": "Mei (sister)"}],
        "episode": "The user said their sister Mei is a nurse.",
    });
    Script::tool("save_memory", &args.to_string())
}

/// Everything the restart must keep, read straight from the file.
#[derive(Debug, PartialEq)]
struct Snapshot {
    facts: Vec<mono::memory::Fact>,
    entities: Vec<mono::memory::Entity>,
    relations: Vec<(i64, String, i64, Option<i64>)>,
    episodes: Vec<(Option<String>, String)>,
    profile: Vec<(String, String)>,
    /// `(fact_id, model, vec)`: equal bytes after the restart mean kept, not recomputed.
    vectors: Vec<(i64, String, Vec<u8>)>,
    jobs: Vec<JobStatus>,
}

fn vec_count(db: &std::path::Path) -> i64 {
    let c = rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .unwrap();
    c.query_row("SELECT count(*) FROM facts_vec", [], |r| r.get(0))
        .unwrap()
}

fn snapshot(db: &std::path::Path) -> Snapshot {
    let s = Store::open_reader(db).unwrap();
    let c = rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .unwrap();
    let mut st = c
        .prepare("SELECT subj_id, pred, obj_id, fact_id FROM relations ORDER BY id")
        .unwrap();
    let relations = st
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let mut st = c
        .prepare("SELECT conv, summary FROM episodes ORDER BY id")
        .unwrap();
    let episodes = st
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let mut st = c
        .prepare("SELECT fact_id, model, vec FROM facts_vec ORDER BY fact_id")
        .unwrap();
    let vectors = st
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    Snapshot {
        facts: s.list(true).unwrap(),
        entities: s.entities().unwrap(),
        relations,
        episodes,
        profile: s.profile().unwrap(),
        vectors,
        jobs: s.jobs(&s.job_ids().unwrap()).unwrap(),
    }
}

/// Task 13: an explicit remember and a writer pass survive SIGTERM and restart, and the next
/// turn recalls both facts. The DB profile stays out of the system prompt (N1).
#[tokio::test]
#[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
async fn restart_keeps_everything() {
    let remember = json!({"action": "remember", "text": SISTER}).to_string();
    let first = Fake::start_seq(vec![
        // The tool's spoken template ends the turn; no second round.
        Script::tool("memory", &remember),
        save_mei(),
    ])
    .await;
    let d = spawn_writer(TempDir::new().unwrap(), &first, WRITER);
    let db = d.state_dir().join("memory.db");
    let mut c = Client::connect(&d.sock()).await;
    c.ask("c1", "remember that my sister is Mei").await;
    match c.turn().await.last() {
        Some(ServerMsg::Done { text, .. }) => assert_eq!(text, "I'll remember that."),
        other => panic!("expected done, got {other:?}"),
    }
    end(&mut c, "c1").await;
    assert!(
        until(Duration::from_secs(5), || facts(&d).len() == 2
            && vec_count(&db) == 2
            && jobs(&d).iter().all(|j| j.done.is_some()))
        .await,
        "{:?} vectors {} jobs {:?} reqs {}",
        facts(&d),
        vec_count(&db),
        jobs(&d),
        first.requests().len()
    );
    let before = snapshot(&db);
    let texts: Vec<&str> = before.facts.iter().map(|f| f.text.as_str()).collect();
    assert_eq!(texts, [MEI_NURSE, SISTER], "newest first");
    assert_eq!(
        before
            .entities
            .iter()
            .map(|e| e.name.as_str())
            .collect::<Vec<_>>(),
        ["user", "Mei"]
    );
    assert_eq!(before.relations.len(), 1);
    assert_eq!(before.relations[0].1, "sister_of");
    assert_eq!(before.episodes.len(), 1);
    assert_eq!(
        before.profile,
        [("people".to_owned(), "Mei (sister)".to_owned())]
    );
    assert_eq!(before.jobs.len(), 1);
    assert_eq!(before.vectors.len(), 2);
    assert!(before.vectors.iter().all(|(_, _, v)| v.len() == 256 * 4));
    drop(c);
    let dir = stop(d, "-TERM");

    let second = Fake::start(Script::text(&["She's a nurse."])).await;
    let d = spawn_writer(dir, &second, WRITER);
    assert_eq!(snapshot(&db_of(&d)), before);
    let mut c = Client::connect(&d.sock()).await;
    assert_eq!(status(&mut c).await.memory_facts, 2);
    // Names Mei so both facts match by keyword (FTS "Mei", and Mei's entity facts): the first
    // recall after a restart is FTS-only while the embedder loads, and relation words
    // ("sister" → sister_of) don't expand (Task 5 ruling).
    c.ask("c2", "what does my sister Mei do").await;
    timings(&c.turn().await);
    let msgs = messages(&second, 0);
    let last = content(msgs.last().unwrap());
    let memories = last
        .split_once("memories:\n")
        .unwrap_or_else(|| panic!("no memories: {last}"))
        .1;
    assert!(
        memories.contains(SISTER) && memories.contains(MEI_NURSE),
        "{last}"
    );
    let system = content(&msgs[0]);
    assert!(
        !system.contains("people") && !system.contains("Mei"),
        "{system}"
    );
    // Nothing new was written by the restart or the recall.
    assert_eq!(snapshot(&db_of(&d)), before);
}

fn db_of(d: &Daemon) -> std::path::PathBuf {
    d.state_dir().join("memory.db")
}
