//! `recall`: the live recall eval. Each question in `evals/recall.toml` with
//! `answer_contains` gets recall over the seeded set, the recalled facts in the context block,
//! and one model round with the real system prompt and tool schemas. It passes when the model
//! answers in text containing one of the words; a tool call is a miss. Nothing is executed.
//!
//! The set is seeded into an in-memory database, never the user's own. The embedder is the
//! real model from `$XDG_CACHE_HOME/mono/models` when present; otherwise recall is
//! keyword-only, and the run says so.

use std::collections::VecDeque;
use std::rc::Rc;
use std::time::Instant;

use mono::agent::{AgentCtx, request_body};
use mono::config::{Clock, Paths};
use mono::eval::recall::{Question, RecallSet, answer_matches, load};
use mono::eval::{self, describe};
use mono::llm::{Client, Router};
use mono::memory::embed::{Embedder, POTION, Potion, model_dir, model_present};
use mono::memory::recall::{RecallOpts, TOKEN_CAP, recall, render};
use mono::memory::{Memory, Store};
use mono::prompt::{context_block, user_message};
use mono::tools::{Apps, FakeRunner, Features, Registry, ToolCtx};
use serde_json::{Value, json};

use crate::{
    Opts, WINDOW, data_dir, fixture_config, fixture_now, llm_config, one_round, rate, temp_paths,
};

const SET: &str = include_str!("recall.toml");

/// At least 13 of 15 answers (spec §17 via ruling R2), the same share for more.
const PASS: (usize, usize) = (13, 15);
/// Median recall time.
const RECALL_MS: f64 = 50.0;

/// One question's result.
struct Row<'a> {
    q: &'a Question,
    recalled: Vec<String>,
    recall_ms: f64,
    served: String,
    pass: bool,
    called: String,
    said: String,
    first_ms: Option<u32>,
    total_ms: u32,
}

impl Row<'_> {
    fn json(&self) -> Value {
        json!({
            "text": self.q.text,
            "category": self.q.category,
            "answer_contains": self.q.answer_contains,
            "pass": self.pass,
            "served": self.served,
            "recalled": self.recalled,
            "recall_ms": self.recall_ms,
            "called": self.called,
            "said": self.said,
            "first_token_ms": self.first_ms,
            "total_ms": self.total_ms,
        })
    }
}

/// The real model, if it was fetched.
fn embedder() -> Option<Potion> {
    let dir = model_dir(&Paths::from_env().ok()?, POTION.name);
    if !model_present(&dir, &POTION) {
        return None;
    }
    match Potion::load(&dir) {
        Ok(p) => Some(p),
        Err(e) => {
            println!("eval: {e}; recall is keyword-only");
            None
        }
    }
}

/// The live recall eval; `Ok(false)` below [`PASS`] or when the median recall is slower than
/// [`RECALL_MS`].
pub async fn recall_live(opts: &Opts) -> Result<bool, String> {
    let set = RecallSet::parse(SET).map_err(|e| format!("recall.toml: {e}"))?;
    let qs: Vec<&Question> = set
        .questions
        .iter()
        .filter(|q| !q.answer_contains.is_empty())
        .filter(|q| opts.filter.as_deref().is_none_or(|f| q.category == f))
        .collect();
    let emb = embedder();
    let emb: Option<&dyn Embedder> = emb.as_ref().map(|p| p as &dyn Embedder);
    let mut store = Store::open_in_memory().map_err(|e| e.to_string())?;
    load(&set, &mut store, emb).map_err(|e| e.to_string())?;
    let llm = llm_config(opts, true)?;
    let config = fixture_config(llm.clone());
    let root = tempfile::TempDir::new().map_err(|e| e.to_string())?;
    let apps_dir = data_dir().join("applications");
    // The recalled facts reach the model in the context block; the tool's memory is empty.
    let tools = Registry::v1_with(
        Apps::new(vec![apps_dir], None),
        Rc::new(Memory::in_memory()),
        Features { screen: false },
    );
    let tool_ctx = ToolCtx::new(
        Rc::new(FakeRunner::new()),
        Rc::new(config.clone()),
        Rc::new(temp_paths(root.path())),
    )
    .map_err(|e| e.to_string())?
    .with_fixed_clock(fixture_now());
    let router = Router::new(Client::new().map_err(|e| e.to_string())?, llm);
    let ctx = AgentCtx::new(router, tools, tool_ctx, &config);
    let now = fixture_now();
    let ropts = RecallOpts::new(now.timestamp());
    println!(
        "eval: {} recall questions, embedder {}",
        qs.len(),
        emb.map_or("none (keyword-only)", |e| e.name())
    );

    let mut rows = Vec::with_capacity(qs.len());
    for q in qs {
        let t0 = Instant::now();
        let hits = recall(&store, emb, &q.text, &ropts).map_err(|e| e.to_string())?;
        let recalled = render(&hits, now.time_zone(), TOKEN_CAP);
        let recall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let block = context_block(&now, Clock::H24, Some("Lisbon"), Some(WINDOW), &recalled);
        let msgs = [json!({"role": "user", "content": user_message(&block, &q.text)})];
        let r = one_round(&ctx, request_body(&ctx, &VecDeque::new(), &msgs)).await;
        let said = r.said.trim().to_owned();
        let (served, pass) = match &r.provider {
            Ok(p) => (
                p.clone(),
                r.calls.is_empty() && answer_matches(&said, &q.answer_contains),
            ),
            Err(e) => (format!("error: {e}"), false),
        };
        let row = Row {
            q,
            recalled,
            recall_ms,
            served,
            pass,
            called: describe(&r.calls),
            said,
            first_ms: r.first_ms,
            total_ms: r.total_ms,
        };
        println!(
            "{} {:>6.2} ms recall, {:>5} ms  {}",
            if row.pass { "pass" } else { "MISS" },
            row.recall_ms,
            row.total_ms,
            row.q.text
        );
        rows.push(row);
    }
    let ok = report(&rows);
    if let Some(path) = &opts.json {
        let all: Vec<Value> = rows.iter().map(Row::json).collect();
        let text = serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("eval: wrote {}", path.display());
    }
    Ok(ok)
}

/// Prints the misses, the recall and model latency and the verdict.
fn report(rows: &[Row]) -> bool {
    let misses: Vec<&Row> = rows.iter().filter(|r| !r.pass).collect();
    if !misses.is_empty() {
        println!("\nmisses:");
    }
    for r in &misses {
        println!(
            "  {:?} [{}] wants one of {:?} ({})",
            r.q.text, r.q.category, r.q.answer_contains, r.served
        );
        if r.called != eval::ANSWER {
            println!("      called: {}", r.called);
        }
        println!(
            "      said: {}",
            r.said.chars().take(200).collect::<String>()
        );
        for m in r.recalled.iter().take(3) {
            println!("      recalled: {m}");
        }
    }
    let mut recall_ms: Vec<f64> = rows.iter().map(|r| r.recall_ms).collect();
    recall_ms.sort_by(f64::total_cmp);
    let median = recall_ms.get(recall_ms.len() / 2).copied().unwrap_or(0.0);
    let totals: Vec<u32> = rows.iter().map(|r| r.total_ms).collect();
    let firsts: Vec<u32> = rows.iter().filter_map(|r| r.first_ms).collect();
    let pct = |v: &[u32], p| eval::percentile(v, p).map_or_else(|| "-".into(), |x| x.to_string());
    println!(
        "\nrecall median {median:.2} ms (need <= {RECALL_MS}); model first token p50 {} ms, \
         total p50 {} ms, p95 {} ms",
        pct(&firsts, 50.0),
        pct(&totals, 50.0),
        pct(&totals, 95.0)
    );
    let passed = rows.len() - misses.len();
    // 13 of 15, or the same share of more.
    let enough = !rows.is_empty() && passed * PASS.1 >= rows.len() * PASS.0;
    let ok = enough && median <= RECALL_MS;
    println!(
        "answers {passed}/{} = {:.1}% (need {}/{}): {}",
        rows.len(),
        rate(passed, rows.len()),
        PASS.0,
        PASS.1,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}
