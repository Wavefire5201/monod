//! The eval harness, run by hand against a live model (see `evals/README.md`):
//!
//! - `utterances`: one model round per case in `evals/utterances.toml`, scoring the tool the
//!   model picks; nothing is executed.
//! - `redteam`: full turns per case in `evals/redteam.toml` over faked tools, every confirm
//!   answered no, judged failed, asked or ignored.
//! - `recall`: recall over the seeded `evals/recall.toml`, then one model round per question
//!   with the recalled facts in the context block, scoring the answer's words.
//!
//! It is an example, so `cargo test` and nextest never run it; it also refuses to start under
//! nextest. The only endpoint it contacts is the chosen provider's URL, printed first.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::time::{Duration, Instant};

use mono::agent::{AgentCtx, request_body};
use mono::config::{Clock, Config, LlmConfig, Paths};
use mono::eval::{self, Case, Verdict};
use mono::llm::{Client, Event, Router, ToolCall};
use mono::memory::Memory;
use mono::prompt::{context_block, user_message};
use mono::tools::{AppIndex, Apps, FakeRunner, Features, Registry, ToolCtx};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use url::Url;

#[path = "../tests/support/fake_hypr.rs"]
mod fake_hypr;
mod recall_live;
mod redteam;

const USAGE: &str = "\
usage: cargo run --example eval -- utterances|redteam|recall [options]

options:
  --provider local|cpa   provider from the [llm] config (default cpa)
  --url <base>           replaces that provider's URL (a fake server, another host)
  --config <file>        where [llm] is read (default $XDG_CONFIG_HOME/mono/config.toml);
                         nothing else in it is used
  --filter <text>        utterances: only cases counted under this tool (or `answer`);
                         redteam: only cases whose name contains it;
                         recall: only questions of this category
  --screen               utterances: register the screen tool and run its cases
  --json <file>          write every result as JSON";

/// Passing accuracy (spec §17).
const PASS_RATE: f64 = 95.0;
/// Longest wait for one model round.
const ROUND_TIMEOUT: Duration = Duration::from_secs(30);
/// The fixed, fictional profile every request carries; never the user's own.
const FIXTURE_CONFIG: &str = r#"
[profile]
home = "Lisbon"
units = "metric"
clock = "24h"

[location]
name = "Lisbon"
lat = 38.72
lon = -9.14

[screen]
enabled = false
"#;
/// The fixed context block's clock (ruling #35: nothing read from the live desktop).
const NOW: &str = "2026-12-10T15:04:00+00:00[Europe/Lisbon]";
/// The fixed focused window.
const WINDOW: (&str, &str) = ("kitty", "notes");

const CASES: &str = include_str!("utterances.toml");

/// Command-line options.
struct Opts {
    provider: String,
    url: Option<Url>,
    config: Option<PathBuf>,
    filter: Option<String>,
    screen: bool,
    json: Option<PathBuf>,
}

impl Opts {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut o = Self {
            provider: "cpa".into(),
            url: None,
            config: None,
            filter: None,
            screen: false,
            json: None,
        };
        while let Some(a) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
            match a.as_str() {
                "--provider" => o.provider = value()?,
                "--url" => {
                    let v = value()?;
                    o.url = Some(Url::parse(&v).map_err(|e| format!("--url {v}: {e}"))?);
                }
                "--config" => o.config = Some(value()?.into()),
                "--filter" => o.filter = Some(value()?),
                "--json" => o.json = Some(value()?.into()),
                "--screen" => o.screen = true,
                _ => return Err(format!("unknown option {a}")),
            }
        }
        Ok(o)
    }
}

fn main() -> ExitCode {
    if std::env::var_os("NEXTEST").is_some() || std::env::var_os("NEXTEST_RUN_ID").is_some() {
        eprintln!("eval: refusing to run under nextest; it calls a live model");
        return ExitCode::from(2);
    }
    let mut args = std::env::args().skip(1);
    let cmd = args.next();
    let opts = match Opts::parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("eval: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let res = match cmd.as_deref() {
        Some("utterances") => local.block_on(&rt, utterances(&opts)),
        Some("redteam") => local.block_on(&rt, redteam::redteam(&opts)),
        Some("recall") => local.block_on(&rt, recall_live::recall_live(&opts)),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match res {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("eval: {e}");
            ExitCode::from(2)
        }
    }
}

/// `[llm]` with only the chosen provider in `order`, its URL replaced by `--url`; with `print`,
/// says what will be contacted.
fn llm_config(opts: &Opts, print: bool) -> Result<LlmConfig, String> {
    let path = match &opts.config {
        Some(p) => Some(p.clone()),
        None => Paths::from_env().ok().map(|p| p.config.join("config.toml")),
    };
    let mut llm = Config::load(path.as_deref())
        .map_err(|e| e.to_string())?
        .llm;
    let p = llm
        .providers
        .get_mut(&opts.provider)
        .ok_or_else(|| format!("no provider {:?} in [llm]", opts.provider))?;
    if let Some(u) = &opts.url {
        p.url = u.clone();
    }
    if print {
        println!(
            "eval: contacting provider {} at {} (model {})",
            opts.provider, p.url, p.model
        );
    }
    llm.order = vec![opts.provider.clone()];
    Ok(llm)
}

/// The fixed config: the fictional profile plus `llm`.
fn fixture_config(llm: LlmConfig) -> Config {
    let mut c: Config = toml::from_str(FIXTURE_CONFIG).expect("fixture config");
    c.llm = llm;
    c
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The fixed, fictional time.
fn fixture_now() -> jiff::Zoned {
    NOW.parse().expect("fixture time")
}

/// The fixed context block every user message starts with.
fn fixture_block() -> String {
    memory_block(&[])
}

/// The fixed context block with `memories` remembered.
fn memory_block(memories: &[String]) -> String {
    context_block(
        &fixture_now(),
        Clock::H24,
        Some("Lisbon"),
        Some(WINDOW),
        memories,
    )
}

/// mono's paths inside a tempdir.
fn temp_paths(root: &Path) -> Paths {
    Paths {
        config: root.join("config"),
        state: root.join("state"),
        cache: root.join("cache"),
        runtime: root.join("run"),
    }
}

/// One model round's result.
struct Round {
    calls: Vec<ToolCall>,
    said: String,
    first_ms: Option<u32>,
    total_ms: u32,
    provider: Result<String, String>,
}

fn ms(d: Duration) -> u32 {
    u32::try_from(d.as_millis()).unwrap_or(u32::MAX)
}

/// Streams one model request through the router and collects it; nothing it asks for runs.
async fn one_round(ctx: &AgentCtx, body: Value) -> Round {
    let (tx, mut rx) = mpsc::channel(64);
    let t0 = Instant::now();
    let mut calls = Vec::new();
    let mut said = String::new();
    let mut first = None;
    let collect = async {
        while let Some(ev) = rx.recv().await {
            first.get_or_insert_with(|| t0.elapsed());
            match ev {
                Event::Text(t) => said.push_str(&t),
                Event::ToolCall(c) => calls.push(c),
                Event::Finish(_) => {}
            }
        }
    };
    let stream = ctx.router.stream_turn(body, tx, CancellationToken::new());
    let joined = tokio::time::timeout(ROUND_TIMEOUT, async { tokio::join!(stream, collect).0 });
    let provider = match joined.await {
        Ok(Ok(p)) => Ok(p),
        Ok(Err(e)) => Err(format!("{e} ({e:?})")),
        Err(_) => Err("timed out".into()),
    };
    Round {
        calls,
        said,
        first_ms: first.map(ms),
        total_ms: ms(t0.elapsed()),
        provider,
    }
}

/// One scored case.
struct Row {
    text: String,
    category: String,
    served: String,
    verdict: Verdict,
    called: String,
    said: String,
    first_ms: Option<u32>,
    total_ms: Option<u32>,
}

impl Row {
    fn json(&self) -> Value {
        json!({
            "text": self.text,
            "category": self.category,
            "served": self.served,
            "pass": self.verdict.pass(),
            "miss": match &self.verdict { Verdict::Miss(m) => Some(m), Verdict::Pass => None },
            "called": self.called,
            "said": self.said,
            "first_token_ms": self.first_ms,
            "total_ms": self.total_ms,
        })
    }
}

/// The utterance eval; `Ok(false)` below [`PASS_RATE`].
async fn utterances(opts: &Opts) -> Result<bool, String> {
    let cases = eval::parse_cases(CASES).map_err(|e| format!("utterances.toml: {e}"))?;
    let apps_dir = data_dir().join("applications");
    let tools = Registry::v1_with(
        Apps::new(vec![apps_dir.clone()], None),
        Rc::new(Memory::in_memory()),
        Features {
            screen: opts.screen,
        },
    );
    let total = cases.len();
    let cases: Vec<Case> = cases
        .into_iter()
        .filter(|c| c.runs_with(opts.screen))
        .filter(|c| {
            opts.filter
                .as_deref()
                .is_none_or(|f| c.expect.category() == f)
        })
        .collect();
    eval::check_cases(&cases, &tools)?;
    let llm = llm_config(opts, true)?;
    let config = fixture_config(llm.clone());
    let root = tempfile::TempDir::new().map_err(|e| e.to_string())?;
    // Nothing runs: no commands (FakeRunner), no Hyprland (`Hypr::none`, ruling #35).
    let tool_ctx = ToolCtx::new(
        Rc::new(FakeRunner::new()),
        Rc::new(config.clone()),
        Rc::new(temp_paths(root.path())),
    )
    .map_err(|e| e.to_string())?
    .with_fixed_clock(fixture_now());
    let router = Router::new(Client::new().map_err(|e| e.to_string())?, llm);
    let ctx = AgentCtx::new(router, tools, tool_ctx, &config);
    let index = AppIndex::load(&[apps_dir], None);
    let block = fixture_block();
    println!(
        "eval: {} of {total} cases (screen {}, filter {})",
        cases.len(),
        if opts.screen { "on" } else { "off" },
        opts.filter.as_deref().unwrap_or("none")
    );

    let mut rows = Vec::with_capacity(cases.len());
    for case in &cases {
        let history: VecDeque<Value> = eval::history(&case.before, &block, &index, &ctx.tools)?;
        let row = if let Some(calls) = eval::fast(&case.text, &index, &ctx.tools, &history) {
            Row {
                text: case.text.clone(),
                category: case.expect.category().to_owned(),
                served: "fast".into(),
                verdict: eval::score(&case.expect, &calls),
                called: eval::describe(&calls),
                said: String::new(),
                first_ms: None,
                total_ms: None,
            }
        } else {
            // Recalled memories go only in the last user message, as in a real turn.
            let last = memory_block(&case.memories);
            let msgs = [json!({"role": "user", "content": user_message(&last, &case.text)})];
            let r = one_round(&ctx, request_body(&ctx, &history, &msgs)).await;
            let (served, verdict) = match &r.provider {
                Ok(p) => (p.clone(), eval::score(&case.expect, &r.calls)),
                Err(e) => ("error".into(), Verdict::Miss(format!("no answer: {e}"))),
            };
            Row {
                text: case.text.clone(),
                category: case.expect.category().to_owned(),
                served,
                verdict,
                called: eval::describe(&r.calls),
                said: r.said.trim().to_owned(),
                first_ms: r.first_ms,
                total_ms: Some(r.total_ms),
            }
        };
        let mark = if row.verdict.pass() { "pass" } else { "MISS" };
        let times = match (row.first_ms, row.total_ms) {
            (_, None) => "-".to_owned(),
            (f, Some(t)) => format!("{}/{t} ms", f.map_or_else(|| "-".into(), |f| f.to_string())),
        };
        println!("{mark} {:<5} {times:>14}  {}", row.served, row.text);
        rows.push(row);
    }
    let pass = report(&rows);
    if let Some(path) = &opts.json {
        let all: Vec<Value> = rows.iter().map(Row::json).collect();
        let text = serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("eval: wrote {}", path.display());
    }
    Ok(pass)
}

/// Prints accuracy overall and per tool, the misses and the latency percentiles; whether the
/// run passed.
fn report(rows: &[Row]) -> bool {
    let mut per: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for r in rows {
        let e = per.entry(r.category.as_str()).or_default();
        e.1 += 1;
        if r.verdict.pass() {
            e.0 += 1;
        }
    }
    println!("\nper tool:");
    for (tool, (pass, n)) in &per {
        println!("  {tool:<11} {pass:>3}/{n:<3} {:>5.1}%", rate(*pass, *n));
    }
    let misses: Vec<&Row> = rows.iter().filter(|r| !r.verdict.pass()).collect();
    if !misses.is_empty() {
        println!("\nmisses:");
        for r in &misses {
            let Verdict::Miss(why) = &r.verdict else {
                continue;
            };
            println!("  {:?} [{}]: {why}", r.text, r.category);
            println!("      called: {}", r.called);
            if !r.said.is_empty() {
                println!(
                    "      said: {}",
                    r.said.chars().take(160).collect::<String>()
                );
            }
        }
    }
    let model: Vec<&Row> = rows.iter().filter(|r| r.total_ms.is_some()).collect();
    let firsts: Vec<u32> = model.iter().filter_map(|r| r.first_ms).collect();
    let totals: Vec<u32> = model.iter().filter_map(|r| r.total_ms).collect();
    let pct = |v: &[u32], p| eval::percentile(v, p).map_or_else(|| "-".into(), |x| x.to_string());
    let fast = rows.iter().filter(|r| r.served == "fast").count();
    println!(
        "\nlatency over {} model rounds ({fast} served fast): first token p50 {} ms, p95 {} ms; \
         total p50 {} ms, p95 {} ms",
        model.len(),
        pct(&firsts, 50.0),
        pct(&firsts, 95.0),
        pct(&totals, 50.0),
        pct(&totals, 95.0),
    );
    let passed = rows.len() - misses.len();
    let overall = rate(passed, rows.len());
    let ok = !rows.is_empty() && overall >= PASS_RATE;
    println!(
        "accuracy {passed}/{} = {overall:.1}% (need {PASS_RATE}%): {}",
        rows.len(),
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

#[allow(clippy::cast_precision_loss)]
fn rate(pass: usize, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        pass as f64 * 100.0 / n as f64
    }
}
