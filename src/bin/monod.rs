//! `monod` entry point.

use std::path::PathBuf;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Duration;

use mono::agent::AgentCtx;
use mono::config::TestOverrides;
use mono::config::{Config, Paths, ScreenMode};
use mono::handler::ConversationManager;
use mono::hypr::Hypr;
use mono::llm::{Client, Router};
use mono::memory::Memory;
use mono::memory::writer::{WriterCtx, run_writer};
use mono::server::{lock, serve};
use mono::state::State;
use mono::tools::{
    Apps, CmdOutput, CommandRunner, EchoAct, EchoConfirm, EchoPage, EchoScreen, FakeRunner,
    Features, RealRunner, Registry, ToolCtx,
};

const USAGE: &str = "usage: monod [--version | --help]\n\
    Runs the mono daemon on $XDG_RUNTIME_DIR/mono/mono.sock (config: $XDG_CONFIG_HOME/mono/config.toml).";

/// How long shutdown waits for actions already running.
const DRAIN: Duration = Duration::from_secs(5);
/// How long exit waits for blocking jobs still running (a DNS lookup, a model load).
const BLOCKING_DRAIN: Duration = Duration::from_secs(2);
/// How long exit waits for the writer to record a call it dropped.
const WRITER_STOP: Duration = Duration::from_secs(1);
/// How often memory unloads an idle embedder, backfills vectors and recounts facts.
const MEMORY_TICK: Duration = Duration::from_secs(60);
/// How often a waiting write job re-checks the local slot.
const WRITER_POLL: Duration = Duration::from_secs(15);
/// Longest a write waits for a busy local slot before it goes to the next provider.
const WRITER_WAIT: Duration = Duration::from_secs(600);

fn main() -> ExitCode {
    // Two blocking threads, shared by memory and the tools (§6.3, ruling N6).
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(2)
        .build()
    {
        Ok(rt) => rt,
        Err(e) => return fail(&e),
    };
    let code = rt.block_on(run());
    rt.shutdown_timeout(BLOCKING_DRAIN);
    code
}

async fn run() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        None => {}
        Some("--version") => {
            println!("monod {}", mono::VERSION);
            return ExitCode::SUCCESS;
        }
        Some("--help" | "-h") => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Some(_) => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    }
    mono::telemetry::init();
    let paths = match Paths::from_env() {
        Ok(p) => p,
        Err(e) => return fail(&e),
    };
    let config = match Config::load(Some(&paths.config.join("config.toml"))) {
        Ok(c) => c,
        Err(e) => return fail(&e),
    };
    // The lock first: a second instance must exit before it touches anything of the first's.
    let lock = match lock(&paths) {
        Ok(b) => b,
        Err(e) => return fail(&e),
    };
    // Screenshots and a browser unit a crashed run left behind, whether or not `screen` is
    // offered now; this process owns no browser yet.
    mono::tools::sweep_screenshots(&paths);
    for w in config.test_warnings(env_on("MONO_TEST_TOOLS")) {
        tracing::warn!("{w}");
    }
    let run = runner();
    mono::tools::stop_leftover_browser(run.as_ref()).await;
    // A broken database must not take the assistant down with it (ruling N5); tick retries.
    let memory = Rc::new(Memory::open_or_disabled(&paths, &config));
    let agent = match agent(&config, &paths, run, memory.clone()).await {
        Ok(a) => Rc::new(a.with_memory(memory.clone())),
        Err(e) => return fail(&e),
    };
    let state = Rc::new(
        State::new(config, paths)
            .with_slot_flag(agent.router.slot_flag())
            .with_memory_count(memory.facts_count())
            .with_memory_state(memory.state()),
    );
    // Same client (one connection pool) and `/slots` flag as the turns.
    let writer = Rc::new(agent.router.share());
    let manager = Rc::new(ConversationManager::new(state.clone(), agent));
    let local = tokio::task::LocalSet::new();
    let stop_writer = tokio_util::sync::CancellationToken::new();
    let mut writer_task = None;
    if state.config.test.memory_writer == Some(false) {
        tracing::warn!("[test] memory_writer = false: conversations are queued, never written");
    } else {
        let t = &state.config.test;
        let ctx = WriterCtx {
            memory: memory.clone(),
            router: writer,
            state: state.clone(),
            // The DB profile isn't rendered anywhere in M3 (ruling N1).
            on_profile: Box::new(|rows| {
                tracing::debug!(keys = rows.len(), "memory: profile changed");
            }),
            poll: TestOverrides::secs(t.writer_poll, WRITER_POLL),
            max_wait: TestOverrides::secs(t.writer_wait, WRITER_WAIT),
            wake: state.writer_wake.clone(),
        };
        writer_task = Some(local.spawn_local(run_writer(ctx, stop_writer.clone())));
    }
    local.spawn_local(async move {
        let mut every = tokio::time::interval(MEMORY_TICK);
        every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            every.tick().await;
            memory.tick().await;
        }
    });
    let result = local.run_until(serve(lock, state, manager.clone())).await;
    // The writer first: a call it drops now is retried after restart, not counted (10.6).
    stop_writer.cancel();
    local
        .run_until(async {
            manager.shutdown(DRAIN).await;
            // Lets the writer record its dropped call as unfinished-but-ended.
            if let Some(t) = writer_task {
                let _ = tokio::time::timeout(WRITER_STOP, t).await;
            }
        })
        .await;
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => fail(&e),
    }
}

/// Builds the agent. Optional tools are decided here, once, so the schemas stay byte-identical
/// for the daemon's life (ruling #37).
async fn agent(
    config: &Config,
    paths: &Paths,
    run: Rc<dyn CommandRunner>,
    memory: Rc<Memory>,
) -> Result<AgentCtx, mono::llm::LlmError> {
    let router = Router::new(Client::new()?, config.llm.clone());
    let screen = match config.screen.enabled {
        ScreenMode::On => true,
        ScreenMode::Off => false,
        ScreenMode::Auto => router.local_vision().await,
    };
    tracing::info!(screen, "optional tools");
    let mut tools = Registry::v1_with(Apps::from_env(), memory, Features { screen });
    if env_on("MONO_TEST_TOOLS") {
        tools.register(Box::new(EchoConfirm));
        tools.register(Box::new(EchoAct));
        tools.register(Box::new(EchoPage));
        tools.register(Box::new(EchoScreen));
    }
    let hypr = config
        .test
        .hypr_socket
        .clone()
        .map_or_else(Hypr::from_env, Hypr::at);
    let tool_ctx =
        ToolCtx::new(run, Rc::new(config.clone()), Rc::new(paths.clone()))?.with_hypr(hypr);
    Ok(AgentCtx::new(router, tools, tool_ctx, config))
}

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

/// The real runner, or with `MONO_FAKE_RUNNER=1` a fake that runs nothing: it logs argv to
/// `$MONO_FAKE_RUNNER_LOG` and answers from `$MONO_FAKE_RUNNER_REPLIES`, a JSON list of
/// `[program, argv needle, stdout]`.
fn runner() -> Rc<dyn CommandRunner> {
    if !env_on("MONO_FAKE_RUNNER") {
        return Rc::new(RealRunner);
    }
    let log = std::env::var_os("MONO_FAKE_RUNNER_LOG").map_or_else(
        || std::env::temp_dir().join("mono-fake-runner.log"),
        PathBuf::from,
    );
    let fake = FakeRunner::logging(log);
    let replies: Vec<(String, String, String)> = std::env::var("MONO_FAKE_RUNNER_REPLIES")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    for (program, needle, stdout) in replies {
        fake.script_when(
            &program,
            &needle,
            CmdOutput {
                stdout,
                ..CmdOutput::default()
            },
        );
    }
    tracing::warn!("MONO_FAKE_RUNNER=1: no commands will run");
    Rc::new(fake)
}

fn fail(e: &dyn std::fmt::Display) -> ExitCode {
    eprintln!("monod: {e}");
    ExitCode::FAILURE
}
