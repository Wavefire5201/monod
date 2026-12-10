//! `monod` entry point.

use std::process::ExitCode;
use std::rc::Rc;

use mono::config::{Config, Paths};
use mono::server::{BasicHandler, serve};
use mono::state::State;

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("monod {}", mono::VERSION);
        return ExitCode::SUCCESS;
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
    let state = Rc::new(State::new(config, paths));
    let handler = Rc::new(BasicHandler::new(state.clone()));
    let local = tokio::task::LocalSet::new();
    match local.run_until(serve(state, handler)).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => fail(&e),
    }
}

fn fail(e: &dyn std::fmt::Display) -> ExitCode {
    eprintln!("monod: {e}");
    ExitCode::FAILURE
}
