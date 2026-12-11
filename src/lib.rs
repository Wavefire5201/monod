//! mono: local voice-first desktop agent library.

/// Crate version string, as reported by both binaries.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod agent;
pub mod config;
pub mod conversation;
pub mod eval;
pub mod fastpath;
pub mod handler;
pub mod hypr;
#[cfg(test)]
#[path = "../tests/support/fake_hypr.rs"]
mod hypr_fake;
pub mod llm;
pub mod memory;
pub mod net;
pub mod prompt;
pub mod protocol;
pub mod safety;
pub mod secret;
pub mod server;
pub mod state;
pub mod telemetry;
pub mod text;
pub mod tools;
