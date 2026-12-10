//! mono: local voice-first desktop agent library.

/// Crate version string, as reported by both binaries.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod config;
pub mod llm;
pub mod protocol;
pub mod safety;
pub mod secret;
pub mod server;
pub mod state;
pub mod telemetry;
pub mod tools;
