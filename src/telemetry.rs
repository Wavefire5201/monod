//! Logging setup for `monod`.

use tracing_subscriber::EnvFilter;

/// Install the global subscriber; the filter comes from `MONO_LOG` (default `info`).
pub fn init() {
    let filter = EnvFilter::try_from_env("MONO_LOG").unwrap_or_else(|_| EnvFilter::new("info"));
    // A second init (tests) is harmless.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}
