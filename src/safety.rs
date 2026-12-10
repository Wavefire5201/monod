//! Risk tiers: which tool actions run freely and which need a yes.

use crate::tools::{Registry, Tier};

/// Tier of `tool`/`action`. Anything unknown is `Never`.
#[must_use]
pub fn tier_of(reg: &Registry, tool: &str, action: &str) -> Tier {
    reg.get(tool)
        .and_then(|t| t.tier(action))
        .unwrap_or(Tier::Never)
}
