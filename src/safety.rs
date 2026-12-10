//! Risk tiers: which tool actions run freely and which need a yes.

use crate::tools::{Registry, Tier};

/// Tier of `tool`/`action`. Anything unknown is `Never`.
#[must_use]
pub fn tier_of(reg: &Registry, tool: &str, action: &str) -> Tier {
    reg.get(tool)
        .and_then(|t| t.tier(action))
        .unwrap_or(Tier::Never)
}

/// Whether the fast path may run an action of this tier without the model. The matcher fixes
/// the arguments, so a read-only or reversible action is safe; anything that asks or is
/// forbidden never is.
#[must_use]
pub fn fast_allowed(tier: Option<Tier>) -> bool {
    matches!(tier, Some(Tier::Act | Tier::Read))
}
