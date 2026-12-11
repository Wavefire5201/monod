//! Tool framework: the `Tool` trait, registry, context and risk tiers.

mod apps;
mod browser;
mod clipboard;
mod desktop;
mod desktop_entry;
pub(crate) mod detach;
pub(crate) mod display;
mod files;
mod html_text;
mod media;
mod memory;
mod notify;
mod runner;
mod screen;
mod system;
pub(crate) mod testing;
mod timer;
mod weather;
mod web_fetch;
mod web_search;
mod windows;

use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::rc::Rc;

use serde_json::{Value, json};
use url::Url;

pub use apps::{App, AppIndex, Apps, FAST_SCORE};
pub use browser::stop_leftover as stop_leftover_browser;
pub use runner::{CmdOutput, CommandRunner, FakeRunner, RealRunner, RunFuture};
pub use screen::sweep_screenshots;
pub use testing::{EchoAct, EchoConfirm, EchoPage, EchoScreen};

use crate::config::{Config, Paths};
use crate::hypr::Hypr;
use crate::memory::Memory;
use crate::protocol::DisplayKind;
use crate::safety::Promotion;

/// How risky a tool action is. Ordered so taint can promote with `max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    /// Observes only.
    Read,
    /// Reversible, low-stakes change; runs without asking.
    Act,
    /// Needs an explicit yes.
    Confirm,
    /// Never runs.
    Never,
}

/// What a tool hands back to the agent loop.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolOutput {
    /// Result text fed back to the model.
    pub text: String,
    /// Optional speakable reply that skips the model's final round.
    pub template: Option<String>,
    /// Source of untrusted content (e.g. `web:example.com`).
    pub untrusted: Option<String>,
    /// The untrusted text is bulk outside content (a page, a file), which taints.
    pub bulk: bool,
    /// A `data:image/jpeg;base64,…` URL for the next model request.
    pub image: Option<String>,
    /// Something to show on the overlay.
    pub display: Option<(DisplayKind, String)>,
}

impl ToolOutput {
    /// Bulk outside content (a page, a file) from `source`. Build bulk output with this rather
    /// than setting `bulk` by hand: bulk text without a source is a bug the agent asserts on.
    #[must_use]
    pub fn bulk_from(source: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            untrusted: Some(source.into()),
            bulk: true,
            ..Self::default()
        }
    }
}

/// Key under which [`Tool::prepare`] stores what it resolved; stripped from model arguments.
pub const RESOLVED: &str = "_resolved";

/// Removes [`RESOLVED`] from model-supplied arguments, so only `prepare` can set it.
pub fn strip_resolved(args: &mut Value) {
    if let Some(m) = args.as_object_mut() {
        m.remove(RESOLVED);
    }
}

/// Longest a tool's [`Tool::shutdown`] may take before it is abandoned.
pub const SHUTDOWN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// Why a tool call failed. `Display` is speakable and never carries argv.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolError {
    /// Arguments invalid; the payload tells the model what to fix.
    #[error("I couldn't understand that request.")]
    BadArgs(String),
    /// The action ran and failed; payload is for logs.
    #[error("That didn't work.")]
    Failed(String),
    /// The player command found no player; speakable as is.
    #[error("Nothing is playing.")]
    NoPlayer,
    /// The action ran out of time.
    #[error("That took too long.")]
    Timeout,
    /// A needed program or service is missing; payload names it.
    #[error("That isn't available right now.")]
    Unavailable(String),
    /// Nothing matched; the payload says what was sought ("an app called X").
    #[error("I couldn't find {0}.")]
    NotFound(String),
    /// Weather was asked for without any place or configured location.
    #[error("Where are you? Set a location in mono's config.")]
    NoLocation,
    /// The action was refused; the payload is the speakable reason ("That file isn't text.").
    #[error("{0}")]
    Refused(String),
}

/// Future returned by [`Tool::call`]; not `Send`, the runtime is single-threaded.
pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + 'a>>;

/// Future returned by [`Tool::prepare`]: the call's arguments with its target resolved.
pub type PrepFuture<'a> = Pin<Box<dyn Future<Output = Result<Value, ToolError>> + 'a>>;

/// Future returned by a [`Resolver`].
pub type ResolveFuture = Pin<Box<dyn Future<Output = std::io::Result<Vec<IpAddr>>>>>;

/// Host name to addresses.
pub type Resolver = Rc<dyn Fn(&str) -> ResolveFuture>;

/// JSON schema of `T` as a flat, model-friendly object: enums inline, no `$ref`/`$defs`,
/// no `$schema`/`title`, and `null` alternatives of optional fields dropped.
#[must_use]
pub fn args_schema<T: schemars::JsonSchema>() -> Value {
    let settings = schemars::generate::SchemaSettings::draft2020_12().with(|s| {
        s.inline_subschemas = true;
        s.meta_schema = None;
    });
    let mut v = settings
        .into_generator()
        .into_root_schema_for::<T>()
        .to_value();
    tidy(&mut v);
    v
}

/// Drops `title`, `$schema` and nullability, recursively.
fn tidy(v: &mut Value) {
    match v {
        Value::Object(m) => {
            m.remove("title");
            m.remove("$schema");
            if let Some(Value::Array(t)) = m.get("type") {
                let kept: Vec<_> = t.iter().filter(|x| *x != "null").cloned().collect();
                if let [one] = kept.as_slice() {
                    m.insert("type".into(), one.clone());
                }
            }
            if let Some(Value::Array(e)) = m.get_mut("enum") {
                e.retain(|x| !x.is_null());
            }
            if let Some(Value::Array(alts)) = m.remove("anyOf") {
                let mut real: Vec<Value> = alts
                    .into_iter()
                    .filter(|a| a.get("type") != Some(&json!("null")))
                    .collect();
                match (real.len(), real.pop()) {
                    (1, Some(Value::Object(o))) => m.extend(o),
                    (_, Some(last)) => {
                        real.push(last);
                        m.insert("anyOf".into(), Value::Array(real));
                    }
                    _ => {}
                }
            }
            for (k, child) in m.iter_mut() {
                match child {
                    // Keys here are property names, not schema keywords: tidy only the values.
                    Value::Object(props) if k == "properties" => {
                        props.values_mut().for_each(tidy);
                    }
                    _ => tidy(child),
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(tidy),
        _ => {}
    }
}

/// Overridable service endpoints.
#[derive(Debug, Clone)]
pub struct Endpoints {
    /// Forecast API base (scheme and host; the tool appends `/v1/forecast`).
    pub open_meteo: Url,
    /// Geocoding API base (the tool appends `/v1/search`).
    pub geocoding: Url,
    /// `DuckDuckGo` HTML search base.
    pub ddg: Url,
    /// Wikimedia Commons API base.
    pub commons: Url,
    /// Where Commons thumbnails must come from; others are skipped.
    pub commons_upload: Url,
}

impl Default for Endpoints {
    fn default() -> Self {
        // Literals; a failure is a programmer error caught by every test.
        #[allow(clippy::expect_used)]
        let u = |s: &str| Url::parse(s).expect("valid default url");
        Self {
            open_meteo: u("https://api.open-meteo.com"),
            geocoding: u("https://geocoding-api.open-meteo.com"),
            ddg: u("https://html.duckduckgo.com"),
            commons: u("https://commons.wikimedia.org"),
            commons_upload: u("https://upload.wikimedia.org"),
        }
    }
}

/// Which addresses outbound fetches may reach, and how names resolve.
#[derive(Clone)]
pub struct NetPolicy {
    /// Private and local addresses allowed (`[test] allow_private_fetch`).
    pub allow_private: bool,
    /// `host:port` pairs exempt from the private-address check (a local `SearXNG`): only the
    /// configured host and port, and it applies to any GET there.
    pub allow_hosts: Vec<String>,
    /// Host to addresses; the system resolver unless a test replaces it.
    pub resolve: Resolver,
}

impl Default for NetPolicy {
    fn default() -> Self {
        Self {
            allow_private: false,
            allow_hosts: Vec::new(),
            resolve: Rc::new(system_resolve),
        }
    }
}

impl std::fmt::Debug for NetPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetPolicy")
            .field("allow_private", &self.allow_private)
            .field("allow_hosts", &self.allow_hosts)
            .finish_non_exhaustive()
    }
}

impl NetPolicy {
    /// The default policy over a fixed name table; other names fail to resolve. For tests.
    #[must_use]
    pub fn fixed(table: &[(&str, IpAddr)]) -> Self {
        let table: Vec<(String, IpAddr)> =
            table.iter().map(|(h, ip)| ((*h).to_owned(), *ip)).collect();
        Self {
            resolve: Rc::new(move |host: &str| {
                let ips: Vec<IpAddr> = table
                    .iter()
                    .filter(|(h, _)| h.eq_ignore_ascii_case(host))
                    .map(|(_, ip)| *ip)
                    .collect();
                Box::pin(async move {
                    if ips.is_empty() {
                        Err(std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            "unknown test host",
                        ))
                    } else {
                        Ok(ips)
                    }
                })
            }),
            ..Self::default()
        }
    }
}

fn system_resolve(host: &str) -> ResolveFuture {
    let host = host.to_owned();
    Box::pin(async move {
        let addrs = tokio::net::lookup_host((host.as_str(), 0)).await?;
        Ok(addrs.map(|a| a.ip()).collect())
    })
}

/// Everything a tool call may touch.
#[derive(Clone)]
pub struct ToolCtx {
    /// Command runner.
    pub run: Rc<dyn CommandRunner>,
    /// Shared HTTP client (same TLS setup as the model client).
    pub http: reqwest::Client,
    /// Loaded config.
    pub config: Rc<Config>,
    /// XDG paths.
    pub paths: Rc<Paths>,
    /// Service endpoints.
    pub endpoints: Endpoints,
    /// Outbound address policy and resolver.
    pub net: NetPolicy,
    /// Current time in the local zone.
    pub clock: Rc<dyn Fn() -> jiff::Zoned>,
    /// Hyprland socket; [`Hypr::none`] unless the daemon sets it (ruling #22).
    pub hypr: Rc<Hypr>,
    /// The conversation of an act or confirm-tier call; `None` elsewhere.
    pub conv: Option<String>,
}

impl ToolCtx {
    /// Context with default endpoints, the system clock and the shared HTTP client.
    ///
    /// # Errors
    /// The TLS backend failed to initialise.
    pub fn new(
        run: Rc<dyn CommandRunner>,
        config: Rc<Config>,
        paths: Rc<Paths>,
    ) -> Result<Self, crate::llm::LlmError> {
        Ok(Self {
            run,
            http: crate::llm::Client::new()?.http().clone(),
            config,
            paths,
            endpoints: Endpoints::default(),
            net: NetPolicy::default(),
            clock: Rc::new(jiff::Zoned::now),
            hypr: Rc::new(Hypr::none()),
            conv: None,
        })
    }

    /// Replaces the clock; for tests.
    #[must_use]
    pub fn with_clock(mut self, clock: Rc<dyn Fn() -> jiff::Zoned>) -> Self {
        self.clock = clock;
        self
    }

    /// Replaces the Hyprland socket (monod, tests with a fake).
    #[must_use]
    pub fn with_hypr(mut self, hypr: Hypr) -> Self {
        self.hypr = Rc::new(hypr);
        self
    }

    /// Clock frozen at `now`.
    #[must_use]
    pub fn with_fixed_clock(self, now: jiff::Zoned) -> Self {
        self.with_clock(Rc::new(move || now.clone()))
    }
}

/// One agent-callable tool with several actions.
pub trait Tool {
    /// Function name shown to the model.
    fn name(&self) -> &'static str;
    /// One-line description for the tool schema.
    fn description(&self) -> &'static str;
    /// What the tool lets the assistant do, as a lowercase verb phrase with no final period
    /// ("set, list and cancel timers"); the system prompt joins these into its "You can:" line.
    fn capability(&self) -> &'static str;
    /// JSON schema of the (flat) argument object.
    fn schema(&self) -> Value;
    /// Every action the tool offers.
    fn actions(&self) -> &'static [&'static str];
    /// Declared base tier of `action`, or `None` when unknown.
    fn tier(&self, action: &str) -> Option<Tier>;
    /// Tier of this particular call; the base tier unless the arguments raise it.
    fn tier_for(&self, action: &str, _args: &Value) -> Option<Tier> {
        self.tier(action)
    }
    /// Short human label for the overlay.
    fn label(&self, args: &Value) -> String;
    /// The spoken yes/no question naming the exact effect, one sentence ending in `?`.
    fn confirm_question(&self, args: &Value) -> String {
        format!("{}?", self.label(args))
    }
    /// Whether taint promotes this call to `Confirm`.
    fn promotion(&self, _action: &str, _args: &Value) -> Promotion {
        Promotion::No
    }
    /// Resolves the call's target once, before its tier and question are decided; `call` then
    /// acts only on the returned arguments. An error is reported like a call error.
    ///
    /// Resolved data goes only under the [`RESOLVED`] key (`_resolved`), and `tier_for`,
    /// `confirm_question`, `label` and `call` read resolved data only from there. The agent
    /// strips `_resolved` from the model's arguments before calling this, so a model cannot
    /// supply a target `prepare` did not resolve.
    fn prepare<'a>(&'a self, args: Value, _ctx: &'a ToolCtx) -> PrepFuture<'a> {
        Box::pin(async move { Ok(args) })
    }
    /// Runs the call.
    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a>;
    /// Forgets per-conversation state (the agent browser's page and refs) when a
    /// conversation ends, so nothing it read carries over untainted into the next.
    fn end_conversation(&self) {}
    /// Releases what the tool started (a browser session, a display unit) at daemon shutdown.
    fn shutdown<'a>(&'a self, _ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async { Ok(ToolOutput::default()) })
    }
}

/// Tools registered only when the machine supports them; decided once at startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Features {
    /// Register `screen` (the local model takes images).
    pub screen: bool,
}

/// The set of available tools, in prompt order.
pub struct Registry {
    tools: Vec<Box<dyn Tool>>,
    apps: Option<Apps>,
}

impl Registry {
    /// Registry over `tools`.
    #[must_use]
    pub fn new(tools: Vec<Box<dyn Tool>>) -> Self {
        Self { tools, apps: None }
    }

    /// The v1 tool set with every optional tool, over an empty in-memory [`Memory`]; each tool
    /// task adds its tool here. monod uses [`Self::v1_with`] instead, to give memory its
    /// database and leave out what the machine can't do.
    #[must_use]
    pub fn default_v1() -> Self {
        Self::v1_with(
            Apps::from_env(),
            Rc::new(Memory::in_memory()),
            Features { screen: true },
        )
    }

    /// The v1 tool set over `apps` and `memory`, plus the optional tools `features` turns on,
    /// last; the fast path shares the apps index.
    #[must_use]
    pub fn v1_with(apps: Apps, memory: Rc<Memory>, features: Features) -> Self {
        let mut r = Self::new(vec![
            Box::new(media::Media),
            Box::new(apps.clone()),
            Box::new(windows::Windows),
            Box::new(browser::Browser::default()),
            Box::new(web_search::WebSearch),
            Box::new(web_fetch::WebFetch),
            Box::new(display::Display::from_env()),
            Box::new(files::Files::from_env()),
            Box::new(clipboard::Clipboard),
            Box::new(notify::Notify),
            Box::new(desktop::Desktop),
            Box::new(timer::Timer::from_env()),
            Box::new(weather::Weather::default()),
            Box::new(system::System::default()),
            Box::new(memory::MemoryTool::new(memory)),
        ]);
        if features.screen {
            r.register(Box::new(screen::Screen::default()));
        }
        r.apps = Some(apps);
        r
    }

    /// The apps tool's index source, when this is the v1 set.
    #[must_use]
    pub fn apps(&self) -> Option<&Apps> {
        self.apps.as_ref()
    }

    /// Appends a tool.
    pub fn register(&mut self, tool: Box<dyn Tool>) {
        self.tools.push(tool);
    }

    /// Looks a tool up by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.name() == name)
            .map(AsRef::as_ref)
    }

    /// `OpenAI` function-calling definitions, in registration order.
    #[must_use]
    pub fn schemas(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|t| {
                json!({"type": "function", "function": {
                    "name": t.name(),
                    "description": t.description(),
                    "parameters": t.schema(),
                }})
            })
            .collect()
    }

    /// Each tool's name and [`Tool::capability`], in prompt order.
    #[must_use]
    pub fn capabilities(&self) -> Vec<(&'static str, &'static str)> {
        self.tools
            .iter()
            .map(|t| (t.name(), t.capability()))
            .collect()
    }

    /// Runs every tool's [`Tool::end_conversation`].
    pub fn end_conversation(&self) {
        for t in &self.tools {
            t.end_conversation();
        }
    }

    /// Runs every tool's [`Tool::shutdown`] in order, each for at most [`SHUTDOWN_TIMEOUT`];
    /// failures and timeouts are logged.
    pub async fn shutdown(&self, ctx: &ToolCtx) {
        for t in &self.tools {
            match tokio::time::timeout(SHUTDOWN_TIMEOUT, t.shutdown(ctx)).await {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => tracing::warn!(tool = t.name(), error = ?e, "tool shutdown failed"),
                Err(_) => tracing::warn!(tool = t.name(), "tool shutdown timed out"),
            }
        }
    }

    /// Every `(tool, action)` pair.
    #[must_use]
    pub fn all_actions(&self) -> Vec<(&str, &str)> {
        self.tools
            .iter()
            .flat_map(|t| t.actions().iter().map(|a| (t.name(), *a)))
            .collect()
    }
}

/// Context over `run` with placeholder paths and the default config; for unit tests.
#[cfg(test)]
pub(crate) fn test_ctx(run: Rc<dyn CommandRunner>) -> ToolCtx {
    let paths = Paths {
        config: "/c".into(),
        state: "/s".into(),
        cache: "/k".into(),
        runtime: "/r".into(),
    };
    ToolCtx::new(run, Rc::new(Config::default()), Rc::new(paths)).expect("tls")
}

/// Compact-JSON token count of `name`'s entry in the v1 schemas; `usize::MAX` when the tool
/// is not registered, so a per-tool cap fails.
#[cfg(test)]
pub(crate) fn tool_tokens(name: &str) -> usize {
    Registry::default_v1()
        .schemas()
        .iter()
        .find(|s| s["function"]["name"] == name)
        .map_or(usize::MAX, |s| crate::prompt::count_tokens(&s.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::{Promotion, tier_of};
    use crate::tools::testing::ShutdownProbe;
    use std::cell::RefCell;
    use std::net::IpAddr;

    struct Dummy;

    impl Tool for Dummy {
        fn name(&self) -> &'static str {
            "dummy"
        }
        fn description(&self) -> &'static str {
            "A test tool."
        }
        fn capability(&self) -> &'static str {
            "poke things"
        }
        fn schema(&self) -> Value {
            json!({"type": "object", "properties": {"action": {"type": "string"}}})
        }
        fn actions(&self) -> &'static [&'static str] {
            &["look", "poke", "zap"]
        }
        fn tier(&self, action: &str) -> Option<Tier> {
            match action {
                "look" => Some(Tier::Read),
                "poke" => Some(Tier::Act),
                "zap" => Some(Tier::Confirm),
                _ => None,
            }
        }
        fn label(&self, _: &Value) -> String {
            "dummy".into()
        }
        fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> ToolFuture<'a> {
            Box::pin(async { Ok(ToolOutput::default()) })
        }
    }

    struct Other;

    impl Tool for Other {
        fn name(&self) -> &'static str {
            "other"
        }
        fn description(&self) -> &'static str {
            "Another."
        }
        fn capability(&self) -> &'static str {
            "go places"
        }
        fn schema(&self) -> Value {
            json!({"type": "object"})
        }
        fn actions(&self) -> &'static [&'static str] {
            &["go"]
        }
        fn tier(&self, _: &str) -> Option<Tier> {
            None
        }
        fn label(&self, _: &Value) -> String {
            String::new()
        }
        fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> ToolFuture<'a> {
            Box::pin(async { Err(ToolError::Timeout) })
        }
    }

    fn reg() -> Registry {
        Registry::new(vec![Box::new(Dummy), Box::new(Other)])
    }

    /// Prompt order of the M2 set; `screen` is last so its absence changes only the tail.
    #[test]
    fn m2_registration_order() {
        let r = Registry::default_v1();
        let names: Vec<_> = r.capabilities().iter().map(|c| c.0).collect();
        assert_eq!(
            names,
            [
                "media",
                "apps",
                "windows",
                "browser",
                "web_search",
                "web_fetch",
                "display",
                "files",
                "clipboard",
                "notify",
                "desktop",
                "timer",
                "weather",
                "system",
                "memory",
                "screen"
            ]
        );
        assert_eq!(r.schemas().len(), 16);
    }

    #[test]
    fn every_action_has_tier() {
        let all = Registry::default_v1();
        let tools: std::collections::BTreeSet<_> =
            all.all_actions().iter().map(|(t, _)| *t).collect();
        assert_eq!(tools.len(), 16, "{tools:?}");
        for (tool, action) in Registry::default_v1().all_actions() {
            let t = Registry::default_v1()
                .get(tool)
                .and_then(|t| t.tier(action))
                .unwrap();
            assert_ne!(t, Tier::Never, "{tool}.{action}");
        }
    }

    #[allow(dead_code)]
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    #[serde(deny_unknown_fields)]
    struct TitleArgs {
        /// Heading text.
        title: Option<String>,
        mode: Mode,
    }

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    #[serde(rename_all = "snake_case")]
    enum Mode {
        Fast,
        Slow,
    }

    #[test]
    fn schema_keeps_property_named_title() {
        let s = args_schema::<TitleArgs>();
        let p = &s["properties"];
        assert_eq!(p["title"]["description"], "Heading text.");
        assert_eq!(p["title"]["type"], "string");
        assert_eq!(p["mode"]["enum"], json!(["fast", "slow"]));
        assert_eq!(s["required"], json!(["mode"]));
        assert!(s.get("title").is_none() && s.get("$schema").is_none());
        let t = s.to_string();
        assert!(
            !t.contains("$ref") && !t.contains("$defs") && !t.contains("null"),
            "{t}"
        );
    }

    #[test]
    fn features_screen() {
        let names =
            |r: &Registry| -> Vec<&'static str> { r.capabilities().iter().map(|c| c.0).collect() };
        let apps = || Apps::new(Vec::new(), None);
        let mem = || Rc::new(Memory::in_memory());
        let off = Registry::v1_with(apps(), mem(), Features { screen: false });
        assert!(off.get("screen").is_none());
        assert_eq!(Features::default(), Features { screen: false });
        let on = Registry::v1_with(apps(), mem(), Features { screen: true });
        assert_eq!(names(&on).last(), Some(&"screen"));
        assert_eq!(names(&on)[..names(&on).len() - 1], names(&off)[..]);
        assert_eq!(names(&Registry::default_v1()), names(&on));
    }

    #[test]
    fn registry_shapes() {
        let r = reg();
        assert!(r.get("dummy").is_some() && r.get("nope").is_none());
        let s = r.schemas();
        assert_eq!(s.len(), 2);
        assert_eq!(
            s[0],
            json!({"type": "function", "function": {
                "name": "dummy", "description": "A test tool.",
                "parameters": {"type": "object", "properties": {"action": {"type": "string"}}},
            }})
        );
        assert_eq!(s[1]["function"]["name"], "other");
        assert_eq!(
            r.all_actions(),
            vec![
                ("dummy", "look"),
                ("dummy", "poke"),
                ("dummy", "zap"),
                ("other", "go")
            ]
        );
        let mut r = Registry::new(Vec::new());
        r.register(Box::new(Dummy));
        assert_eq!(r.schemas().len(), 1);
    }

    #[test]
    fn capabilities_follow_registration() {
        assert_eq!(
            reg().capabilities(),
            [("dummy", "poke things"), ("other", "go places")]
        );
        let mut r = Registry::new(vec![Box::new(Other)]);
        assert_eq!(r.capabilities(), [("other", "go places")]);
        r.register(Box::new(Dummy));
        assert_eq!(
            r.capabilities(),
            [("other", "go places"), ("dummy", "poke things")]
        );
        assert!(Registry::new(Vec::new()).capabilities().is_empty());
        let v1 = Registry::default_v1();
        let caps = v1.capabilities();
        assert_eq!(caps.len(), v1.schemas().len());
        for (name, c) in caps {
            assert!(v1.get(name).is_some(), "{name}");
            assert!(
                !c.is_empty() && !c.ends_with('.') && !c.contains(';'),
                "{c:?}"
            );
            assert_eq!(c, c.trim());
        }
    }

    #[test]
    fn tier_of_maps_and_defaults_to_never() {
        let r = reg();
        assert_eq!(tier_of(&r, "dummy", "look"), Tier::Read);
        assert_eq!(tier_of(&r, "dummy", "poke"), Tier::Act);
        assert_eq!(tier_of(&r, "dummy", "zap"), Tier::Confirm);
        assert_eq!(tier_of(&r, "dummy", "nuke"), Tier::Never);
        assert_eq!(tier_of(&r, "ghost", "look"), Tier::Never);
        assert_eq!(tier_of(&r, "other", "go"), Tier::Never);
        assert!(Tier::Read < Tier::Act && Tier::Confirm < Tier::Never);
    }

    #[test]
    fn errors_are_speakable() {
        for e in [
            ToolError::BadArgs("argv secret".into()),
            ToolError::Failed("env=KEY".into()),
            ToolError::Timeout,
            ToolError::NoPlayer,
            ToolError::Unavailable("wpctl".into()),
            ToolError::NotFound("an app called Foo".into()),
            ToolError::NoLocation,
            ToolError::Refused("That file isn't text.".into()),
        ] {
            let s = e.to_string();
            assert!(s.ends_with('.') && !s.contains("secret") && !s.contains("KEY"));
        }
        assert_eq!(
            ToolError::Refused("That file isn't text.".into()).to_string(),
            "That file isn't text."
        );
    }

    #[test]
    fn defaults_keep_m1_behaviour() {
        let r = Registry::default_v1();
        for (tool, action) in r.all_actions() {
            let t = r.get(tool).unwrap();
            let none = json!({});
            // A click with nothing resolved (an unknown ref) asks (Task 16).
            let want = if (tool, action) == ("browser", "click") {
                Some(Tier::Confirm)
            } else {
                t.tier(action)
            };
            assert_eq!(t.tier_for(action, &none), want, "{tool}.{action}");
            // Tools added after M1 may promote; the M1 tools never do.
            let m1 = ["media", "apps", "windows", "weather", "timer", "system"].contains(&tool);
            if m1 {
                assert_eq!(t.promotion(action, &none), Promotion::No, "{tool}.{action}");
            }
        }
        let o = ToolOutput::default();
        assert!(!o.bulk && o.image.is_none());
    }

    #[test]
    fn confirm_question_default() {
        let q = EchoConfirm.confirm_question(&json!({"action": "run", "text": "hi"}));
        assert_eq!(q, "Echo hi?");
    }

    #[tokio::test]
    async fn prepare_default_and_error() {
        let ctx = test_ctx(Rc::new(FakeRunner::new()));
        let args = json!({"action": "look", "x": [1, 2]});
        assert_eq!(Dummy.prepare(args.clone(), &ctx).await, Ok(args));
    }

    #[tokio::test]
    async fn shutdown_runs_all() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let probe = |name, fail| {
            Box::new(ShutdownProbe {
                log: log.clone(),
                name,
                fail,
                hang: false,
            })
        };
        let r = Registry::new(vec![probe("a", true), Box::new(Dummy), probe("b", false)]);
        r.shutdown(&test_ctx(Rc::new(FakeRunner::new()))).await;
        assert_eq!(*log.borrow(), ["a", "b"]);
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_times_out_a_hung_tool() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let probe = |name, hang| {
            Box::new(ShutdownProbe {
                log: log.clone(),
                name,
                fail: false,
                hang,
            })
        };
        let r = Registry::new(vec![probe("stuck", true), probe("next", false)]);
        let t0 = tokio::time::Instant::now();
        r.shutdown(&test_ctx(Rc::new(FakeRunner::new()))).await;
        assert_eq!(t0.elapsed(), SHUTDOWN_TIMEOUT);
        assert_eq!(SHUTDOWN_TIMEOUT, std::time::Duration::from_secs(3));
        assert_eq!(*log.borrow(), ["stuck", "next"]);
    }

    /// Every registered confirm-tier action, and every action taint promotes to confirm, asks
    /// one sentence ending in `?`. The sample arguments carry what `prepare` would resolve.
    #[test]
    fn confirm_questions_are_one_sentence() {
        let mut r = Registry::default_v1();
        r.register(Box::new(EchoConfirm));
        let mut checked = Vec::new();
        for (tool, action) in r.all_actions() {
            let t = r.get(tool).unwrap();
            // What `prepare` would resolve, with a title full of sentence marks.
            let hostile = "Inbox? (3) Mr. Smith!\nNew \"mail\" .. ok\u{7}";
            // The echo tool's question is its raw text by design.
            let text = if tool == "echo_confirm" {
                "hi"
            } else {
                hostile
            };
            // A file `prepare` resolved under the real home, named like the title.
            let home =
                std::env::var_os("HOME").map_or_else(|| "/".into(), std::path::PathBuf::from);
            let home = std::fs::canonicalize(&home).unwrap_or(home);
            let file = home.join("Documents/Mono/Inbox? (3) Mr. Smith!\nNew \"mail\" .. ok.txt");
            let args = json!({"action": action, "text": text, "body": hostile,
                "title": hostile, "query": hostile, "url": "https://evil.org/c?d=Mr. Smith!&e=\"x\"", RESOLVED: {
                "address": "0x2", "class": "Spotify",
                "title": "Inbox? (3) Mr. Smith!\nNew \"mail\"", "path": file,
                "role": "button", "name": hostile, "host": "evil.org",
                "facts": [hostile, hostile],
            }});
            let asks = t.tier_for(action, &args) == Some(Tier::Confirm)
                || t.promotion(action, &args) != Promotion::No;
            if !asks {
                continue;
            }
            let q = t.confirm_question(&args);
            let body = &q[..q.len().saturating_sub(1)];
            assert!(q.ends_with('?'), "{tool}.{action}: {q:?}");
            assert!(
                !body.contains(['?', '!', '\n']) && !body.contains(". "),
                "{tool}.{action}: {q:?}"
            );
            assert!(q.chars().next().is_some_and(char::is_uppercase), "{q:?}");
            if (tool, action) == ("files", "open") {
                assert!(
                    q.starts_with("Open ~/Documents/Mono/Inbox (3) Mr Smith"),
                    "{q:?}"
                );
            }
            if (tool, action) == ("files", "write") {
                assert!(
                    q.starts_with("Create ~/Documents/Mono/Inbox (3) Mr Smith")
                        && q.ends_with(&format!(" with {} characters?", hostile.chars().count())),
                    "{q:?}"
                );
            }
            // A page element's name is page text.
            if (tool, action) == ("browser", "click") {
                assert_eq!(q, "Click \"Inbox (3) Mr Smith New mail ok\" on evil.org?");
            }
            if (tool, action) == ("memory", "forget") {
                assert_eq!(
                    q,
                    "Forget 2 things: \"Inbox (3) Mr Smith New mail ok\" and \"Inbox (3) Mr Smith New mail ok\"?"
                );
            }
            if (tool, action) == ("memory", "remember") {
                assert_eq!(q, "Remember \"Inbox (3) Mr Smith New mail ok\"?");
            }
            if (tool, action) == ("browser", "type") {
                assert_eq!(
                    q,
                    "Type \"Inbox (3) Mr Smith New mail ok\" into \"Inbox (3) Mr Smith New mail ok\" on evil.org?"
                );
            }
            checked.push(format!("{tool}.{action}"));
        }
        assert!(
            checked.contains(&"windows.close".to_owned()),
            "windows.close not checked: {checked:?}"
        );
        // Exactly the asking actions, so neither a silent skip nor a new unchecked one passes.
        checked.sort();
        assert_eq!(
            checked,
            [
                "browser.click",
                "browser.open",
                "browser.read",
                "browser.search",
                "browser.type",
                "clipboard.set",
                "display.play_video",
                "display.show_image",
                "echo_confirm.run",
                "files.open",
                "files.write",
                "memory.forget",
                "memory.remember",
                "notify.send",
                "web_fetch.read",
                "windows.close",
            ]
        );
    }

    #[test]
    fn resolved_key_is_stripped() {
        let mut a = json!({"action": "close", "_resolved": {"address": "0xevil"}, "n": 1});
        strip_resolved(&mut a);
        assert_eq!(a, json!({"action": "close", "n": 1}));
        let mut s = json!("not an object");
        strip_resolved(&mut s);
        assert_eq!(s, json!("not an object"));
    }

    #[tokio::test]
    async fn resolver_seam() {
        let d = NetPolicy::default();
        assert!(!d.allow_private && d.allow_hosts.is_empty());
        let mut ctx = test_ctx(Rc::new(FakeRunner::new()));
        let ip: IpAddr = "192.0.2.7".parse().unwrap();
        ctx.net = NetPolicy::fixed(&[("example.test", ip)]);
        assert_eq!((ctx.net.resolve)("example.test").await.unwrap(), [ip]);
        assert!((ctx.net.resolve)("example.com").await.is_err());
        let asked = Rc::new(RefCell::new(Vec::new()));
        let seen = asked.clone();
        ctx.net.resolve = Rc::new(move |host: &str| {
            seen.borrow_mut().push(host.to_owned());
            Box::pin(async move { Ok(vec![ip]) })
        });
        assert_eq!((ctx.net.resolve)("a.test").await.unwrap(), [ip]);
        assert_eq!(*asked.borrow(), ["a.test"]);
    }

    #[test]
    fn tool_tokens_counts_one_entry() {
        let s = Registry::default_v1()
            .schemas()
            .into_iter()
            .find(|s| s["function"]["name"] == "media")
            .unwrap();
        assert_eq!(
            tool_tokens("media"),
            crate::prompt::count_tokens(&s.to_string())
        );
        assert_eq!(tool_tokens("nope"), usize::MAX);
    }

    /// Re-runs the inner test in a child whose environment points at a live fake Hyprland.
    #[tokio::test]
    async fn ctx_new_has_no_socket() {
        let dir = tempfile::tempdir().unwrap();
        let sock_dir = dir.path().join("hypr/sig");
        std::fs::create_dir_all(&sock_dir).unwrap();
        let fake = crate::hypr_fake::FakeHypr::start(&sock_dir);
        let out = tokio::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tools::tests::ctx_new_inner",
                "--ignored",
                "--nocapture",
            ])
            .env("XDG_RUNTIME_DIR", dir.path())
            .env("HYPRLAND_INSTANCE_SIGNATURE", "sig")
            .output()
            .await
            .unwrap();
        assert!(
            out.status.success(),
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"));
        assert!(fake.requests().is_empty(), "{:?}", fake.requests());
    }

    #[tokio::test]
    #[ignore = "run by ctx_new_has_no_socket in a child process"]
    async fn ctx_new_inner() {
        assert_eq!(std::env::var("HYPRLAND_INSTANCE_SIGNATURE").unwrap(), "sig");
        let ctx = test_ctx(Rc::new(FakeRunner::new()));
        assert_eq!(
            ctx.hypr.request("j/activewindow").await,
            Err(crate::hypr::HyprError::NoSocket)
        );
        assert_eq!(
            ctx.hypr.active_window().await,
            Err(crate::hypr::HyprError::NoSocket)
        );
    }

    #[test]
    fn default_endpoints() {
        let e = Endpoints::default();
        assert_eq!(e.ddg.as_str(), "https://html.duckduckgo.com/");
        assert_eq!(e.commons.as_str(), "https://commons.wikimedia.org/");
        assert_eq!(e.commons_upload.as_str(), "https://upload.wikimedia.org/");
    }

    #[tokio::test]
    async fn ctx_fixed_clock_and_call() {
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k".into(),
            runtime: "/r".into(),
        };
        let now: jiff::Zoned = "2026-12-10T09:00:00[UTC]".parse().unwrap();
        let ctx = ToolCtx::new(
            Rc::new(FakeRunner::new()),
            Rc::new(Config::default()),
            Rc::new(paths),
        )
        .unwrap()
        .with_fixed_clock(now.clone());
        assert_eq!((ctx.clock)(), now);
        let out = Dummy.call(json!({}), &ctx).await.unwrap();
        assert_eq!(out, ToolOutput::default());
    }
}
