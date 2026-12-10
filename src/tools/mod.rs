//! Tool framework: the `Tool` trait, registry, context and risk tiers.

mod apps;
mod desktop_entry;
mod media;
mod runner;
mod system;
mod testing;
mod timer;
mod weather;

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use serde_json::{Value, json};
use url::Url;

pub use apps::{App, AppIndex, Apps, FAST_SCORE};
pub use runner::{CmdOutput, CommandRunner, FakeRunner, RealRunner, RunFuture};
pub use testing::EchoConfirm;

use crate::config::{Config, Paths};
use crate::protocol::DisplayKind;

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
    /// Something to show on the overlay.
    pub display: Option<(DisplayKind, String)>,
}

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
}

/// Future returned by [`Tool::call`]; not `Send`, the runtime is single-threaded.
pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + 'a>>;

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
}

impl Default for Endpoints {
    fn default() -> Self {
        // Literals; a failure is a programmer error caught by every test.
        #[allow(clippy::expect_used)]
        let u = |s: &str| Url::parse(s).expect("valid default url");
        Self {
            open_meteo: u("https://api.open-meteo.com"),
            geocoding: u("https://geocoding-api.open-meteo.com"),
        }
    }
}

/// Everything a tool call may touch.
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
    /// Current time in the local zone.
    pub clock: Rc<dyn Fn() -> jiff::Zoned>,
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
            clock: Rc::new(jiff::Zoned::now),
        })
    }

    /// Replaces the clock; for tests.
    #[must_use]
    pub fn with_clock(mut self, clock: Rc<dyn Fn() -> jiff::Zoned>) -> Self {
        self.clock = clock;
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
    /// Tier of `action`, or `None` when unknown.
    fn tier(&self, action: &str) -> Option<Tier>;
    /// Short human label for confirmations and the overlay.
    fn label(&self, args: &Value) -> String;
    /// Runs the call.
    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a>;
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

    /// The v1 tool set; each tool task adds its tool here.
    #[must_use]
    pub fn default_v1() -> Self {
        Self::v1_with(Apps::from_env())
    }

    /// The v1 tool set over `apps`; the fast path shares its index.
    #[must_use]
    pub fn v1_with(apps: Apps) -> Self {
        let mut r = Self::new(vec![
            Box::new(media::Media),
            Box::new(apps.clone()),
            Box::new(weather::Weather::default()),
            Box::new(timer::Timer::from_env()),
            Box::new(system::System::default()),
        ]);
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

    /// Every `(tool, action)` pair.
    #[must_use]
    pub fn all_actions(&self) -> Vec<(&str, &str)> {
        self.tools
            .iter()
            .flat_map(|t| t.actions().iter().map(|a| (t.name(), *a)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::tier_of;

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

    #[test]
    fn every_action_has_tier() {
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
        ] {
            let s = e.to_string();
            assert!(s.ends_with('.') && !s.contains("secret") && !s.contains("KEY"));
        }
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
