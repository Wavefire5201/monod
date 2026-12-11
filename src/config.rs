//! TOML config with defaults, XDG paths and provider key loading.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Deserializer, de};
use serde_json::{Map, Value, json};
use thiserror::Error;
use url::Url;

use crate::secret::Secret;

/// Config, path and key errors.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// The config file exists but could not be read.
    #[error("reading {path}: {source}")]
    Read {
        /// File that failed.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The config file is not valid.
    #[error("parsing {path}:{line}:{col}: {message}")]
    Parse {
        /// File that failed.
        path: PathBuf,
        /// Error message naming the offending key; never the source text.
        message: String,
        /// 1-based line.
        line: usize,
        /// 1-based column.
        col: usize,
    },
    /// `~` or an XDG fallback needs `$HOME`.
    #[error("HOME is not set")]
    NoHome,
    /// `$XDG_RUNTIME_DIR` is required for the socket.
    #[error("XDG_RUNTIME_DIR is not set")]
    NoRuntimeDir,
    /// A provider key file could not be read.
    #[error("reading key file {path}: {source}")]
    KeyFile {
        /// Key file.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// A provider key file is empty.
    #[error("key file {path} is empty")]
    KeyEmpty {
        /// Key file.
        path: PathBuf,
    },
    /// A provider key environment variable is unset or empty.
    #[error("key env var {name} is not set")]
    KeyEnv {
        /// Variable name.
        name: String,
    },
}

/// Whole config file; every key is optional.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Model providers and their order.
    pub llm: LlmConfig,
    /// Who the user is; rendered into the system prompt.
    pub profile: Profile,
    /// Where the user is, for weather; defaults to `profile.home`.
    pub location: Location,
    /// File access.
    pub files: Files,
    /// Web search.
    pub search: Search,
    /// Memory store.
    pub memory: MemoryConfig,
    /// The agent browser.
    pub browser: Browser,
    /// The `screen` tool.
    pub screen: Screen,
    /// Test-only overrides; undocumented.
    pub test: TestOverrides,
}

/// `[test]`: hidden overrides for the integration tests, absent from the example config.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TestOverrides {
    /// Seconds to wait for a confirmation answer (default 15).
    pub confirm_timeout: Option<f64>,
    /// Whole-turn limit in seconds (default 30).
    pub turn_timeout: Option<f64>,
    /// Open-Meteo forecast base URL.
    pub open_meteo: Option<Url>,
    /// Open-Meteo geocoding base URL.
    pub geocoding: Option<Url>,
    /// `DuckDuckGo` HTML search base URL.
    pub ddg: Option<Url>,
    /// Wikimedia Commons API base URL.
    pub commons: Option<Url>,
    /// Hyprland request socket.
    pub hypr_socket: Option<PathBuf>,
    /// Lets fetches reach private and local addresses (fake servers on loopback).
    pub allow_private_fetch: Option<bool>,
    /// Runs the background memory writer (default on).
    pub memory_writer: Option<bool>,
    /// Seconds between writer queue polls.
    pub writer_poll: Option<f64>,
    /// Seconds a write waits for the local slot before going to CPA.
    pub writer_wait: Option<f64>,
    /// Uses the hash test embedder instead of `potion-base-8M`.
    pub fake_embedder: Option<bool>,
}

impl TestOverrides {
    /// `secs` as a duration, or `default` when unset or invalid.
    #[must_use]
    pub fn secs(secs: Option<f64>, default: Duration) -> Duration {
        secs.and_then(|s| Duration::try_from_secs_f64(s).ok())
            .unwrap_or(default)
    }

    /// The keys that are set, in declaration order.
    #[must_use]
    pub fn set_keys(&self) -> Vec<&'static str> {
        // Destructured so a new key can't be left out.
        let Self {
            confirm_timeout,
            turn_timeout,
            open_meteo,
            geocoding,
            ddg,
            commons,
            hypr_socket,
            allow_private_fetch,
            memory_writer,
            writer_poll,
            writer_wait,
            fake_embedder,
        } = self;
        [
            ("confirm_timeout", confirm_timeout.is_some()),
            ("turn_timeout", turn_timeout.is_some()),
            ("open_meteo", open_meteo.is_some()),
            ("geocoding", geocoding.is_some()),
            ("ddg", ddg.is_some()),
            ("commons", commons.is_some()),
            ("hypr_socket", hypr_socket.is_some()),
            ("allow_private_fetch", allow_private_fetch.is_some()),
            ("memory_writer", memory_writer.is_some()),
            ("writer_poll", writer_poll.is_some()),
            ("writer_wait", writer_wait.is_some()),
            ("fake_embedder", fake_embedder.is_some()),
        ]
        .into_iter()
        .filter_map(|(k, set)| set.then_some(k))
        .collect()
    }
}

/// `[llm]`: provider order plus one table per provider.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmConfig {
    /// Provider names in preference order.
    pub order: Vec<String>,
    /// Providers by name; `[llm.<name>]` tables.
    pub providers: BTreeMap<String, Provider>,
    /// Local slots kept free for other users before local is skipped.
    pub reserve_slots: u32,
}

/// One OpenAI-compatible endpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Provider {
    /// Base URL, e.g. `http://127.0.0.1:8095/v1`.
    pub url: Url,
    /// Model name sent in requests.
    pub model: String,
    /// File holding the API key.
    pub key_file: Option<PathBuf>,
    /// Environment variable holding the API key.
    pub key_env: Option<String>,
    /// Extra JSON merged into each request body.
    pub extra: Map<String, Value>,
    /// Time to wait for the first token before falling back.
    pub first_token_timeout: Duration,
    /// Check `/slots` before use.
    pub slots: bool,
}

/// `[location]`.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Location {
    /// Place name.
    pub name: Option<String>,
    /// Latitude.
    pub lat: Option<f64>,
    /// Longitude.
    pub lon: Option<f64>,
}

/// `[profile]`: `name`, `home`, `units`, `clock`, and any other string keys as free-form facts.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Profile {
    /// What to call the user.
    pub name: Option<String>,
    /// Home city.
    pub home: Option<String>,
    /// Measurement system.
    pub units: Units,
    /// Clock style.
    pub clock: Clock,
    /// Other `key = "value"` facts, sorted by key.
    pub extra: BTreeMap<String, String>,
}

/// Measurement system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Units {
    /// Celsius, km/h, millimetres.
    #[default]
    Metric,
    /// Fahrenheit, mph, inches.
    Imperial,
}

/// Clock style for spoken and shown times.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Clock {
    /// `3:15 PM`.
    H12,
    /// `15:15`, `9:05`.
    #[default]
    H24,
}

impl Clock {
    /// `strftime` pattern for a time of day in this style.
    #[must_use]
    pub fn time_format(self) -> &'static str {
        match self {
            Self::H12 => "%-I:%M %p",
            // No leading zero: "9:05", not "09:05".
            Self::H24 => "%-H:%M",
        }
    }
}

impl<'de> Deserialize<'de> for Profile {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = BTreeMap::<String, toml::Value>::deserialize(d)?;
        let mut out = Self::default();
        for (key, value) in raw {
            let toml::Value::String(s) = value else {
                return Err(de::Error::custom(format!("profile.{key} must be a string")));
            };
            let s = s.trim();
            let bad = |want: &str| de::Error::custom(format!("profile.{key} must be {want}"));
            match key.as_str() {
                "name" => out.name = Some(s.to_owned()).filter(|s| !s.is_empty()),
                "home" => out.home = Some(s.to_owned()).filter(|s| !s.is_empty()),
                "units" => {
                    out.units = match s {
                        "imperial" => Units::Imperial,
                        "metric" => Units::Metric,
                        _ => return Err(bad("`imperial` or `metric`")),
                    }
                }
                "clock" => {
                    out.clock = match s {
                        "12h" => Clock::H12,
                        "24h" => Clock::H24,
                        _ => return Err(bad("`12h` or `24h`")),
                    }
                }
                _ => {
                    out.extra.insert(key, s.to_owned());
                }
            }
        }
        Ok(out)
    }
}

/// `[files]`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Files {
    /// Directories file tools may read.
    pub allow: Vec<PathBuf>,
    /// Directories `files.write` may create or append in; created on demand.
    pub write: Vec<PathBuf>,
}

/// `[search]`.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Search {
    /// `SearXNG` base URL; empty or absent means `DuckDuckGo` HTML.
    #[serde(deserialize_with = "empty_url_is_none")]
    pub searxng_url: Option<Url>,
}

/// `[browser]`: the agent profile's headless Brave and the `agent-browser` CLI driving it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Browser {
    /// The `agent-browser` program.
    pub agent_browser: String,
    /// The browser started for the agent profile.
    pub engine: PathBuf,
    /// Its CDP port on `127.0.0.1`.
    pub cdp_port: u16,
    /// Idle time after which the session closes (`"5m"`, `"90s"`).
    #[serde(deserialize_with = "duration")]
    pub idle: Duration,
    /// Show the browser window instead of running headless.
    pub headed: bool,
}

impl Default for Browser {
    fn default() -> Self {
        Self {
            agent_browser: "agent-browser".into(),
            engine: PathBuf::from("/usr/bin/brave"),
            cdp_port: 9333,
            idle: Duration::from_secs(300),
            headed: false,
        }
    }
}

/// `[screen]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Screen {
    /// Whether the `screen` tool is offered.
    pub enabled: ScreenMode,
}

/// `[screen] enabled`: `"auto"`, `true` or `false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScreenMode {
    /// Offered when the local model reports image input at startup.
    #[default]
    Auto,
    /// Always offered.
    On,
    /// Never offered.
    Off,
}

impl<'de> Deserialize<'de> for ScreenMode {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match toml::Value::deserialize(d)? {
            toml::Value::Boolean(true) => Ok(Self::On),
            toml::Value::Boolean(false) => Ok(Self::Off),
            toml::Value::String(s) if s == "auto" => Ok(Self::Auto),
            _ => Err(de::Error::custom(
                "screen.enabled must be \"auto\", true or false",
            )),
        }
    }
}

/// `[memory]`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryConfig {
    /// Embedding model name; only `potion-base-8M` is built in.
    #[serde(deserialize_with = "embedder")]
    pub embedder: String,
}

fn embedder<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let name = String::deserialize(d)?;
    match name.as_str() {
        "potion-base-8M" => Ok(name),
        "embeddinggemma-300m" => Err(de::Error::custom(
            "embeddinggemma-300m isn't built into this monod yet",
        )),
        // The value isn't echoed: it could be anything pasted.
        _ => Err(de::Error::custom(
            "unknown embedder, expected potion-base-8M",
        )),
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        let config_home = base_dir(&|k| std::env::var(k).ok(), "XDG_CONFIG_HOME", ".config")
            .unwrap_or_else(|| PathBuf::from("~/.config"));
        let local = Provider {
            url: default_url("http://127.0.0.1:8095/v1"),
            model: "qwen4".into(),
            key_file: None,
            key_env: None,
            extra: object(&json!({"chat_template_kwargs": {"enable_thinking": false}})),
            first_token_timeout: Duration::from_millis(2500),
            slots: true,
        };
        let cpa = Provider {
            url: default_url("http://127.0.0.1:8317/v1"),
            model: "gpt-5.6-luna".into(),
            key_file: Some(config_home.join("mono/cpa.key")),
            key_env: None,
            extra: object(&json!({"reasoning_effort": "low"})),
            first_token_timeout: Duration::from_secs(4),
            slots: false,
        };
        Self {
            order: vec!["local".into(), "cpa".into()],
            providers: BTreeMap::from([("local".into(), local), ("cpa".into(), cpa)]),
            reserve_slots: 0,
        }
    }
}

impl Default for Files {
    fn default() -> Self {
        let dirs = [
            "Downloads",
            "Documents",
            "Pictures",
            "Videos",
            "Music",
            "Desktop",
        ];
        Self {
            allow: dirs
                .iter()
                .map(|d| PathBuf::from(format!("~/{d}")))
                .collect(),
            write: vec![PathBuf::from("~/Documents/Mono")],
        }
    }
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            embedder: "potion-base-8M".into(),
        }
    }
}

fn default_url(s: &str) -> Url {
    // Literals above; a failure here is a programmer error caught by every test.
    #[allow(clippy::expect_used)]
    Url::parse(s).expect("valid default url")
}

fn object(v: &Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap_or_default()
}

fn empty_url_is_none<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Url>, D::Error> {
    let s = Option::<String>::deserialize(d)?;
    match s.as_deref().map(str::trim) {
        None | Some("") => Ok(None),
        Some(u) => Url::parse(u).map(Some).map_err(de::Error::custom),
    }
}

/// `[llm.<name>]` as written: unset fields fall back to the built-in provider of that name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderRaw {
    url: Option<Url>,
    model: Option<String>,
    key_file: Option<PathBuf>,
    key_env: Option<String>,
    extra: Option<Map<String, Value>>,
    #[serde(default, deserialize_with = "timeout_opt")]
    first_token_timeout: Option<Duration>,
    slots: Option<bool>,
}

fn timeout_opt<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
    let Some(s) = Option::<String>::deserialize(d)? else {
        return Ok(None);
    };
    duration_str::parse(&s)
        .map(Some)
        .map_err(|e| de::Error::custom(format!("first_token_timeout: {e}")))
}

fn duration<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
    duration_str::parse(&String::deserialize(d)?).map_err(de::Error::custom)
}

impl ProviderRaw {
    fn merge(self, name: &str, base: Option<Provider>) -> Result<Provider, String> {
        let missing = |k: &str| format!("[llm.{name}] needs `{k}`");
        let (burl, bmodel, bfile, benv, bextra, btimeout, bslots) = match base {
            Some(b) => (
                Some(b.url),
                Some(b.model),
                b.key_file,
                b.key_env,
                b.extra,
                b.first_token_timeout,
                b.slots,
            ),
            None => (
                None,
                None,
                None,
                None,
                Map::new(),
                Duration::from_millis(2500),
                false,
            ),
        };
        Ok(Provider {
            url: self.url.or(burl).ok_or_else(|| missing("url"))?,
            model: self.model.or(bmodel).ok_or_else(|| missing("model"))?,
            // A key_env alone replaces the inherited key file.
            key_file: self
                .key_file
                .or(if self.key_env.is_some() { None } else { bfile }),
            key_env: self.key_env.or(benv),
            extra: self.extra.unwrap_or(bextra),
            first_token_timeout: self.first_token_timeout.unwrap_or(btimeout),
            slots: self.slots.unwrap_or(bslots),
        })
    }
}

impl<'de> Deserialize<'de> for LlmConfig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = BTreeMap::<String, toml::Value>::deserialize(d)?;
        let mut out = Self::default();
        let mut defaults = std::mem::take(&mut out.providers);
        for (key, value) in raw {
            match key.as_str() {
                "order" => {
                    out.order = value
                        .try_into()
                        .map_err(|e| de::Error::custom(format!("order: {e}")))?;
                }
                "reserve_slots" => {
                    out.reserve_slots = value
                        .try_into()
                        .map_err(|e| de::Error::custom(format!("reserve_slots: {e}")))?;
                }
                _ if value.is_table() => {
                    let r: ProviderRaw = value
                        .try_into()
                        .map_err(|e| de::Error::custom(format!("[llm.{key}]: {e}")))?;
                    let p = r
                        .merge(&key, defaults.remove(&key))
                        .map_err(de::Error::custom)?;
                    out.providers.insert(key, p);
                }
                _ => {
                    return Err(de::Error::custom(format!(
                        "unknown key `{key}` in [llm] (providers are tables)"
                    )));
                }
            }
        }
        out.providers.extend(defaults);
        if let Some(n) = out.order.iter().find(|n| !out.providers.contains_key(*n)) {
            return Err(de::Error::custom(format!(
                "llm.order names unknown provider `{n}`"
            )));
        }
        Ok(out)
    }
}

/// Parsing of `300ms` / `2.5s` / `5m` strings.
mod duration_str {
    use std::time::Duration;

    pub fn parse(s: &str) -> Result<Duration, String> {
        let bad = || format!("invalid duration {s:?} (use e.g. \"300ms\", \"2.5s\" or \"5m\")");
        let t = s.trim();
        let (num, scale) = if let Some(n) = t.strip_suffix("ms") {
            (n, 1e-3)
        } else if let Some(n) = t.strip_suffix('m') {
            (n, 60.0)
        } else {
            (t.strip_suffix('s').ok_or_else(bad)?, 1.0)
        };
        let n: f64 = num.trim().parse().map_err(|_| bad())?;
        Duration::try_from_secs_f64(n * scale).map_err(|_| bad())
    }
}

impl Config {
    /// What a real run should warn about: `[test]` keys in the config, and test tools
    /// (`MONO_TEST_TOOLS=1`) when `test_tools`.
    #[must_use]
    pub fn test_warnings(&self, test_tools: bool) -> Vec<String> {
        let mut out = Vec::new();
        let keys = self.test.set_keys();
        if !keys.is_empty() {
            out.push(format!(
                "config [test] sets {}: test-only overrides are active",
                keys.join(", ")
            ));
        }
        if test_tools {
            out.push("MONO_TEST_TOOLS=1: test tools are registered".into());
        }
        out
    }

    /// Loads a config file. `None` or a missing file gives defaults; `~` is expanded.
    ///
    /// # Errors
    /// Unreadable or invalid file, or `~` with `$HOME` unset.
    pub fn load(path: Option<&Path>) -> Result<Self, ConfigError> {
        let mut cfg = match path {
            None => Self::default(),
            Some(p) => match std::fs::read_to_string(p) {
                Ok(text) => toml::from_str(&text).map_err(|e| parse_error(p, &text, &e))?,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Self::default(),
                Err(source) => {
                    return Err(ConfigError::Read {
                        path: p.to_path_buf(),
                        source,
                    });
                }
            },
        };
        let home = std::env::var("HOME").ok();
        for p in cfg.llm.providers.values_mut() {
            if let Some(f) = &p.key_file {
                p.key_file = Some(expand(f, home.as_deref())?);
            }
        }
        for a in cfg.files.allow.iter_mut().chain(&mut cfg.files.write) {
            *a = expand(a, home.as_deref())?;
        }
        let loc = &mut cfg.location;
        if loc.name.is_none() && loc.lat.is_none() && loc.lon.is_none() {
            loc.name.clone_from(&cfg.profile.home);
        }
        Ok(cfg)
    }
}

/// Builds a parse error without toml's source snippet, which could echo a pasted secret.
fn parse_error(path: &Path, text: &str, e: &toml::de::Error) -> ConfigError {
    let (line, col) = e.span().map_or((0, 0), |s| {
        let before = &text[..s.start.min(text.len())];
        let line = before.matches('\n').count() + 1;
        (
            line,
            before.len() - before.rfind('\n').map_or(0, |i| i + 1) + 1,
        )
    });
    ConfigError::Parse {
        path: path.to_path_buf(),
        message: redact(e.message()),
        line,
        col,
    }
}

/// Replaces quoted values in a serde/toml message with `…`, keeping key names and expectations.
fn redact(msg: &str) -> String {
    // Backticks quote key names in most messages but the offending value in type/variant errors.
    let value_err = [
        "invalid type",
        "invalid value",
        "invalid length",
        "unknown variant",
    ]
    .iter()
    .any(|m| msg.contains(m));
    let head_end = msg.find(", expected").unwrap_or(msg.len());
    let mut out = String::with_capacity(msg.len());
    let mut chars = msg.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let redact_here = c == '"' || (c == '`' && value_err && i < head_end);
        if redact_here {
            for (_, d) in chars.by_ref() {
                if d == c {
                    break;
                }
            }
            out.push(c);
            out.push('…');
            out.push(c);
        } else {
            out.push(c);
        }
    }
    out
}

fn expand(p: &Path, home: Option<&str>) -> Result<PathBuf, ConfigError> {
    match p.strip_prefix("~") {
        Ok(rest) => Ok(Path::new(home.ok_or(ConfigError::NoHome)?).join(rest)),
        Err(_) => Ok(p.to_path_buf()),
    }
}

impl Provider {
    /// Reads the API key: the key file if set, else the env var, else `None`.
    ///
    /// # Errors
    /// Unreadable key file, or the env var is unset or empty.
    pub fn key(&self) -> Result<Option<Secret>, ConfigError> {
        if let Some(path) = &self.key_file {
            let text = std::fs::read_to_string(path).map_err(|source| ConfigError::KeyFile {
                path: path.clone(),
                source,
            })?;
            let key = text.trim();
            if key.is_empty() {
                return Err(ConfigError::KeyEmpty { path: path.clone() });
            }
            return Ok(Some(Secret::new(key)));
        }
        match &self.key_env {
            None => Ok(None),
            Some(name) => match std::env::var(name) {
                Ok(v) if !v.trim().is_empty() => Ok(Some(Secret::new(v.trim()))),
                _ => Err(ConfigError::KeyEnv { name: name.clone() }),
            },
        }
    }
}

/// mono's XDG directories (each already ends in `mono`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Paths {
    /// `$XDG_CONFIG_HOME/mono`.
    pub config: PathBuf,
    /// `$XDG_STATE_HOME/mono`.
    pub state: PathBuf,
    /// `$XDG_CACHE_HOME/mono`.
    pub cache: PathBuf,
    /// `$XDG_RUNTIME_DIR/mono`.
    pub runtime: PathBuf,
}

impl Paths {
    /// Resolves paths from the process environment.
    ///
    /// # Errors
    /// `XDG_RUNTIME_DIR` unset, or `$HOME` unset when a fallback is needed.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let dir = |var, rel| {
            base_dir(&get, var, rel)
                .ok_or(ConfigError::NoHome)
                .map(|d| d.join("mono"))
        };
        let runtime = non_empty(&get, "XDG_RUNTIME_DIR").ok_or(ConfigError::NoRuntimeDir)?;
        Ok(Self {
            config: dir("XDG_CONFIG_HOME", ".config")?,
            state: dir("XDG_STATE_HOME", ".local/state")?,
            cache: dir("XDG_CACHE_HOME", ".cache")?,
            runtime: PathBuf::from(runtime).join("mono"),
        })
    }
}

fn non_empty(get: &impl Fn(&str) -> Option<String>, var: &str) -> Option<String> {
    get(var).filter(|v| !v.is_empty())
}

fn base_dir(get: &impl Fn(&str) -> Option<String>, var: &str, rel: &str) -> Option<PathBuf> {
    non_empty(get, var)
        .map(PathBuf::from)
        .or_else(|| non_empty(get, "HOME").map(|h| Path::new(&h).join(rel)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secret::Secret;
    use std::io::Write;
    use std::time::Duration;

    fn load_str(s: &str) -> Result<Config, ConfigError> {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("config.toml");
        std::fs::write(&p, s).unwrap();
        Config::load(Some(&p))
    }

    #[test]
    fn hidden_test_overrides() {
        let c = load_str(
            "[test]\nconfirm_timeout = 0.3\nturn_timeout = 1\nopen_meteo = \"http://127.0.0.1:9\"\n",
        );
        let c = c.unwrap();
        let d = Duration::from_secs(15);
        assert_eq!(
            TestOverrides::secs(c.test.confirm_timeout, d),
            Duration::from_millis(300)
        );
        assert_eq!(
            TestOverrides::secs(c.test.turn_timeout, d),
            Duration::from_secs(1)
        );
        assert_eq!(TestOverrides::secs(None, d), d);
        assert_eq!(TestOverrides::secs(Some(-1.0), d), d);
        assert!(c.test.open_meteo.is_some() && c.test.geocoding.is_none());
        assert!(load_str("[test]\nnope = 1\n").is_err());
        let example =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/config.toml"))
                .unwrap();
        assert!(!example.contains("[test]"));
    }

    #[test]
    fn test_settings_are_warned_about() {
        let c = load_str("[test]\nddg = \"http://127.0.0.1:1\"\nturn_timeout = 1\n").unwrap();
        assert_eq!(c.test.set_keys(), ["turn_timeout", "ddg"]);
        assert_eq!(
            c.test_warnings(false),
            ["config [test] sets turn_timeout, ddg: test-only overrides are active"]
        );
        let plain = Config::default();
        assert!(plain.test.set_keys().is_empty());
        assert!(plain.test_warnings(false).is_empty());
        assert_eq!(
            plain.test_warnings(true),
            ["MONO_TEST_TOOLS=1: test tools are registered"]
        );
        assert_eq!(c.test_warnings(true).len(), 2);
    }

    #[test]
    fn test_overrides_parse() {
        let c = load_str(
            "[test]\nddg = \"http://127.0.0.1:1\"\ncommons = \"http://127.0.0.1:2\"\n\
             hypr_socket = \"/tmp/x\"\nallow_private_fetch = true\n",
        )
        .unwrap();
        let t = &c.test;
        assert_eq!(t.ddg.as_ref().map(Url::as_str), Some("http://127.0.0.1:1/"));
        assert_eq!(
            t.commons.as_ref().map(Url::as_str),
            Some("http://127.0.0.1:2/")
        );
        assert_eq!(t.hypr_socket.as_deref(), Some(Path::new("/tmp/x")));
        assert_eq!(t.allow_private_fetch, Some(true));
        let none = Config::load(None).unwrap().test;
        assert!(none.ddg.is_none() && none.hypr_socket.is_none());
        assert!(none.allow_private_fetch.is_none());
        assert!(load_str("[test]\nddg_url = \"http://127.0.0.1:1\"\n").is_err());
    }

    #[test]
    fn profile_defaults_and_extras() {
        let c = Config::load(None).unwrap();
        assert_eq!(c.profile, Profile::default());
        assert_eq!(c.profile.units, Units::Metric);
        assert_eq!(c.profile.clock, Clock::H24);
        let c = load_str(
            "[profile]\nname = \"Sam\"\nhome = \"Austin\"\nunits = \"imperial\"\n\
             clock = \"12h\"\npets = \"a cat\"\ndiet = \"vegetarian\"\n",
        )
        .unwrap();
        let p = &c.profile;
        assert_eq!(p.name.as_deref(), Some("Sam"));
        assert_eq!(p.home.as_deref(), Some("Austin"));
        assert_eq!((p.units, p.clock), (Units::Imperial, Clock::H12));
        let extra: Vec<_> = p
            .extra
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        assert_eq!(extra, [("diet", "vegetarian"), ("pets", "a cat")]);
        let c =
            load_str("[profile]\nunits = \"metric\"\nclock = \"24h\"\nname = \"  \"\n").unwrap();
        assert_eq!(
            (c.profile.units, c.profile.clock),
            (Units::Metric, Clock::H24)
        );
        assert_eq!(c.profile.name, None);
    }

    #[test]
    fn profile_rejects_bad_units_clock_and_non_strings() {
        let e = load_str("[profile]\nunits = \"kelvin\"\n").unwrap_err();
        let shown = e.to_string();
        assert!(
            shown.contains("profile.units must be `imperial` or `metric`"),
            "{shown}"
        );
        assert!(!shown.contains("kelvin"), "{shown}");
        let e = load_str("[profile]\nclock = \"am/pm\"\n").unwrap_err();
        assert!(
            e.to_string()
                .contains("profile.clock must be `12h` or `24h`"),
            "{e}"
        );
        let e = load_str("[profile]\nage = 30\n").unwrap_err();
        assert!(
            e.to_string().contains("profile.age must be a string"),
            "{e}"
        );
        // Units moved to [profile].
        assert!(load_str("[location]\nunits = \"fahrenheit\"\n").is_err());
    }

    #[test]
    fn location_defaults_to_profile_home() {
        let c = load_str("[profile]\nhome = \"Austin\"\n").unwrap();
        assert_eq!(c.location.name.as_deref(), Some("Austin"));
        let c = load_str("[profile]\nhome = \"Austin\"\n[location]\nname = \"Lisbon\"\n").unwrap();
        assert_eq!(c.location.name.as_deref(), Some("Lisbon"));
        let c =
            load_str("[profile]\nhome = \"Austin\"\n[location]\nlat = 1.0\nlon = 2.0\n").unwrap();
        assert_eq!(c.location.name, None);
        assert_eq!(Config::load(None).unwrap().location.name, None);
    }

    #[test]
    fn defaults_without_file() {
        let c = Config::load(None).unwrap();
        assert_eq!(c.llm.order, ["local", "cpa"]);
        assert_eq!(
            c.llm.providers["local"].first_token_timeout,
            Duration::from_millis(2500)
        );
        assert!(c.llm.providers["local"].slots);
        assert!(!c.llm.providers["cpa"].slots);
        assert_eq!(c.memory.embedder, "potion-base-8M");
    }

    #[test]
    fn embeddinggemma_rejected() {
        let ok = load_str("[memory]\nembedder = \"potion-base-8M\"\n").unwrap();
        assert_eq!(ok.memory.embedder, "potion-base-8M");
        let e = load_str("[memory]\nembedder = \"embeddinggemma-300m\"\n")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("embeddinggemma-300m isn't built into this monod yet"),
            "{e}"
        );
        let e = load_str("[memory]\nembedder = \"sk-pasted-by-mistake\"\n")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("potion-base-8M") && !e.contains("sk-pasted"),
            "{e}"
        );
    }

    #[test]
    fn memory_test_overrides() {
        let c = load_str(
            "[test]\nmemory_writer = false\nwriter_poll = 0.05\nwriter_wait = 0.2\nfake_embedder = true\n",
        )
        .unwrap();
        assert_eq!(c.test.memory_writer, Some(false));
        assert_eq!(c.test.writer_poll, Some(0.05));
        assert_eq!(c.test.writer_wait, Some(0.2));
        assert_eq!(c.test.fake_embedder, Some(true));
        assert_eq!(
            c.test.set_keys(),
            [
                "memory_writer",
                "writer_poll",
                "writer_wait",
                "fake_embedder"
            ]
        );
    }

    #[test]
    fn browser_defaults_and_overrides() {
        let b = Config::load(None).unwrap().browser;
        assert_eq!(b.agent_browser, "agent-browser");
        assert_eq!(b.engine, Path::new("/usr/bin/brave"));
        assert_eq!(b.cdp_port, 9333);
        assert_eq!(b.idle, Duration::from_secs(300));
        assert!(!b.headed);
        let c = load_str(
            "[browser]\nagent_browser = \"/opt/ab\"\nengine = \"/opt/brave\"\ncdp_port = 9444\n\
             idle = \"90s\"\nheaded = true\n",
        )
        .unwrap();
        let b = c.browser;
        assert_eq!(
            (b.agent_browser.as_str(), b.engine.as_path(), b.cdp_port),
            ("/opt/ab", Path::new("/opt/brave"), 9444)
        );
        assert_eq!(b.idle, Duration::from_secs(90));
        assert!(b.headed);
        let c = load_str("[browser]\nidle = \"2.5m\"\n").unwrap();
        assert_eq!(c.browser.idle, Duration::from_secs(150));
        assert!(load_str("[browser]\nidle = \"soon\"\n").is_err());
        assert!(load_str("[browser]\ncdp_port = 70000\n").is_err());
        assert!(load_str("[browser]\nnope = 1\n").is_err());
    }

    #[test]
    fn screen_enabled_parses() {
        assert_eq!(Config::load(None).unwrap().screen.enabled, ScreenMode::Auto);
        for (text, want) in [
            ("\"auto\"", ScreenMode::Auto),
            ("true", ScreenMode::On),
            ("false", ScreenMode::Off),
        ] {
            let c = load_str(&format!("[screen]\nenabled = {text}\n")).unwrap();
            assert_eq!(c.screen.enabled, want, "{text}");
        }
        for bad in ["\"yes\"", "1", "[screen]\nnope = 1"] {
            let text = if bad.starts_with('[') {
                bad.to_owned()
            } else {
                format!("[screen]\nenabled = {bad}\n")
            };
            assert!(load_str(&text).is_err(), "{text}");
        }
    }

    #[test]
    fn missing_file_gives_defaults() {
        let c = Config::load(Some(Path::new("/nonexistent/mono/config.toml"))).unwrap();
        assert_eq!(c.llm.order, ["local", "cpa"]);
    }

    #[test]
    fn durations_parse() {
        let c = load_str(
            "[llm.local]
first_token_timeout = \"300ms\"
[llm.cpa]
first_token_timeout = \"2.5s\"
",
        )
        .unwrap();
        assert_eq!(
            c.llm.providers["local"].first_token_timeout,
            Duration::from_millis(300)
        );
        assert_eq!(
            c.llm.providers["cpa"].first_token_timeout,
            Duration::from_millis(2500)
        );
        let e = load_str(
            "[llm.local]
first_token_timeout = \"fast\"
",
        )
        .unwrap_err();
        assert!(e.to_string().contains("first_token_timeout"), "{e}");
    }

    #[test]
    fn unknown_key_rejected() {
        let e = load_str(
            "[llm]
oops = 1
",
        )
        .unwrap_err();
        assert!(e.to_string().contains("oops"), "{e}");
        let e = load_str(
            "[bogus]
x = 1
",
        )
        .unwrap_err();
        assert!(e.to_string().contains("bogus"), "{e}");
        let e = load_str(
            "[llm.local]
bogus = 1
",
        )
        .unwrap_err();
        assert!(e.to_string().contains("bogus"), "{e}");
    }

    #[test]
    fn extra_provider_needs_url_and_model() {
        let c = load_str(
            "[llm]
order=[\"x\"]
[llm.x]
url=\"http://h/v1\"
model=\"m\"
",
        )
        .unwrap();
        assert_eq!(c.llm.providers["x"].model, "m");
        assert!(!c.llm.providers["x"].slots);
        let e = load_str(
            "[llm.x]
model=\"m\"
",
        )
        .unwrap_err();
        assert!(e.to_string().contains("url"), "{e}");
    }

    #[test]
    fn partial_override_keeps_defaults() {
        let c = load_str(
            "[llm.cpa]
model = \"other\"
",
        )
        .unwrap();
        assert_eq!(c.llm.providers["cpa"].model, "other");
        assert_eq!(
            c.llm.providers["cpa"].url.as_str(),
            "http://127.0.0.1:8317/v1"
        );
        assert_eq!(c.llm.providers["cpa"].extra["reasoning_effort"], "low");
    }

    #[test]
    fn tilde_expanded() {
        let c = load_str(
            "[llm.cpa]
key_file = \"~/k\"
[files]
allow = [\"~/a\"]
write = [\"~/w\"]
",
        )
        .unwrap();
        let home = std::env::var("HOME").unwrap();
        assert_eq!(
            c.llm.providers["cpa"].key_file.as_deref(),
            Some(Path::new(&format!("{home}/k")))
        );
        assert_eq!(c.files.allow, [PathBuf::from(format!("{home}/a"))]);
        assert_eq!(c.files.write, [PathBuf::from(format!("{home}/w"))]);
    }

    #[test]
    fn example_config_parses() {
        let c = Config::load(Some(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/config.toml"
        ))))
        .unwrap();
        assert_eq!(c.location.name.as_deref(), Some("Lisbon"));
        assert_eq!(c.files.allow.len(), 6);
        let home = std::env::var("HOME").unwrap();
        assert_eq!(
            c.files.write,
            [PathBuf::from(format!("{home}/Documents/Mono"))]
        );
        assert_eq!(Files::default().write, [PathBuf::from("~/Documents/Mono")]);
        assert!(c.search.searxng_url.is_none());
        assert_eq!(c.browser, Browser::default());
        assert_eq!(c.screen, Screen::default());
    }

    #[test]
    fn secret_never_prints() {
        let s = Secret::new("hunter2");
        assert_eq!(format!("{s:?} {s}"), "*** ***");
        assert_eq!(s.expose(), "hunter2");
    }

    #[test]
    fn key_from_file() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            f,
            "  sk-test 
"
        )
        .unwrap();
        let c = load_str(&format!(
            "[llm.cpa]
key_file = \"{}\"
",
            f.path().display()
        ))
        .unwrap();
        let k = c.llm.providers["cpa"].key().unwrap().unwrap();
        assert_eq!(k.expose(), "sk-test");
    }

    #[test]
    fn key_from_env_and_none() {
        let p = Provider {
            key_env: Some("MONO_TEST_UNSET_VAR_XYZ".into()),
            key_file: None,
            ..Config::default().llm.providers["cpa"].clone()
        };
        assert!(matches!(p.key(), Err(ConfigError::KeyEnv { .. })));
        let p = Provider {
            key_env: None,
            key_file: None,
            ..p
        };
        assert!(p.key().unwrap().is_none());
    }

    #[test]
    fn key_file_missing_errors() {
        let p = Provider {
            key_file: Some("/nonexistent/key".into()),
            ..Config::default().llm.providers["cpa"].clone()
        };
        assert!(matches!(p.key(), Err(ConfigError::KeyFile { .. })));
    }

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_string())
        }
    }

    #[test]
    fn paths_fallbacks() {
        let p = Paths::from_lookup(env(&[("HOME", "/h"), ("XDG_RUNTIME_DIR", "/run/u")])).unwrap();
        assert_eq!(p.config, Path::new("/h/.config/mono"));
        assert_eq!(p.state, Path::new("/h/.local/state/mono"));
        assert_eq!(p.cache, Path::new("/h/.cache/mono"));
        assert_eq!(p.runtime, Path::new("/run/u/mono"));
    }

    #[test]
    fn paths_xdg_set_and_runtime_required() {
        let p = Paths::from_lookup(env(&[
            ("XDG_CONFIG_HOME", "/c"),
            ("XDG_STATE_HOME", "/s"),
            ("XDG_CACHE_HOME", "/k"),
            ("XDG_RUNTIME_DIR", "/r"),
        ]))
        .unwrap();
        assert_eq!(p.config, Path::new("/c/mono"));
        assert_eq!(p.state, Path::new("/s/mono"));
        assert_eq!(p.cache, Path::new("/k/mono"));
        assert!(matches!(
            Paths::from_lookup(env(&[("HOME", "/h")])),
            Err(ConfigError::NoRuntimeDir)
        ));
    }

    #[test]
    fn key_env_overrides_default_key_file() {
        let c = load_str("[llm.cpa]\nkey_env = \"MONO_TEST_UNSET_VAR_XYZ\"\n").unwrap();
        let p = &c.llm.providers["cpa"];
        assert!(p.key_file.is_none());
        assert!(matches!(p.key(), Err(ConfigError::KeyEnv { .. })));
    }

    #[test]
    fn parse_error_does_not_echo_values() {
        let e = load_str("[llm.cpa]\napi_key = \"sk-test-secret\"\n").unwrap_err();
        let shown = format!("{e} {e:?}");
        assert!(!shown.contains("sk-test-secret"), "{shown}");
        assert!(shown.contains("api_key") && shown.contains("2:"), "{shown}");
    }

    #[test]
    fn empty_key_file_errors() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, "  \n").unwrap();
        let p = Provider {
            key_file: Some(f.path().into()),
            ..Config::default().llm.providers["cpa"].clone()
        };
        assert!(matches!(p.key(), Err(ConfigError::KeyEmpty { .. })));
    }

    #[test]
    fn wrong_typed_secret_is_redacted() {
        for toml in [
            "[llm]\nreserve_slots = \"sk-test-secret\"\n",
            "[llm.local]\nfirst_token_timeout = \"sk-test-secret\"\n",
            "[llm.local]\nslots = \"sk-test-secret\"\n",
            "[profile]\nunits = \"sk-test-secret\"\n",
            "[profile]\nclock = \"sk-test-secret\"\n",
            "[profile]\nname = 7\n",
            "[llm.cpa]\nurl = \"sk-test-secret\"\n",
            "[llm]\norder = \"sk-test-secret\"\n",
        ] {
            let e = load_str(toml).unwrap_err();
            let shown = format!("{e} {e:?}");
            assert!(!shown.contains("sk-test-secret"), "{toml}: {shown}");
        }
        let e = load_str("[llm]\nreserve_slots = \"sk-x\"\n").unwrap_err();
        assert!(
            e.to_string().contains("reserve_slots") && e.to_string().contains("expected u32"),
            "{e}"
        );
    }
}
