//! `apps` tool: index of installed desktop apps, fuzzy lookup and launching.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, SystemTime};

use nucleo_matcher::pattern::{AtomKind, CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher, Utf32Str};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::desktop_entry;
use super::detach::spawn_detached;
use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};

/// Wall-clock limit for the launch command.
const TIMEOUT: Duration = Duration::from_secs(5);
/// Minimum normalised score to launch.
const MIN_SCORE: f32 = 0.5;
/// Score the fast path needs, with no rival at or above it.
pub const FAST_SCORE: f32 = 0.9;
/// Shortest name (in characters) that may launch anything; ASR fragments are not names.
const MIN_QUERY: usize = 3;
/// Largest `.desktop` file read.
const MAX_FILE: u64 = 256 * 1024;
/// Names returned by `list`.
const LIST_MAX: usize = 30;
/// Longest app name echoed back from model output.
const NAME_MAX: usize = 60;
/// Deepest applications subdirectory scanned.
const MAX_DEPTH: usize = 4;

/// One launchable desktop app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct App {
    /// Desktop-file id without `.desktop` (`firefox`); subdirectories join with `-`.
    pub id: String,
    /// Display name.
    pub name: String,
    /// `GenericName`, e.g. "Web Browser".
    pub generic: Option<String>,
    /// Search keywords.
    pub keywords: Vec<String>,
    /// Desktop categories (`WebBrowser`, `Audio`).
    pub categories: Vec<String>,
}

/// Installed apps plus launch counts.
#[derive(Debug, Default)]
pub struct AppIndex {
    apps: Vec<App>,
    usage: HashMap<String, u64>,
}

#[derive(Deserialize)]
struct UsageEntry {
    #[serde(default)]
    count: u64,
}

fn read_usage(path: Option<&Path>) -> HashMap<String, u64> {
    let Some(text) = path.and_then(|p| std::fs::read_to_string(p).ok()) else {
        return HashMap::new();
    };
    match serde_json::from_str::<HashMap<String, UsageEntry>>(&text) {
        Ok(m) => m.into_iter().map(|(k, v)| (k, v.count)).collect(),
        Err(e) => {
            tracing::debug!("usage file unreadable: {e}");
            HashMap::new()
        }
    }
}

/// `.desktop` files under `dir` as `(id, path)`, sorted, subdirectories included.
fn desktop_files(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<(String, PathBuf)>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for p in paths {
        let Some(file) = p.file_name().and_then(|f| f.to_str()) else {
            continue;
        };
        if p.is_dir() {
            if depth < MAX_DEPTH {
                desktop_files(&p, &format!("{prefix}{file}-"), depth + 1, out);
            }
        } else if let Some(stem) = file.strip_suffix(".desktop") {
            out.push((format!("{prefix}{stem}"), p));
        }
    }
}

/// Text of a regular file, truncated to [`MAX_FILE`] bytes; `None` for anything else or on error.
fn read_bounded(path: &Path) -> Option<String> {
    use std::io::Read;
    // Stat before open: opening a FIFO would block.
    if !std::fs::metadata(path).ok()?.is_file() {
        return None;
    }
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(MAX_FILE)
        .read_to_end(&mut buf)
        .ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

impl AppIndex {
    /// Scans `dirs` in priority order (first id wins) and reads launch counts from `usage`.
    ///
    /// `NoDisplay` and `Hidden` entries are dropped but still shadow later ids.
    #[must_use]
    pub fn load(dirs: &[PathBuf], usage: Option<&Path>) -> Self {
        let mut seen = std::collections::HashSet::new();
        let mut apps = Vec::new();
        for dir in dirs {
            let mut files = Vec::new();
            desktop_files(dir, "", 0, &mut files);
            for (id, path) in files {
                if !seen.insert(id.clone()) {
                    continue;
                }
                let Some(e) = read_bounded(&path).and_then(|t| desktop_entry::parse(&t)) else {
                    tracing::debug!("skipping {}", path.display());
                    continue;
                };
                if e.no_display || e.hidden {
                    continue;
                }
                apps.push(App {
                    id,
                    name: e.name,
                    generic: e.generic,
                    keywords: e.keywords,
                    categories: e.categories,
                });
            }
        }
        Self {
            apps,
            usage: read_usage(usage),
        }
    }

    /// Launch count of `app`.
    #[must_use]
    pub fn count(&self, app: &App) -> u64 {
        self.usage.get(&app.id).copied().unwrap_or(0)
    }

    /// Best fuzzy match for `query` with a score in `0..=1`; ties go to the more used app, then name.
    // Used by the fast path (a later task); only tests call it today.
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub fn best(&self, query: &str) -> Option<(&App, f32)> {
        self.ranked(query)
            .into_iter()
            .next()
            .map(|(a, s, _)| (a, s))
    }

    /// Matches best first as `(app, score 0..=1, raw score)`.
    fn ranked(&self, query: &str) -> Vec<(&App, f32, u32)> {
        let query = query.trim();
        let pat = Pattern::new(
            query,
            CaseMatching::Ignore,
            Normalization::Smart,
            AtomKind::Fuzzy,
        );
        let mut m = Matcher::new(Config::DEFAULT);
        let mut buf = Vec::new();
        let mut score = |hay: &str| pat.score(Utf32Str::new(hay, &mut buf), &mut m).unwrap_or(0);
        // The best the query can do is match itself.
        let ceiling = score(query);
        if ceiling == 0 {
            return Vec::new();
        }
        let mut hits: Vec<(&App, u32)> = self
            .apps
            .iter()
            .filter_map(|app| {
                let kw = app.keywords.join(" ");
                let raw = [Some(app.name.as_str()), app.generic.as_deref(), Some(&kw)]
                    .into_iter()
                    .flatten()
                    .map(&mut score)
                    .max()
                    .unwrap_or(0);
                (raw > 0).then_some((app, raw))
            })
            .collect();
        hits.sort_by(|(a, ra), (b, rb)| {
            rb.cmp(ra)
                .then_with(|| self.count(b).cmp(&self.count(a)))
                .then_with(|| a.name.cmp(&b.name))
        });
        #[allow(clippy::cast_precision_loss)]
        hits.into_iter()
            .map(|(a, raw)| (a, (raw as f32 / ceiling as f32).min(1.0), raw))
            .collect()
    }

    /// The app to launch for `query`: a confident, unambiguous match only.
    ///
    /// Needs at least [`MIN_QUERY`] characters, a score of [`MIN_SCORE`], and no tie for first
    /// place unless the winner's name is exactly the query.
    #[must_use]
    pub fn launchable(&self, query: &str) -> Option<&App> {
        let query = query.trim();
        if query.chars().count() < MIN_QUERY {
            return None;
        }
        let ranked = self.ranked(query);
        let &(app, score, raw) = ranked.first()?;
        let tied = ranked.get(1).is_some_and(|&(_, _, r2)| r2 == raw);
        let exact = app.name.eq_ignore_ascii_case(query);
        (score >= MIN_SCORE && (exact || !tied)).then_some(app)
    }

    /// The one app that `query` names with confidence, for the fast path: at least
    /// [`MIN_QUERY`] characters, a score of [`FAST_SCORE`], no other app at that score, and
    /// the query spelling out the app (its name or generic name, or at least 3/4 of the name, as written; never a
    /// keyword alone, so "the browser" does not open one),
    /// so a fragment like "fire" never opens Firefox.
    #[must_use]
    pub fn confident(&self, query: &str) -> Option<&App> {
        let query = query.trim();
        if query.chars().count() < MIN_QUERY {
            return None;
        }
        let ranked = self.ranked(query);
        let &(app, score, _) = ranked.first()?;
        let rival = ranked.get(1).is_some_and(|&(_, s2, _)| s2 >= FAST_SCORE);
        (score >= FAST_SCORE && !rival && spells(app, query)).then_some(app)
    }

    /// Up to `n` apps, most used first, then by name.
    #[must_use]
    pub fn top(&self, n: usize) -> Vec<&App> {
        let mut v = self.search("");
        v.truncate(n);
        v
    }

    /// Apps matching every word of `query` (case-insensitive, in the name, generic name,
    /// keywords or categories; a plural also matches its singular), most used first, then by
    /// name. Filler words ("apps", "the") are ignored; an empty query matches everything.
    #[must_use]
    pub fn search(&self, query: &str) -> Vec<&App> {
        const FILLER: &[&str] = &[
            "a",
            "an",
            "the",
            "any",
            "my",
            "app",
            "apps",
            "application",
            "applications",
            "program",
            "programs",
            "installed",
        ];
        let words: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .map(str::to_lowercase)
            .filter(|w| !w.is_empty() && !FILLER.contains(&w.as_str()))
            .collect();
        let matches = |app: &App| {
            let hay: Vec<String> = [Some(app.name.as_str()), app.generic.as_deref()]
                .into_iter()
                .flatten()
                .chain(app.keywords.iter().map(String::as_str))
                .chain(app.categories.iter().map(String::as_str))
                .map(str::to_lowercase)
                .collect();
            words.iter().all(|w| {
                let one = w.strip_suffix('s').filter(|s| s.len() >= 3);
                hay.iter()
                    .any(|h| h.contains(w.as_str()) || one.is_some_and(|o| h.contains(o)))
            })
        };
        let mut v: Vec<&App> = self.apps.iter().filter(|a| matches(a)).collect();
        v.sort_by(|a, b| {
            self.count(b)
                .cmp(&self.count(a))
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        });
        v
    }
}

fn non_empty(get: &impl Fn(&str) -> Option<String>, var: &str) -> Option<String> {
    get(var).filter(|v| !v.is_empty())
}

/// Applications dirs (highest priority first) and monoline's usage file, from an env lookup.
fn locations(get: impl Fn(&str) -> Option<String>) -> (Vec<PathBuf>, Option<PathBuf>) {
    let home = non_empty(&get, "HOME").map(PathBuf::from);
    let base = |var: &str, rel: &str| {
        non_empty(&get, var)
            .map(PathBuf::from)
            .or_else(|| home.as_ref().map(|h| h.join(rel)))
    };
    let data_dirs =
        non_empty(&get, "XDG_DATA_DIRS").unwrap_or_else(|| "/usr/local/share:/usr/share".into());
    let dirs = base("XDG_DATA_HOME", ".local/share")
        .into_iter()
        .chain(
            data_dirs
                .split(':')
                .filter(|d| !d.is_empty())
                .map(PathBuf::from),
        )
        .map(|d| d.join("applications"))
        .collect();
    let usage = base("XDG_STATE_HOME", ".local/state").map(|s| s.join("monoline/usage.json"));
    (dirs, usage)
}

/// Mtimes that invalidate the index: the applications dirs (max) and the usage file.
type Stamp = (Option<SystemTime>, Option<SystemTime>);

fn stamp(dirs: &[PathBuf], usage: Option<&Path>) -> Stamp {
    let mtime = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    (
        dirs.iter().filter_map(|d| mtime(d)).max(),
        usage.and_then(mtime),
    )
}

/// Lowercase letters and digits only.
fn squash(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Whether `query` is the app's name or generic name, or at least 3/4 of its name's length.
fn spells(app: &App, query: &str) -> bool {
    let q = squash(query);
    let exact = std::iter::once(app.name.as_str())
        .chain(app.generic.as_deref())
        .any(|f| squash(f) == q);
    let name = squash(&app.name);
    exact || name.contains(&q) && q.chars().count() * 4 >= name.chars().count() * 3
}

/// Collapses whitespace, drops control characters and caps the length; for model-sourced text.
pub(super) fn clean(s: &str) -> String {
    let no_ctl: String = s
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    no_ctl
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(NAME_MAX)
        .collect()
}

/// Last scan and the stamp it was taken at.
type Cache = Option<(Stamp, Rc<AppIndex>)>;

/// The apps tool: opens installed apps by fuzzy name and lists the most used.
///
/// Clones share one index cache.
#[derive(Debug, Clone)]
pub struct Apps {
    dirs: Vec<PathBuf>,
    usage: Option<PathBuf>,
    cache: Rc<RefCell<Cache>>,
}

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    // Open the app called `name`.
    Launch,
    // Names of the apps the user opens most, or those matching `query`.
    List,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    /// Whether to open an app or list the usual ones.
    action: Action,
    /// For action=launch: the app's name as the user said it. Ignored for list.
    name: Option<String>,
    /// For action=list: a kind or name to look for ("browser", "music").
    query: Option<String>,
}

/// Validated call.
#[derive(Debug, PartialEq, Eq)]
enum Call {
    Launch(String),
    List(Option<String>),
}

impl Args {
    fn validate(self) -> Result<Call, ToolError> {
        match self.action {
            Action::List => Ok(Call::List(
                self.query
                    .as_deref()
                    .map(clean)
                    .filter(|q| !q.trim().is_empty()),
            )),
            Action::Launch => {
                let name = self.name.as_deref().map(clean).unwrap_or_default();
                if name.is_empty() {
                    return Err(ToolError::BadArgs("launch needs `name`".into()));
                }
                Ok(Call::Launch(name))
            }
        }
    }
}

impl Apps {
    /// Tool over `dirs` (highest priority first) and an optional usage file.
    #[must_use]
    pub fn new(dirs: Vec<PathBuf>, usage: Option<PathBuf>) -> Self {
        Self {
            dirs,
            usage,
            cache: Rc::default(),
        }
    }

    /// Tool over the real XDG locations.
    #[must_use]
    pub fn from_env() -> Self {
        let (dirs, usage) = locations(|k| std::env::var(k).ok());
        Self::new(dirs, usage)
    }

    /// The index, rebuilt when the dirs or usage file changed since the last call.
    ///
    /// # Errors
    /// The blocking scan failed.
    pub async fn index(&self) -> Result<Rc<AppIndex>, ToolError> {
        let seen = self.cache.borrow().as_ref().map(|(s, _)| *s);
        let (dirs, usage) = (self.dirs.clone(), self.usage.clone());
        let fresh = tokio::task::spawn_blocking(move || {
            let now = stamp(&dirs, usage.as_deref());
            (seen != Some(now)).then(|| (now, AppIndex::load(&dirs, usage.as_deref())))
        })
        .await
        .map_err(|e| ToolError::Failed(format!("app scan: {e}")))?;
        let mut cache = self.cache.borrow_mut();
        if let Some((now, idx)) = fresh {
            *cache = Some((now, Rc::new(idx)));
        }
        cache
            .as_ref()
            .map(|(_, i)| Rc::clone(i))
            .ok_or_else(|| ToolError::Failed("app index missing".into()))
    }

    async fn execute(&self, call: Call, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let index = self.index().await?;
        match call {
            Call::List(query) => {
                let found = index.search(query.as_deref().unwrap_or(""));
                let names: Vec<&str> = found
                    .iter()
                    .take(LIST_MAX)
                    .map(|a| a.name.as_str())
                    .collect();
                let more = found.len().saturating_sub(LIST_MAX);
                let text = match (names.is_empty(), &query) {
                    (true, None) => "No apps found.".into(),
                    (true, Some(q)) => format!("No installed app matches {}.", clean(q)),
                    _ if more > 0 => format!("{}, and {more} more.", names.join(", ")),
                    _ => names.join(", "),
                };
                // Names come from desktop files: short metadata, wrapped but not tainting.
                Ok(ToolOutput {
                    text,
                    untrusted: (!names.is_empty()).then(|| "apps".into()),
                    ..ToolOutput::default()
                })
            }
            Call::Launch(name) => {
                let app = index
                    .launchable(&name)
                    .ok_or_else(|| ToolError::NotFound(format!("an app called {name}")))?;
                if ctx.run.exists("uwsm") {
                    // Service mode returns once the unit starts; scope (the default) blocks.
                    let argv: Vec<String> = ["uwsm", "app", "-t", "service", "--"]
                        .map(String::from)
                        .into_iter()
                        .chain([format!("{}.desktop", app.id)])
                        .collect();
                    let out = ctx.run.run(&argv, TIMEOUT).await?;
                    if out.status != 0 {
                        return Err(ToolError::Failed(format!("uwsm exited {}", out.status)));
                    }
                } else {
                    let argv = ["gtk-launch", "--", app.id.as_str()].map(String::from);
                    spawn_detached(ctx, None, "app", &argv).await?;
                }
                let text = format!("Opening {}.", clean(&app.name));
                Ok(ToolOutput {
                    template: Some(text.clone()),
                    text,
                    ..ToolOutput::default()
                })
            }
        }
    }
}

impl Tool for Apps {
    fn name(&self) -> &'static str {
        "apps"
    }

    fn description(&self) -> &'static str {
        "Open an installed desktop app by name (to switch to an open one, use windows), list the apps the user opens most, or find installed apps by kind (browser, music)."
    }

    fn capability(&self) -> &'static str {
        "open installed apps, find them by kind and list the ones the user opens most"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["launch", "list"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        match action {
            "launch" => Some(Tier::Act),
            "list" => Some(Tier::Read),
            _ => None,
        }
    }

    fn label(&self, args: &Value) -> String {
        match args.get("action").and_then(Value::as_str) {
            Some("list") => "Checking apps".into(),
            _ => match args.get("name").and_then(Value::as_str).map(clean) {
                Some(n) if !n.is_empty() => format!("Opening {n}"),
                _ => "Opening an app".into(),
            },
        }
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let args: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            self.execute(args.validate()?, ctx).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Paths};
    use crate::tools::{CmdOutput, FakeRunner};
    use serde_json::json;

    fn data() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
    }

    fn dirs() -> Vec<PathBuf> {
        vec![data().join("applications")]
    }

    fn index() -> AppIndex {
        AppIndex::load(&dirs(), None)
    }

    fn ids(i: &AppIndex) -> Vec<&str> {
        i.apps.iter().map(|a| a.id.as_str()).collect()
    }

    fn ctx(fake: &Rc<FakeRunner>) -> ToolCtx {
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k".into(),
            runtime: "/r".into(),
        };
        ToolCtx::new(fake.clone(), Rc::new(Config::default()), Rc::new(paths)).unwrap()
    }

    fn ok() -> CmdOutput {
        CmdOutput::default()
    }

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_string()).collect()
    }

    fn tool() -> Apps {
        Apps::new(dirs(), None)
    }

    #[test]
    fn exact_name_scores_high() {
        let i = index();
        let (app, s) = i.best("firefox").unwrap();
        assert_eq!(app.id, "firefox");
        assert!(s >= 0.9, "{s}");
        assert_eq!(i.best("Spotify").unwrap().0.id, "spotify");
    }

    #[test]
    fn keywords_and_generic_match() {
        let i = index();
        let (app, s) = i.best("web browser").unwrap();
        assert_eq!((app.id.as_str(), s >= 0.5), ("firefox", true), "{s}");
        assert_eq!(i.best("music player").unwrap().0.id, "spotify");
    }

    #[test]
    fn confident_needs_a_spelled_out_unique_match() {
        let i = index();
        for (q, id) in [
            ("firefox", "firefox"),
            ("Firefox", "firefox"),
            ("spotify", "spotify"),
            ("music player", "spotify"),
            ("terminal", "kitty"),
        ] {
            assert_eq!(i.confident(q).map(|a| a.id.as_str()), Some(id), "{q}");
        }
        for q in [
            "fire",
            "sig",
            "ki",
            "",
            "pod bay doors",
            "the car",
            "web",
            "browser",
        ] {
            assert!(i.confident(q).is_none(), "{q}");
        }
    }

    #[test]
    fn nonsense_stays_below_threshold() {
        let i = index();
        assert!(i.best("pod bay doors").is_none_or(|(_, s)| s < 0.5));
        assert!(i.best("   ").is_none());
    }

    #[test]
    fn skips_hidden_nodisplay_links_and_garbage() {
        let i = index();
        let got = ids(&i);
        for gone in ["hidden-app", "nodisplay-app", "link", "garbage"] {
            assert!(!got.contains(&gone), "{gone} in {got:?}");
        }
        assert!(
            got.contains(&"firefox") && got.contains(&"sub-nested"),
            "{got:?}"
        );
    }

    #[test]
    fn first_dir_wins() {
        let a = [data().join("applications"), data().join("applications2")];
        let i = AppIndex::load(&a, None);
        let ff: Vec<_> = i.apps.iter().filter(|x| x.id == "firefox").collect();
        assert_eq!(ff.len(), 1);
        assert_eq!(ff[0].name, "Firefox");
        let b = [data().join("applications2"), data().join("applications")];
        let i = AppIndex::load(&b, None);
        assert_eq!(i.best("firefox").unwrap().0.name, "Firefox Shadow");
    }

    #[test]
    fn usage_breaks_ties() {
        let dir = tempfile::tempdir().unwrap();
        let u = dir.path().join("usage.json");
        std::fs::write(&u, r#"{"spotify":{"count":5,"last":1}}"#).unwrap();
        // Signal sorts before Spotify by name; usage must beat that.
        assert_eq!(index().best("s").unwrap().0.id, "signal");
        let i = AppIndex::load(&dirs(), Some(&u));
        assert_eq!(i.best("s").unwrap().0.id, "spotify");
        assert_eq!(i.top(2)[0].id, "spotify");
    }

    #[test]
    fn bad_usage_file_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let u = dir.path().join("usage.json");
        std::fs::write(&u, "{nope").unwrap();
        assert_eq!(
            AppIndex::load(&dirs(), Some(&u)).top(100).len(),
            index().apps.len()
        );
        let missing = dir.path().join("none.json");
        assert!(!AppIndex::load(&dirs(), Some(&missing)).apps.is_empty());
    }

    #[test]
    fn top_orders_by_usage_then_name() {
        let names: Vec<_> = index().top(3).iter().map(|a| a.name.clone()).collect();
        assert_eq!(names, ["Firefox", "kitty", "Nested Tool"]);
        assert_eq!(index().top(0).len(), 0);
    }

    #[tokio::test]
    async fn launch_via_uwsm() {
        let f = Rc::new(FakeRunner::new());
        f.script("uwsm", ok());
        let o = tool()
            .call(json!({"action":"launch","name":"firefox"}), &ctx(&f))
            .await
            .unwrap();
        assert_eq!(
            f.calls(),
            vec![argv(&[
                "uwsm",
                "app",
                "-t",
                "service",
                "--",
                "firefox.desktop"
            ])]
        );
        assert_eq!(o.template.as_deref(), Some("Opening Firefox."));
    }

    #[tokio::test]
    async fn apps_gtk_fallback_detached() {
        let f = Rc::new(FakeRunner::new());
        f.script("systemd-run", ok());
        tool()
            .call(json!({"action":"launch","name":"Firefox"}), &ctx(&f))
            .await
            .unwrap();
        assert_eq!(
            f.calls(),
            vec![argv(&[
                "systemd-run",
                "--user",
                "--collect",
                "--quiet",
                "--expand-environment=no",
                "-p",
                "Type=exec",
                "--description=mono app",
                "--",
                "gtk-launch",
                "--",
                "firefox"
            ])]
        );
    }

    #[tokio::test]
    async fn launch_failure_and_not_found() {
        let f = Rc::new(FakeRunner::new());
        f.script("systemd-run", CmdOutput { status: 3, ..ok() });
        let e = tool()
            .call(json!({"action":"launch","name":"kitty"}), &ctx(&f))
            .await
            .unwrap_err();
        assert!(matches!(e, ToolError::Failed(_)), "{e:?}");

        let f = Rc::new(FakeRunner::new());
        let e = tool()
            .call(
                json!({"action":"launch","name":"pod bay\ndoors\u{7}"}),
                &ctx(&f),
            )
            .await
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "I couldn't find an app called pod bay doors."
        );
        assert!(f.calls().is_empty());
    }

    #[tokio::test]
    async fn vague_and_ambiguous_names_do_not_launch() {
        let f = Rc::new(FakeRunner::new());
        f.script("uwsm", ok());
        for name in ["s", "fi", " s "] {
            let e = tool()
                .call(json!({"action":"launch","name":name}), &ctx(&f))
                .await
                .unwrap_err();
            assert!(matches!(e, ToolError::NotFound(_)), "{name}: {e:?}");
        }
        let dir = tempfile::tempdir().unwrap();
        for n in ["one", "two"] {
            std::fs::write(
                dir.path().join(format!("{n}.desktop")),
                format!("[Desktop Entry]\nType=Application\nName=Foo {n}\n"),
            )
            .unwrap();
        }
        let t = Apps::new(vec![dir.path().to_path_buf()], None);
        let e = t
            .call(json!({"action":"launch","name":"foo"}), &ctx(&f))
            .await
            .unwrap_err();
        assert_eq!(e.to_string(), "I couldn't find an app called foo.");
        assert!(f.calls().is_empty());
        // An exact name still wins a tie, and clear queries launch.
        t.call(json!({"action":"launch","name":"foo one"}), &ctx(&f))
            .await
            .unwrap();
        tool()
            .call(json!({"action":"launch","name":"web browser"}), &ctx(&f))
            .await
            .unwrap();
        assert_eq!(f.calls().len(), 2);
    }

    #[test]
    fn oversized_and_non_regular_files_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let big = format!(
            "[Desktop Entry]\nType=Application\nName=Big\nComment={}\n",
            "x".repeat(300_000)
        );
        std::fs::write(dir.path().join("big.desktop"), big).unwrap();
        std::fs::write(
            dir.path().join("ok.desktop"),
            "[Desktop Entry]\nType=Application\nName=Ok\n",
        )
        .unwrap();
        std::fs::create_dir(dir.path().join("d.desktop")).unwrap();
        let fifo = dir.path().join("fifo.desktop");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        std::os::unix::fs::symlink(&fifo, dir.path().join("link.desktop")).unwrap();
        let root = dir.path().to_path_buf();
        // A regressed guard would block in `open`; fail instead of hanging the suite.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let i = AppIndex::load(std::slice::from_ref(&root), None);
            let ids: Vec<String> = i.apps.iter().map(|a| a.id.clone()).collect();
            let big = read_bounded(&root.join("big.desktop")).map(|t| t.len());
            let blocked = [root.join("fifo.desktop"), root.join("link.desktop"), root]
                .iter()
                .all(|p| read_bounded(p).is_none());
            let _ = tx.send((ids, big, blocked));
        });
        let (ids, big, blocked) = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("load/read hung on a FIFO");
        // The big file is cut at the cap but its head still parses.
        assert_eq!(ids, ["big", "ok"]);
        assert_eq!(big.and_then(|n| u64::try_from(n).ok()), Some(MAX_FILE));
        assert!(blocked, "FIFO, FIFO symlink or dir was read");
    }

    #[tokio::test]
    async fn bad_args() {
        let f = Rc::new(FakeRunner::new());
        for a in [
            json!({"action":"launch"}),
            json!({"action":"launch","name":"  "}),
            json!({"action":"nope"}),
            json!({"action":"list","extra":1}),
        ] {
            let e = tool().call(a, &ctx(&f)).await.unwrap_err();
            assert!(matches!(e, ToolError::BadArgs(_)), "{e:?}");
        }
    }

    #[tokio::test]
    async fn list_names() {
        let f = Rc::new(FakeRunner::new());
        let o = tool()
            .call(json!({"action":"list"}), &ctx(&f))
            .await
            .unwrap();
        assert_eq!(o.text, "Firefox, kitty, Nested Tool, Signal, Spotify");
        assert!(o.template.is_none());
        // Names come from desktop files: wrapped as metadata, not bulk, so no taint.
        assert_eq!(o.untrusted.as_deref(), Some("apps"));
        assert!(!o.bulk);
        let none = Apps::new(vec![], None)
            .call(json!({"action":"list"}), &ctx(&f))
            .await
            .unwrap();
        assert_eq!(none.text, "No apps found.");
        assert!(none.untrusted.is_none());
    }

    async fn query(q: &str) -> String {
        let f = Rc::new(FakeRunner::new());
        tool()
            .call(json!({"action":"list","query":q}), &ctx(&f))
            .await
            .unwrap()
            .text
    }

    #[tokio::test]
    async fn list_query_matches_names_keywords_and_categories() {
        // Keyword, plural, category only, generic name, name.
        assert_eq!(query("browser").await, "Firefox");
        assert_eq!(query("web browsers").await, "Firefox");
        assert_eq!(query("AUDIO").await, "Spotify");
        assert_eq!(query("music").await, "Spotify");
        assert_eq!(query("terminal apps").await, "kitty");
        assert_eq!(query("signal").await, "Signal");
        assert_eq!(
            query("spreadsheet").await,
            "No installed app matches spreadsheet."
        );
    }

    #[tokio::test]
    async fn list_says_when_it_is_partial() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..45 {
            std::fs::write(
                dir.path().join(format!("a{i:02}.desktop")),
                format!("[Desktop Entry]\nType=Application\nName=App {i:02}\nCategories=Game;\n"),
            )
            .unwrap();
        }
        let t = Apps::new(vec![dir.path().to_path_buf()], None);
        let f = Rc::new(FakeRunner::new());
        let text = list(&t, &f).await;
        assert!(text.starts_with("App 00, App 01, "), "{text}");
        assert!(text.ends_with("App 29, and 15 more."), "{text}");
        let c = ctx(&f);
        let o = t
            .call(json!({"action":"list","query":"games"}), &c)
            .await
            .unwrap();
        assert!(o.text.ends_with("and 15 more."), "{}", o.text);
    }

    async fn list(t: &Apps, f: &Rc<FakeRunner>) -> String {
        let c = ctx(f);
        t.call(json!({"action":"list"}), &c).await.unwrap().text
    }

    #[tokio::test]
    async fn index_reloads_when_dir_changes() {
        let dir = tempfile::tempdir().unwrap();
        let t = Apps::new(vec![dir.path().to_path_buf()], None);
        let f = Rc::new(FakeRunner::new());
        assert_eq!(list(&t, &f).await, "No apps found.");
        // Dir mtimes tick coarsely; make sure the write lands on a later one.
        tokio::time::sleep(Duration::from_millis(30)).await;
        std::fs::write(
            dir.path().join("a.desktop"),
            "[Desktop Entry]\nType=Application\nName=Alpha\n",
        )
        .unwrap();
        assert_eq!(list(&t, &f).await, "Alpha");
    }

    #[test]
    fn locations_follow_xdg() {
        let get = |m: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                m.iter()
                    .find(|(a, _)| *a == k)
                    .map(|(_, v)| (*v).to_string())
            }
        };
        let (d, u) = locations(get(&[("HOME", "/h")]));
        assert_eq!(
            d,
            [
                "/h/.local/share/applications",
                "/usr/local/share/applications",
                "/usr/share/applications"
            ]
            .map(PathBuf::from)
        );
        assert_eq!(u.unwrap(), Path::new("/h/.local/state/monoline/usage.json"));
        let (d, u) = locations(get(&[
            ("XDG_DATA_HOME", "/dh"),
            ("XDG_DATA_DIRS", "/a:/b"),
            ("XDG_STATE_HOME", "/sh"),
        ]));
        assert_eq!(
            d,
            ["/dh/applications", "/a/applications", "/b/applications"].map(PathBuf::from)
        );
        assert_eq!(u.unwrap(), Path::new("/sh/monoline/usage.json"));
    }

    #[test]
    fn tiers_labels_schema() {
        let t = tool();
        assert_eq!(t.tier("launch"), Some(Tier::Act));
        assert_eq!(t.tier("list"), Some(Tier::Read));
        assert_eq!(t.tier("zap"), None);
        assert_eq!(t.actions(), ["launch", "list"]);
        assert_eq!(
            t.label(&json!({"action":"launch","name":"Fire\nfox"})),
            "Opening Fire fox"
        );
        assert_eq!(t.label(&json!({"action":"list"})), "Checking apps");
        let s = t.schema();
        assert_eq!(s["properties"]["action"]["enum"], json!(["launch", "list"]));
        assert_eq!(s["required"], json!(["action"]));
        assert!(!s.to_string().contains("$ref"));
    }
}
