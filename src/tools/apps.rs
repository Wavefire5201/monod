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
use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};

/// Wall-clock limit for the launch command.
const TIMEOUT: Duration = Duration::from_secs(5);
/// Minimum normalised score to launch.
const MIN_SCORE: f32 = 0.5;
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
                let Some(e) = std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|t| desktop_entry::parse(&t))
                else {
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
    #[must_use]
    pub fn best(&self, query: &str) -> Option<(&App, f32)> {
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
            return None;
        }
        let mut best: Option<(&App, u32)> = None;
        for app in &self.apps {
            let kw = app.keywords.join(" ");
            let raw = [Some(app.name.as_str()), app.generic.as_deref(), Some(&kw)]
                .into_iter()
                .flatten()
                .map(&mut score)
                .max()
                .unwrap_or(0);
            if raw == 0 {
                continue;
            }
            let better = best.is_none_or(|(b, bs)| {
                raw.cmp(&bs)
                    .then(self.count(app).cmp(&self.count(b)))
                    .then_with(|| b.name.cmp(&app.name))
                    .is_gt()
            });
            if better {
                best = Some((app, raw));
            }
        }
        #[allow(clippy::cast_precision_loss)]
        best.map(|(a, raw)| (a, (raw as f32 / ceiling as f32).min(1.0)))
    }

    /// Up to `n` apps, most used first, then by name.
    #[must_use]
    pub fn top(&self, n: usize) -> Vec<&App> {
        let mut v: Vec<&App> = self.apps.iter().collect();
        v.sort_by(|a, b| {
            self.count(b)
                .cmp(&self.count(a))
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        });
        v.truncate(n);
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

/// Collapses whitespace, drops control characters and caps the length; for model-sourced text.
fn clean(s: &str) -> String {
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

/// The apps tool: opens installed apps by fuzzy name and lists the most used.
#[derive(Debug)]
pub struct Apps {
    dirs: Vec<PathBuf>,
    usage: Option<PathBuf>,
    cache: RefCell<Option<(Stamp, Rc<AppIndex>)>>,
}

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    // Open the app called `name`.
    Launch,
    // Names of the apps the user opens most.
    List,
}

/// Flat arguments as the model sends them.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    /// Whether to open an app or list the usual ones.
    action: Action,
    /// For action=launch: the app's name as the user said it. Ignored for list.
    name: Option<String>,
}

/// Validated call.
#[derive(Debug, PartialEq, Eq)]
enum Call {
    Launch(String),
    List,
}

impl Args {
    fn validate(self) -> Result<Call, ToolError> {
        match self.action {
            Action::List => Ok(Call::List),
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
            cache: RefCell::new(None),
        }
    }

    /// Tool over the real XDG locations.
    #[must_use]
    pub fn from_env() -> Self {
        let (dirs, usage) = locations(|k| std::env::var(k).ok());
        Self::new(dirs, usage)
    }

    /// The index, rebuilt when the dirs or usage file changed since the last call.
    async fn index(&self) -> Result<Rc<AppIndex>, ToolError> {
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
            Call::List => {
                let names: Vec<&str> = index
                    .top(LIST_MAX)
                    .into_iter()
                    .map(|a| a.name.as_str())
                    .collect();
                let text = if names.is_empty() {
                    "No apps found.".into()
                } else {
                    names.join(", ")
                };
                Ok(ToolOutput {
                    text,
                    ..ToolOutput::default()
                })
            }
            Call::Launch(name) => {
                let app = index
                    .best(&name)
                    .filter(|(_, s)| *s >= MIN_SCORE)
                    .map(|(a, _)| a)
                    .ok_or_else(|| ToolError::NotFound(format!("an app called {name}")))?;
                let argv: Vec<String> = if ctx.run.exists("uwsm") {
                    ["uwsm", "app", "--"]
                        .map(String::from)
                        .into_iter()
                        .chain([format!("{}.desktop", app.id)])
                        .collect()
                } else {
                    vec!["gtk-launch".into(), app.id.clone()]
                };
                let out = ctx.run.run(&argv, TIMEOUT).await?;
                if out.status != 0 {
                    return Err(ToolError::Failed(format!(
                        "{} exited {}",
                        argv[0], out.status
                    )));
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
        "Open an installed desktop app by name, or list the apps the user opens most."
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
            vec![argv(&["uwsm", "app", "--", "firefox.desktop"])]
        );
        assert_eq!(o.template.as_deref(), Some("Opening Firefox."));
    }

    #[tokio::test]
    async fn launch_via_gtk_launch_without_uwsm() {
        let f = Rc::new(FakeRunner::new());
        f.script("gtk-launch", ok());
        tool()
            .call(json!({"action":"launch","name":"Firefox"}), &ctx(&f))
            .await
            .unwrap();
        assert_eq!(f.calls(), vec![argv(&["gtk-launch", "firefox"])]);
    }

    #[tokio::test]
    async fn launch_failure_and_not_found() {
        let f = Rc::new(FakeRunner::new());
        f.script("gtk-launch", CmdOutput { status: 3, ..ok() });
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
