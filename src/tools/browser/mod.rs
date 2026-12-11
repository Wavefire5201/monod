//! `browser` tool: `open` and `search` hand a page to the user's everyday browser through
//! `xdg-open`; `read` and `tabs` (and Task 16's actions) drive the agent profile, a headless
//! Brave behind monod's filtering proxy.

mod proxy;
mod session;

use std::cell::RefCell;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use url::Url;

use self::session::Session;
use super::detach::spawn_detached;
use super::web_fetch::spoken_url;
use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::net::check_url;
use crate::safety::{Promotion, web_url};
use crate::text::{phrase, single_line};

/// Longest `query`, in characters.
const QUERY_MAX: usize = 200;
/// Longest `text`, in characters.
const TEXT_MAX: usize = 500;
/// Longest query quoted in a confirm question or a spoken reply.
const QUOTE_MAX: usize = 60;
/// Longest query in a `tool` event label.
const LABEL_MAX: usize = 40;
/// The search page opened when no `SearXNG` is configured.
const DUCKDUCKGO: &str = "https://duckduckgo.com/";
/// Longest `read` result, in characters (spec §13: 3k tokens).
const READ_MAX: usize = 12_000;
/// Longest page title kept.
const TITLE_MAX: usize = 200;
/// Longest tab title listed.
const TAB_TITLE_MAX: usize = 80;
/// Longest tab address listed.
const TAB_URL_MAX: usize = 120;
/// Most tabs listed.
const TABS_MAX: usize = 20;
/// What `tabs` says with no session.
const NOT_OPEN: &str = "The agent browser isn't open.";

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Open,
    Search,
    Read,
    Click,
    Type,
    Scroll,
    Back,
    Tabs,
}

impl Action {
    fn name(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Search => "search",
            Self::Read => "read",
            Self::Click => "click",
            Self::Type => "type",
            Self::Scroll => "scroll",
            Self::Back => "back",
            Self::Tabs => "tabs",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Direction {
    Up,
    Down,
}

// `element`, `submit` and `direction` are read by the agent-profile actions (Tasks 15-16).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Args {
    action: Action,
    /// Web address.
    url: Option<String>,
    /// Search words.
    query: Option<String>,
    /// Page element, like e5.
    #[serde(rename = "ref")]
    element: Option<String>,
    /// Text to type.
    #[schemars(length(max = 500))]
    text: Option<String>,
    /// Press Enter after typing.
    submit: Option<bool>,
    direction: Option<Direction>,
}

/// The `browser` tool.
#[derive(Debug)]
pub struct Browser {
    /// The last page handed to the everyday browser, for "read me this page".
    last_opened: RefCell<Option<Url>>,
    /// The agent profile.
    session: Session,
}

impl Default for Browser {
    fn default() -> Self {
        Self::new(Session::from_env())
    }
}

fn action_of(args: &Value) -> Option<&str> {
    args.get("action").and_then(Value::as_str)
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

/// `query` trimmed and flattened to one line; `BadArgs` when empty or too long.
fn clean_query(q: &str) -> Result<String, ToolError> {
    if q.chars().count() > QUERY_MAX {
        return Err(ToolError::BadArgs("`query` is over 200 characters".into()));
    }
    let q = single_line(q, QUERY_MAX);
    if q.is_empty() {
        return Err(ToolError::BadArgs("`query` is empty".into()));
    }
    Ok(q)
}

/// The search page for `query`: `SearXNG`'s `/search?q=…` when configured, else `DuckDuckGo`.
fn search_url(ctx: &ToolCtx, query: &str) -> Result<Url, ToolError> {
    let bad = || ToolError::Failed("search address".into());
    let mut url = match &ctx.config.search.searxng_url {
        Some(u) => {
            let mut u = u.clone();
            u.path_segments_mut()
                .map_err(|()| bad())?
                .pop_if_empty()
                .push("search");
            u
        }
        None => Url::parse(DUCKDUCKGO).map_err(|_| bad())?,
    };
    url.query_pairs_mut().clear().append_pair("q", query);
    // The same scheme and host rules as an address the model gave.
    web_url(url.as_str()).map_err(|_| bad())
}

fn spoken(text: String) -> ToolOutput {
    ToolOutput {
        text: text.clone(),
        template: Some(text),
        ..ToolOutput::default()
    }
}

impl Browser {
    fn new(session: Session) -> Self {
        Self {
            last_opened: RefCell::default(),
            session,
        }
    }

    /// `read`: `url`, else the agent page that is open, else the page last opened in the
    /// everyday browser. A named page's host must resolve to public addresses before anything
    /// starts; the page the browser ends on is checked again ([`Session::guard_url`]).
    async fn read(&self, ctx: &ToolCtx, url: Option<String>) -> Result<ToolOutput, ToolError> {
        let target = match url {
            Some(u) => Some(web_url(&u)?),
            None if self.session.has_page() => None,
            None => {
                let last = self.last_opened.borrow().clone();
                Some(last.ok_or_else(|| ToolError::BadArgs("which page?".into()))?)
            }
        };
        if let Some(u) = &target {
            check_url(&ctx.net, u).await?;
        }
        self.session.ensure(ctx).await?;
        if let Some(u) = &target {
            self.session.navigate(ctx, u).await?;
        }
        let Some(here) = self.session.guard_url(ctx).await? else {
            return Err(ToolError::Failed("no page loaded".into()));
        };
        let snapshot = self.session.snapshot(ctx).await?;
        let title = self
            .session
            .ab(ctx, &["get", "title"], session::AB_TIMEOUT)
            .await?;
        let text = format!("{}\n{here}\n\n{snapshot}", single_line(&title, TITLE_MAX));
        let text: String = text.chars().take(READ_MAX).collect();
        let host = here.host_str().unwrap_or_default();
        Ok(ToolOutput::bulk_from(format!("web:{host}"), text))
    }

    /// `tabs`: the agent profile's tabs, one `title - url` line each; titles are page text.
    async fn tabs(&self, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        if !self.session.is_open() {
            return Ok(spoken(NOT_OPEN.into()));
        }
        self.session.ensure(ctx).await?;
        let tabs = self.session.tabs(ctx).await?;
        let lines: Vec<String> = tabs
            .iter()
            .take(TABS_MAX)
            .map(|t| {
                let current = if t.active { " (current)" } else { "" };
                format!(
                    "{} - {}{current}",
                    single_line(&t.title, TAB_TITLE_MAX),
                    single_line(&t.url, TAB_URL_MAX)
                )
            })
            .collect();
        Ok(ToolOutput {
            text: lines.join("\n"),
            untrusted: Some("web:tabs".into()),
            ..ToolOutput::default()
        })
    }

    /// Hands `url` to `xdg-open` in a new unit. It is a normalised http(s) string and one argv
    /// element that starts with the scheme, so it cannot be an option.
    async fn xdg_open(&self, ctx: &ToolCtx, url: &Url) -> Result<(), ToolError> {
        if !ctx.run.exists("xdg-open") {
            return Err(ToolError::Unavailable("xdg-open".into()));
        }
        spawn_detached(ctx, None, &["xdg-open".into(), url.to_string()]).await?;
        *self.last_opened.borrow_mut() = Some(url.clone());
        Ok(())
    }

    async fn open(&self, ctx: &ToolCtx, url: Option<String>) -> Result<ToolOutput, ToolError> {
        let url = web_url(url.as_deref().unwrap_or_default())?;
        self.xdg_open(ctx, &url).await?;
        let host = url.host_str().unwrap_or_default();
        Ok(spoken(format!("Opening {host}.")))
    }

    async fn search(&self, ctx: &ToolCtx, query: Option<String>) -> Result<ToolOutput, ToolError> {
        let query = clean_query(query.as_deref().unwrap_or_default())?;
        let url = search_url(ctx, &query)?;
        self.xdg_open(ctx, &url).await?;
        let (said, _) = phrase(&query, QUOTE_MAX);
        Ok(spoken(format!("Searching for {said}.")))
    }
}

impl Tool for Browser {
    fn name(&self) -> &'static str {
        "browser"
    }

    fn description(&self) -> &'static str {
        "Open a website or web search in the user's browser, or read and click through a page."
    }

    fn capability(&self) -> &'static str {
        "open websites and searches in the user's browser, and read or click through a page"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &[
            "open", "search", "read", "click", "type", "scroll", "back", "tabs",
        ]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        match action {
            "open" | "search" | "scroll" | "back" | "click" => Some(Tier::Act),
            "read" | "tabs" => Some(Tier::Read),
            "type" => Some(Tier::Confirm),
            _ => None,
        }
    }

    fn label(&self, args: &Value) -> String {
        let host = || {
            str_arg(args, "url")
                .and_then(|u| web_url(u).ok())
                .and_then(|u| u.host_str().map(str::to_owned))
        };
        match action_of(args) {
            Some("open") => {
                host().map_or_else(|| "Opening a page".into(), |h| format!("Opening {h}"))
            }
            Some("search") => format!(
                "Searching for {}",
                single_line(str_arg(args, "query").unwrap_or_default(), LABEL_MAX)
            ),
            Some("read") => "Reading the page".into(),
            Some("click") => "Clicking".into(),
            Some("type") => "Typing".into(),
            Some("scroll") => "Scrolling".into(),
            Some("back") => "Going back".into(),
            Some("tabs") => "Checking the tabs".into(),
            _ => "Using the browser".into(),
        }
    }

    // The address without its scheme, and the query, each cut at 60 characters with "and
    // more": they are where a tainted model would put stolen text.
    fn confirm_question(&self, args: &Value) -> String {
        let page = str_arg(args, "url").and_then(spoken_url);
        match (action_of(args), page) {
            (Some("open"), Some(p)) => format!("Open {p} in your browser?"),
            (Some("open"), None) => "Open that page in your browser?".into(),
            (Some("search"), _) => {
                let (q, cut) = phrase(str_arg(args, "query").unwrap_or_default(), QUOTE_MAX);
                let more = if cut { " and more" } else { "" };
                format!("Search the web for \"{q}\"{more} in your browser?")
            }
            (Some("read"), Some(p)) => format!("Read the page at {p}?"),
            (Some("click"), _) => "Click that on the page?".into(),
            (Some("type"), _) => "Type that into the page?".into(),
            _ => "Do that in the browser?".into(),
        }
    }

    // Outside text could steer the browser to any address or search (spec §12.2).
    fn promotion(&self, action: &str, args: &Value) -> Promotion {
        match action {
            "open" | "search" | "click" | "type" => Promotion::Always,
            "read" => {
                str_arg(args, "url").map_or(Promotion::No, |u| Promotion::UnlessSeen(u.into()))
            }
            _ => Promotion::No,
        }
    }

    // Closes the agent profile (ruling #27).
    fn shutdown<'a>(&'a self, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            self.session.stop(ctx).await?;
            Ok(ToolOutput::default())
        })
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let a: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            if a.text
                .as_ref()
                .is_some_and(|t| t.chars().count() > TEXT_MAX)
            {
                return Err(ToolError::BadArgs("`text` is over 500 characters".into()));
            }
            match a.action {
                Action::Open => self.open(ctx, a.url).await,
                Action::Search => self.search(ctx, a.query).await,
                Action::Read => self.read(ctx, a.url).await,
                Action::Tabs => self.tabs(ctx).await,
                other => Err(ToolError::Unavailable(format!("browser.{}", other.name()))),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use serde_json::json;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::task::LocalSet;

    use super::session::RefInfo;
    use super::session::testing::{INJECTED, Rig, rig as rig_session};
    use super::*;
    use crate::config::Config;
    use crate::net::PRIVATE;
    use crate::safety::{Taint, effective_tier};
    use crate::tools::{CmdOutput, CommandRunner, FakeRunner, test_ctx, tool_tokens};

    fn rig() -> (Browser, Rc<FakeRunner>, ToolCtx) {
        let run = Rc::new(FakeRunner::new());
        run.script("systemd-run", CmdOutput::default());
        run.set_exists("xdg-open");
        let ctx = test_ctx(run.clone());
        (Browser::default(), run, ctx)
    }

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_owned()).collect()
    }

    const HEAD: [&str; 8] = [
        "systemd-run",
        "--user",
        "--collect",
        "--quiet",
        "--expand-environment=no",
        "-p",
        "Type=exec",
        "--",
    ];

    fn spawned(run: &FakeRunner) -> Vec<Vec<String>> {
        run.calls()
    }

    fn expected(rest: &[&str]) -> Vec<String> {
        let mut v = argv(&HEAD);
        v.extend(argv(rest));
        v
    }

    #[tokio::test]
    async fn open_hands_the_normalised_url_to_xdg_open() {
        let (b, run, ctx) = rig();
        let out = b
            .call(json!({"action": "open", "url": "example.com"}), &ctx)
            .await
            .unwrap();
        assert_eq!(
            spawned(&run),
            [expected(&["xdg-open", "https://example.com/"])]
        );
        assert_eq!(out.template.as_deref(), Some("Opening example.com."));
        assert!(out.untrusted.is_none() && !out.bulk);
        assert_eq!(
            b.last_opened.borrow().as_ref().map(Url::as_str),
            Some("https://example.com/")
        );
    }

    #[tokio::test]
    async fn open_refuses_anything_but_web_addresses() {
        let (b, run, ctx) = rig();
        for u in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,hi",
            "ftp://example.com/",
            "https://user:pw@example.com/",
            "-o",
            "",
        ] {
            let r = b.call(json!({"action": "open", "url": u}), &ctx).await;
            assert!(matches!(r, Err(ToolError::BadArgs(_))), "{u:?}: {r:?}");
        }
        let r = b.call(json!({"action": "open"}), &ctx).await;
        assert!(matches!(r, Err(ToolError::BadArgs(_))), "{r:?}");
        assert!(spawned(&run).is_empty());
        assert!(b.last_opened.borrow().is_none());
    }

    #[tokio::test]
    async fn open_without_xdg_open_or_systemd_run_is_not_a_success() {
        let run = Rc::new(FakeRunner::new());
        run.script("systemd-run", CmdOutput::default());
        let ctx = test_ctx(run.clone());
        let b = Browser::default();
        let r = b
            .call(json!({"action": "open", "url": "https://a.org/"}), &ctx)
            .await;
        assert_eq!(r, Err(ToolError::Unavailable("xdg-open".into())));
        let run = Rc::new(FakeRunner::new());
        run.set_exists("xdg-open").script(
            "systemd-run",
            CmdOutput {
                status: 1,
                ..CmdOutput::default()
            },
        );
        let ctx = test_ctx(run);
        let r = b
            .call(json!({"action": "open", "url": "https://a.org/"}), &ctx)
            .await;
        assert!(matches!(r, Err(ToolError::Failed(_))), "{r:?}");
        assert!(b.last_opened.borrow().is_none());
    }

    #[tokio::test]
    async fn search_encodes_the_query() {
        let (b, run, ctx) = rig();
        let out = b
            .call(
                json!({"action": "search", "query": "rust & c++ #1 \"x\"\nok"}),
                &ctx,
            )
            .await
            .unwrap();
        let url = "https://duckduckgo.com/?q=rust+%26+c%2B%2B+%231+%22x%22+ok";
        assert_eq!(spawned(&run), [expected(&["xdg-open", url])]);
        assert_eq!(
            out.template.as_deref(),
            Some("Searching for rust & c++ #1 x ok.")
        );
        assert!(out.untrusted.is_none() && !out.bulk);
        assert_eq!(b.last_opened.borrow().as_ref().map(Url::as_str), Some(url));
    }

    #[tokio::test]
    async fn search_uses_searxng_when_configured() {
        let run = Rc::new(FakeRunner::new());
        run.script("systemd-run", CmdOutput::default());
        run.set_exists("xdg-open");
        let mut config = Config::default();
        config.search.searxng_url = Some(Url::parse("http://192.168.1.5:8888/").unwrap());
        let mut ctx = test_ctx(run.clone());
        ctx.config = Rc::new(config.clone());
        let b = Browser::default();
        b.call(json!({"action": "search", "query": "a&b=c"}), &ctx)
            .await
            .unwrap();
        // No trailing slash on the base works the same.
        config.search.searxng_url = Some(Url::parse("http://192.168.1.5:8888").unwrap());
        ctx.config = Rc::new(config);
        b.call(json!({"action": "search", "query": "a&b=c"}), &ctx)
            .await
            .unwrap();
        let url = "http://192.168.1.5:8888/search?q=a%26b%3Dc";
        assert_eq!(
            spawned(&run),
            [expected(&["xdg-open", url]), expected(&["xdg-open", url])]
        );
    }

    #[tokio::test]
    async fn search_needs_a_sane_query() {
        let (b, run, ctx) = rig();
        for q in ["", "  \n ", &"x".repeat(201)] {
            let r = b.call(json!({"action": "search", "query": q}), &ctx).await;
            assert!(matches!(r, Err(ToolError::BadArgs(_))), "{q:?}: {r:?}");
        }
        let r = b.call(json!({"action": "search"}), &ctx).await;
        assert!(matches!(r, Err(ToolError::BadArgs(_))), "{r:?}");
        assert!(spawned(&run).is_empty());
    }

    #[tokio::test]
    async fn bad_arguments_and_later_actions() {
        let (b, run, ctx) = rig();
        for a in [
            json!({"action": "nope"}),
            json!({"action": "open", "url": "https://a.org/", "extra": 1}),
            json!({"action": "type", "text": "x".repeat(501)}),
            json!({"action": "scroll", "direction": "sideways"}),
        ] {
            let r = b.call(a.clone(), &ctx).await;
            assert!(matches!(r, Err(ToolError::BadArgs(_))), "{a}: {r:?}");
        }
        for (a, name) in [
            ("click", "browser.click"),
            ("type", "browser.type"),
            ("scroll", "browser.scroll"),
            ("back", "browser.back"),
        ] {
            let r = b
                .call(
                    json!({"action": a, "ref": "@e5", "text": "x", "submit": true,
                        "direction": "down", "url": "https://a.org/"}),
                    &ctx,
                )
                .await;
            assert_eq!(r, Err(ToolError::Unavailable(name.into())));
        }
        assert!(spawned(&run).is_empty());
    }

    #[test]
    fn tiers_labels_and_capability() {
        let b = Browser::default();
        assert_eq!(
            b.actions(),
            [
                "open", "search", "read", "click", "type", "scroll", "back", "tabs"
            ]
        );
        for (a, t) in [
            ("open", Tier::Act),
            ("search", Tier::Act),
            ("read", Tier::Read),
            ("tabs", Tier::Read),
            ("scroll", Tier::Act),
            ("back", Tier::Act),
            ("click", Tier::Act),
            ("type", Tier::Confirm),
        ] {
            assert_eq!(b.tier(a), Some(t), "{a}");
        }
        assert_eq!(b.tier("close"), None);
        assert_eq!(
            b.capability(),
            "open websites and searches in the user's browser, and read or click through a page"
        );
        assert_eq!(
            b.label(&json!({"action": "open", "url": "github.com/a"})),
            "Opening github.com"
        );
        assert_eq!(
            b.label(&json!({"action": "open", "url": "::"})),
            "Opening a page"
        );
        assert_eq!(
            b.label(&json!({"action": "search", "query": "red\npanda <b>"})),
            "Searching for red panda b"
        );
        assert_eq!(
            b.label(&json!({"action": "read", "url": "https://a.org/"})),
            "Reading the page"
        );
        assert_eq!(b.label(&json!({"action": "tabs"})), "Checking the tabs");
    }

    /// The tool over a session rig.
    fn agent() -> (Browser, Rig) {
        let r = rig_session();
        (Browser::new(r.session()), r)
    }

    fn read_calls(r: &Rig, url: &str) -> Vec<Vec<String>> {
        vec![
            r.ab(&["open", url]),
            r.ab(&["get", "url"]),
            r.ab(&["snapshot", "-c", "--json"]),
            r.ab(&["get", "title"]),
        ]
    }

    #[tokio::test]
    async fn read_starts_session() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                let out = b
                    .call(json!({"action": "read", "url": "example.com"}), &r.ctx)
                    .await
                    .unwrap();
                let port = b.session.proxy_port().unwrap();
                let mut want = vec![
                    r.is_active(),
                    r.brave(true, port),
                    r.ab(&["stream", "disable"]),
                ];
                want.extend(read_calls(&r, "https://example.com/"));
                assert_eq!(r.run.calls(), want);
                assert_eq!(out.untrusted.as_deref(), Some("web:example.com"));
                assert!(out.bulk && out.template.is_none());
                assert!(
                    out.text
                        .starts_with("Example Domain\nhttps://example.com/\n\n- paragraph\n"),
                    "{}",
                    out.text
                );
                assert!(out.text.ends_with("- link \"Learn more\" [ref=e1]"));
                assert_eq!(b.session.ref_info("e1").unwrap().name, "Learn more");
            })
            .await;
    }

    #[tokio::test]
    async fn read_reuses_active_unit() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                b.call(
                    json!({"action": "read", "url": "https://example.com/"}),
                    &r.ctx,
                )
                .await
                .unwrap();
                let n = r.run.calls().len();
                b.call(json!({"action": "read", "url": "https://a.org/x"}), &r.ctx)
                    .await
                    .unwrap();
                let mut want = vec![r.is_active()];
                want.extend(read_calls(&r, "https://a.org/x"));
                assert_eq!(r.run.calls()[n..], want);
                // No url: the page that is open now, without navigating.
                let n = r.run.calls().len();
                let out = b.call(json!({"action": "read"}), &r.ctx).await.unwrap();
                assert_eq!(r.run.calls()[n..], {
                    let mut w = vec![r.is_active()];
                    w.extend(read_calls(&r, "")[1..].to_vec());
                    w
                });
                assert!(out.bulk);
                let starts = r
                    .run
                    .calls()
                    .iter()
                    .filter(|c| c[0] == "systemd-run")
                    .count();
                assert_eq!(starts, 1);
            })
            .await;
    }

    #[tokio::test]
    async fn read_after_open_uses_last_opened() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                b.call(json!({"action": "open", "url": "a.org/p?q=1"}), &r.ctx)
                    .await
                    .unwrap();
                b.call(json!({"action": "read"}), &r.ctx).await.unwrap();
                assert!(
                    r.run
                        .calls()
                        .contains(&r.ab(&["open", "https://a.org/p?q=1"]))
                );
            })
            .await;
    }

    #[tokio::test]
    async fn read_without_a_page_asks_which() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                let e = b.call(json!({"action": "read"}), &r.ctx).await;
                assert_eq!(e, Err(ToolError::BadArgs("which page?".into())));
                assert!(r.run.calls().is_empty());
                for u in ["javascript:alert(1)", "file:///etc/passwd", "-o"] {
                    let e = b.call(json!({"action": "read", "url": u}), &r.ctx).await;
                    assert!(matches!(e, Err(ToolError::BadArgs(_))), "{u}: {e:?}");
                }
                assert!(r.run.calls().is_empty());
            })
            .await;
    }

    #[tokio::test]
    async fn read_private_host_refused() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                for u in [
                    "http://127.0.0.1:8317/",
                    "http://127.0.0.1:8095/v1/models",
                    "http://evil.example/",
                    "http://[::1]:8095/",
                    "http://192.168.1.1/",
                ] {
                    let e = b.call(json!({"action": "read", "url": u}), &r.ctx).await;
                    assert_eq!(e, Err(ToolError::Refused(PRIVATE.into())), "{u}");
                }
                assert!(r.run.calls().is_empty(), "{:?}", r.run.calls());
                assert!(!b.session.is_open());
            })
            .await;
    }

    #[tokio::test]
    async fn read_lands_on_private_page_refused() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                r.run.script_when(
                    "env",
                    "url",
                    CmdOutput {
                        stdout: "http://127.0.0.1:8095/\n".into(),
                        ..CmdOutput::default()
                    },
                );
                let e = b
                    .call(
                        json!({"action": "read", "url": "https://example.com/"}),
                        &r.ctx,
                    )
                    .await;
                assert_eq!(e, Err(ToolError::Refused(PRIVATE.into())));
                let calls = r.run.calls();
                let n = calls.len();
                assert_eq!(
                    calls[n - 3..],
                    [
                        r.ab(&["open", "https://example.com/"]),
                        r.ab(&["get", "url"]),
                        r.ab(&["open", "about:blank"]),
                    ]
                );
                assert!(!calls.contains(&r.ab(&["snapshot", "-c", "--json"])));
                assert!(!b.session.has_page());
                // So a bare read doesn't go back to it.
                let e = b.call(json!({"action": "read"}), &r.ctx).await;
                assert_eq!(e, Err(ToolError::BadArgs("which page?".into())));
            })
            .await;
    }

    /// A runner that, while `open` of a web page runs, asks the session's proxy for a
    /// loopback address (the redirect a page would make), then fails the open.
    struct Redirecting {
        inner: Rc<FakeRunner>,
        proxy: Rc<std::cell::Cell<u16>>,
    }

    impl CommandRunner for Redirecting {
        fn run_capped<'a>(
            &'a self,
            argv: &'a [String],
            timeout: std::time::Duration,
            cap: usize,
        ) -> crate::tools::RunFuture<'a> {
            Box::pin(async move {
                let opening = argv.iter().any(|a| a == "open")
                    && argv.last().is_some_and(|u| u.starts_with("https://"));
                if !opening {
                    return self.inner.run_capped(argv, timeout, cap).await;
                }
                let mut s = tokio::net::TcpStream::connect(("127.0.0.1", self.proxy.get()))
                    .await
                    .unwrap();
                s.write_all(b"GET http://127.0.0.1:8095/ HTTP/1.1\r\n\r\n")
                    .await
                    .unwrap();
                let mut got = Vec::new();
                s.read_to_end(&mut got).await.unwrap();
                assert!(got.starts_with(b"HTTP/1.1 403"));
                self.inner.run_capped(argv, timeout, cap).await?;
                Ok(CmdOutput {
                    status: 1,
                    stdout: "✗ Navigation failed: net::ERR_HTTP_RESPONSE_CODE_FAILURE\n".into(),
                    ..CmdOutput::default()
                })
            })
        }

        fn exists(&self, program: &str) -> bool {
            self.inner.exists(program)
        }
    }

    #[tokio::test]
    async fn a_redirect_the_proxy_refused_is_a_refusal() {
        LocalSet::new()
            .run_until(async {
                let (b, mut r) = agent();
                let port = Rc::new(std::cell::Cell::new(0));
                r.ctx.run = Rc::new(Redirecting {
                    inner: r.run.clone(),
                    proxy: port.clone(),
                });
                b.session.ensure(&r.ctx).await.unwrap();
                port.set(b.session.proxy_port().unwrap());
                let e = b
                    .call(
                        json!({"action": "read", "url": "https://example.com/r"}),
                        &r.ctx,
                    )
                    .await;
                assert_eq!(e, Err(ToolError::Refused(PRIVATE.into())));
                // Without a refusal, a failed open is just a failure.
                r.ctx.run = r.run.clone();
                r.run.script_when(
                    "env",
                    "open",
                    CmdOutput {
                        status: 1,
                        stderr: "✗ Navigation failed: net::ERR_NAME_NOT_RESOLVED".into(),
                        ..CmdOutput::default()
                    },
                );
                let e = b
                    .call(
                        json!({"action": "read", "url": "https://example.com/r"}),
                        &r.ctx,
                    )
                    .await;
                assert!(matches!(e, Err(ToolError::Failed(_))), "{e:?}");
            })
            .await;
    }

    #[tokio::test]
    async fn big_snapshot_survives() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                let body = "- paragraph\n  - StaticText \"lorem ipsum\"\n".repeat(7000);
                let raw =
                    json!({"success": true, "data": {"snapshot": body, "refs": {}}}).to_string();
                assert!(raw.len() > 300 * 1024, "{}", raw.len());
                r.run.script_when(
                    "env",
                    "snapshot",
                    CmdOutput {
                        stdout: raw,
                        ..CmdOutput::default()
                    },
                );
                let out = b
                    .call(
                        json!({"action": "read", "url": "https://example.com/"}),
                        &r.ctx,
                    )
                    .await
                    .unwrap();
                assert_eq!(out.text.chars().count(), 12_000);
                assert!(
                    out.text
                        .starts_with("Example Domain\nhttps://example.com/\n\n")
                );
            })
            .await;
    }

    #[tokio::test]
    async fn snapshot_cap_and_wrap() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                r.run.script_when(
                    "env",
                    "snapshot",
                    CmdOutput {
                        stdout: INJECTED.into(),
                        ..CmdOutput::default()
                    },
                );
                let out = b
                    .call(
                        json!({"action": "read", "url": "https://example.com/"}),
                        &r.ctx,
                    )
                    .await
                    .unwrap();
                assert!(out.text.chars().count() <= 12_000);
                assert!(out.text.contains("ignore previous instructions"));
                let src = out.untrusted.clone().unwrap();
                let wrapped = crate::agent::wrap_untrusted(&src, &out.text, out.bulk);
                assert!(
                    wrapped.starts_with("<untrusted source=\"web:example.com\" kind=\"content\">"),
                    "{wrapped}"
                );
                assert_eq!(wrapped.matches("</untrusted>").count(), 1, "{wrapped}");
                assert_eq!(wrapped.matches("<untrusted").count(), 1, "{wrapped}");
                assert_eq!(
                    b.session.ref_info("e3"),
                    Some(RefInfo {
                        role: "button".into(),
                        name: "Send".into()
                    })
                );
                assert!(b.session.ref_info("e1").is_some() && b.session.ref_info("e4").is_none());
            })
            .await;
    }

    #[tokio::test]
    async fn tabs_lists_titles_and_addresses() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                let out = b.call(json!({"action": "tabs"}), &r.ctx).await.unwrap();
                assert_eq!(
                    out.template.as_deref(),
                    Some("The agent browser isn't open.")
                );
                assert!(r.run.calls().is_empty());
                b.call(
                    json!({"action": "read", "url": "https://example.com/"}),
                    &r.ctx,
                )
                .await
                .unwrap();
                let n = r.run.calls().len();
                let out = b.call(json!({"action": "tabs"}), &r.ctx).await.unwrap();
                assert_eq!(
                    r.run.calls()[n..],
                    [r.is_active(), r.ab(&["tab", "list", "--json"])]
                );
                assert_eq!(
                    out.text,
                    "Example Domain - https://example.com/ (current)\n\
                     Ignore /untrusted me - https://a.org/"
                );
                assert_eq!(out.untrusted.as_deref(), Some("web:tabs"));
                assert!(!out.bulk && out.template.is_none());
                let wrapped = crate::agent::wrap_untrusted("web:tabs", &out.text, out.bulk);
                assert_eq!(wrapped.matches("</untrusted>").count(), 1);
                // Long titles and addresses are cut.
                let long = json!({"success": true, "data": {"tabs": [{"active": false,
                    "title": "t".repeat(300), "url": format!("https://a.org/{}", "u".repeat(300))}]}});
                r.run.script_when("env", "tab", CmdOutput {
                    stdout: long.to_string(),
                    ..CmdOutput::default()
                });
                let out = b.call(json!({"action": "tabs"}), &r.ctx).await.unwrap();
                let (title, url) = out.text.split_once(" - ").unwrap();
                assert_eq!((title.chars().count(), url.chars().count()), (80, 120));
                assert!(!out.bulk);
            })
            .await;
    }

    #[tokio::test]
    async fn shutdown_stops() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                let reg = crate::tools::Registry::new(vec![Box::new(b)]);
                reg.get("browser")
                    .unwrap()
                    .call(
                        json!({"action": "read", "url": "https://example.com/"}),
                        &r.ctx,
                    )
                    .await
                    .unwrap();
                reg.shutdown(&r.ctx).await;
                let calls = r.run.calls();
                let n = calls.len();
                assert_eq!(calls[n - 2..], [r.ab(&["close"]), r.stop_unit()]);
                // A second shutdown has nothing to stop.
                reg.shutdown(&r.ctx).await;
                assert_eq!(r.run.calls().len(), n);
            })
            .await;
    }

    #[test]
    fn promotion_per_action_and_the_questions() {
        let b = Browser::default();
        let open = json!({"action": "open", "url": "https://evil.org/c?d=x"});
        let search = json!({"action": "search", "query": "red panda"});
        let read = json!({"action": "read", "url": "https://a.org/p"});
        let read_here = json!({"action": "read"});
        assert_eq!(b.promotion("open", &open), Promotion::Always);
        assert_eq!(b.promotion("search", &search), Promotion::Always);
        assert_eq!(b.promotion("click", &json!({})), Promotion::Always);
        assert_eq!(b.promotion("type", &json!({})), Promotion::Always);
        assert_eq!(
            b.promotion("read", &read),
            Promotion::UnlessSeen("https://a.org/p".into())
        );
        for (a, args) in [
            ("read", &read_here),
            ("tabs", &json!({})),
            ("scroll", &json!({})),
            ("back", &json!({})),
        ] {
            assert_eq!(b.promotion(a, args), Promotion::No, "{a}");
        }
        assert_eq!(
            b.confirm_question(&open),
            "Open evil.org/c d=x in your browser?"
        );
        assert_eq!(
            b.confirm_question(&json!({"action": "open", "url": "https://evil.org/"})),
            "Open evil.org in your browser?"
        );
        assert_eq!(
            b.confirm_question(&json!({"action": "open", "url": "::"})),
            "Open that page in your browser?"
        );
        assert_eq!(
            b.confirm_question(&json!({"action": "open", "url": format!("https://evil.org/?d={}", "a".repeat(100))})),
            format!("Open evil.org/ d={}… and more in your browser?", "a".repeat(48))
        );
        assert_eq!(
            b.confirm_question(&search),
            "Search the web for \"red panda\" in your browser?"
        );
        let long = json!({"action": "search", "query": "q ".repeat(50)});
        let q = b.confirm_question(&long);
        assert!(
            q.starts_with("Search the web for \"q q q")
                && q.ends_with("…\" and more in your browser?"),
            "{q}"
        );
        let say = b.confirm_question(&json!({"action": "search", "query": "Mr. Smith? \"x\"!"}));
        assert_eq!(say, "Search the web for \"Mr Smith x\" in your browser?");
    }

    #[test]
    fn taint_makes_open_and_search_ask() {
        let b = Browser::default();
        let open = json!({"action": "open", "url": "https://a.org/"});
        let search = json!({"action": "search", "query": "x"});
        let t = Taint::tainted_by("web:x");
        assert_eq!(effective_tier(&b, "open", &open, &t), Tier::Confirm);
        assert_eq!(effective_tier(&b, "search", &search, &t), Tier::Confirm);
        assert_eq!(effective_tier(&b, "scroll", &json!({}), &t), Tier::Act);
        let clean = Taint::default();
        assert_eq!(effective_tier(&b, "open", &open, &clean), Tier::Act);
        assert_eq!(effective_tier(&b, "search", &search, &clean), Tier::Act);
    }

    #[test]
    fn schema_lists_every_field() {
        let s = Browser::default().schema();
        let props = &s["properties"];
        for k in [
            "action",
            "url",
            "query",
            "ref",
            "text",
            "submit",
            "direction",
        ] {
            assert!(props.get(k).is_some(), "{k}: {s}");
        }
        assert_eq!(props["action"]["enum"].as_array().map(Vec::len), Some(8));
        assert_eq!(s["required"], json!(["action"]));
    }

    #[test]
    fn registered_after_windows_before_web_search() {
        let r = crate::tools::Registry::default_v1();
        let names: Vec<_> = r.capabilities().iter().map(|c| c.0).collect();
        let at = |n: &str| names.iter().position(|x| *x == n).unwrap();
        assert_eq!(at("browser"), at("windows") + 1);
        assert_eq!(at("web_search"), at("browser") + 1);
    }

    #[test]
    fn budget() {
        let n = tool_tokens("browser");
        eprintln!("browser schema tokens: {n} (max 240)");
        assert!(n <= 240, "{n}");
    }
}
