//! `browser` tool: `open` and `search` hand a page to the user's everyday browser through
//! `xdg-open`; `read`, `tabs`, `click`, `type`, `scroll` and `back` drive the agent profile, a
//! headless Brave behind monod's filtering proxy.

mod proxy;
mod session;

pub use session::stop_leftover;

use std::cell::{Cell, RefCell};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use self::session::Session;
use super::detach::spawn_detached;
use super::web_fetch::spoken_url;
use super::{
    PrepFuture, RESOLVED, Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema,
    strip_resolved,
};
use crate::net::check_url;
use crate::safety::{Promotion, web_url};
use crate::text::{phrase, quoted, single_line};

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
/// What `back` says when it reaches the blank start page.
const BLANK: &str = "Went back to an empty page.";
/// Longest result of a page action: what history keeps of a tool result (spec §8).
const ACT_MAX: usize = 1_500;
/// Longest address line in a page result.
const URL_MAX: usize = 200;
/// How far one `scroll` goes, in pixels.
const SCROLL_PX: &str = "600";
/// Most digits in a ref (`e12345`).
const REF_DIGITS: usize = 5;
/// Roles whose click may submit something.
const SUBMIT_ROLES: [&str; 2] = ["button", "menuitem"];
/// Words (whole, any case) that make a button's click ask first: it may send, pay, sign in,
/// delete, book or register. Phrases match as consecutive words.
const SUBMIT_WORDS: [&str; 28] = [
    "submit",
    "send",
    "buy",
    "order",
    "pay",
    "checkout",
    "check out",
    "purchase",
    "subscribe",
    "unsubscribe",
    "sign up",
    "sign in",
    "sign out",
    "log in",
    "post",
    "publish",
    "delete",
    "remove",
    "confirm",
    "place",
    "donate",
    "transfer",
    "book",
    "reserve",
    "register",
    "signup",
    "signin",
    "login",
];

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Direction {
    Up,
    Down,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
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
    /// Whether `last_opened` is newer than the agent page: set by `open`/`search`, cleared
    /// once `read` has loaded a page.
    opened_unread: Cell<bool>,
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

/// What `prepare` resolved, stored under [`RESOLVED`]: the page's host, and the element's
/// role and name when the last snapshot knows the ref (all three are page text).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Target {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    host: String,
}

impl Target {
    /// The element's role and name, when the ref was in the last snapshot.
    fn element(&self) -> Option<(&str, &str)> {
        Some((self.role.as_deref()?, self.name.as_deref()?))
    }
}

fn resolved(args: &Value) -> Option<Target> {
    serde_json::from_value(args.get(RESOLVED)?.clone()).ok()
}

/// `e5` from `e5` or `@e5`: `^@?e[0-9]{1,5}$`, so it can never be an option or a selector.
fn element_ref(r: Option<&str>) -> Result<String, ToolError> {
    let r = r.ok_or_else(|| ToolError::BadArgs("which element? (`ref`, like e5)".into()))?;
    match r.strip_prefix('@').unwrap_or(r).strip_prefix('e') {
        Some(d) if (1..=REF_DIGITS).contains(&d.len()) && d.bytes().all(|b| b.is_ascii_digit()) => {
            Ok(format!("e{d}"))
        }
        _ => Err(ToolError::BadArgs("`ref` must look like e5".into())),
    }
}

/// Whether `name` holds one of [`SUBMIT_WORDS`] as whole words.
fn submits(name: &str) -> bool {
    let lower = name.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    SUBMIT_WORDS.iter().any(|p| {
        let p: Vec<&str> = p.split(' ').collect();
        words.windows(p.len()).any(|w| w == p.as_slice())
    })
}

/// A page-controlled name for a label: one line, no sentence marks.
fn label_name(name: &str) -> String {
    phrase(&single_line(name, TITLE_MAX), LABEL_MAX).0
}

/// The host for a question, or "the page".
fn spoken_host(host: &str) -> String {
    match phrase(host, QUOTE_MAX).0 {
        h if h.is_empty() => "the page".into(),
        h => h,
    }
}

/// `title`, `url` (at most [`URL_MAX`] characters, so the snapshot keeps its room) and
/// `snapshot`, cut at `max` characters.
fn page_text(title: &str, here: &Url, snapshot: &str, max: usize) -> String {
    let url: String = here.as_str().chars().take(URL_MAX).collect();
    let text = format!("{}\n{url}\n\n{snapshot}", single_line(title, TITLE_MAX));
    text.chars().take(max).collect()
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
            opened_unread: Cell::new(false),
            session,
        }
    }

    /// `read`: `url`, else the page last opened in the everyday browser when that is newer
    /// than the agent page, else the agent page that is open, else the page last opened. A
    /// named page's host must resolve to public addresses before anything
    /// starts; the page the browser ends on is checked again ([`Session::guard_url`]).
    async fn read(&self, ctx: &ToolCtx, url: Option<String>) -> Result<ToolOutput, ToolError> {
        let target = match url {
            Some(u) => Some(web_url(&u)?),
            None if self.session.has_page() && !self.opened_unread.get() => None,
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
            self.opened_unread.set(false);
        }
        let Some(here) = self.session.guard_url(ctx).await? else {
            return Err(ToolError::Failed("no page loaded".into()));
        };
        let snapshot = self.session.snapshot(ctx).await?;
        let title = self
            .session
            .ab(ctx, &["get", "title"], session::AB_TIMEOUT)
            .await?;
        let host = here.host_str().unwrap_or_default();
        Ok(ToolOutput::bulk_from(
            format!("web:{host}"),
            page_text(&title, &here, &snapshot, READ_MAX),
        ))
    }

    /// After a page action: the page it ended on, re-read (its refs replace the old ones),
    /// as title, address and the interactive elements, cut at [`ACT_MAX`].
    async fn settled(&self, ctx: &ToolCtx, here: Option<Url>) -> Result<ToolOutput, ToolError> {
        let Some(here) = here else {
            return Err(ToolError::Failed("no page loaded".into()));
        };
        let snapshot = self.session.snapshot_interactive(ctx).await?;
        let title = self
            .session
            .ab(ctx, &["get", "title"], session::AB_TIMEOUT)
            .await?;
        let host = here.host_str().unwrap_or_default();
        Ok(ToolOutput::bulk_from(
            format!("web:{host}"),
            page_text(&title, &here, &snapshot, ACT_MAX),
        ))
    }

    /// Whether there is a page to act on, with the session ensured.
    async fn page_session(&self, ctx: &ToolCtx) -> Result<bool, ToolError> {
        if !self.session.has_page() {
            return Ok(false);
        }
        self.session.ensure(ctx).await?;
        Ok(true)
    }

    /// Refuses when the page is on another host than the question named, or the ref no
    /// longer names the element it named: the page changed between `prepare` and the answer.
    fn same_target(&self, r: &str, target: Option<&Target>) -> Result<(), ToolError> {
        let Some(t) = target else {
            return Ok(());
        };
        let changed = || Err(ToolError::Failed("the page changed; read it again".into()));
        if self.session.page_host().unwrap_or_default() != t.host {
            return changed();
        }
        match (t.element(), self.session.ref_info(r)) {
            (None, _) => Ok(()),
            (Some((role, name)), Some(i)) if i.role == role && i.name == name => Ok(()),
            _ => changed(),
        }
    }

    /// `click`: `click @eN`, then the page it ended on.
    async fn click(
        &self,
        ctx: &ToolCtx,
        element: Option<&str>,
        target: Option<&Target>,
    ) -> Result<ToolOutput, ToolError> {
        let r = element_ref(element)?;
        if !self.page_session(ctx).await? {
            return Ok(spoken(NOT_OPEN.into()));
        }
        self.same_target(&r, target)?;
        let here = self.session.act(ctx, &["click", &format!("@{r}")]).await?;
        self.settled(ctx, here).await
    }

    /// `type`: `fill @eN -- <text>` (the text after `--` is never an option), then `press
    /// Enter` when it submits, then the page it ended on.
    async fn type_text(
        &self,
        ctx: &ToolCtx,
        a: &Args,
        target: Option<&Target>,
    ) -> Result<ToolOutput, ToolError> {
        let r = element_ref(a.element.as_deref())?;
        let text = a
            .text
            .as_deref()
            .filter(|t| !t.trim().is_empty())
            .ok_or_else(|| ToolError::BadArgs("what should I type? (`text`)".into()))?;
        if text
            .chars()
            .any(|c| c.is_control() && c != '\n' && c != '\t')
        {
            return Err(ToolError::BadArgs("`text` has control characters".into()));
        }
        if !self.page_session(ctx).await? {
            return Ok(spoken(NOT_OPEN.into()));
        }
        self.same_target(&r, target)?;
        let before = self.session.page_url();
        // Page script may navigate on input: the fill is guarded like any action, and a
        // fill that moved the page is not submitted.
        let fill = ["fill", &format!("@{r}"), "--", text];
        let here = self.session.act(ctx, &fill).await?;
        if a.submit != Some(true) || here.is_none() || here != before {
            return self.settled(ctx, here).await;
        }
        let here = self.session.act(ctx, &["press", "Enter"]).await?;
        self.settled(ctx, here).await
    }

    /// `scroll`: 600 px up or down (the default).
    async fn scroll(&self, ctx: &ToolCtx, dir: Option<Direction>) -> Result<ToolOutput, ToolError> {
        if !self.page_session(ctx).await? {
            return Ok(spoken(NOT_OPEN.into()));
        }
        let dir = match dir {
            Some(Direction::Up) => "up",
            Some(Direction::Down) | None => "down",
        };
        let here = self.session.act(ctx, &["scroll", dir, SCROLL_PX]).await?;
        self.settled(ctx, here).await
    }

    /// `back`: one page back; the blank start page is said, not read.
    async fn back(&self, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        if !self.page_session(ctx).await? {
            return Ok(spoken(NOT_OPEN.into()));
        }
        match self.session.act(ctx, &["back"]).await? {
            None => Ok(spoken(BLANK.into())),
            here => self.settled(ctx, here).await,
        }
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
        let generation = self.session.generation();
        spawn_detached(ctx, None, "open", &["xdg-open".into(), url.to_string()]).await?;
        // A conversation that ended meanwhile leaves the next one nothing to read.
        if self.session.generation() == generation {
            *self.last_opened.borrow_mut() = Some(url.clone());
            self.opened_unread.set(true);
        }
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
        "open/search: show a site or search in the user's browser, only when asked to open, go to or show it; nothing comes back (use web_fetch to read or summarise). read: load a page in a hidden browser, by url or the page last opened, with no open first. click/type: act on its elements by ref (type needs no click)."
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

    // A click asks when its ref is unknown or it looks like a submit (Rulings 3).
    fn tier_for(&self, action: &str, args: &Value) -> Option<Tier> {
        if action != "click" {
            return self.tier(action);
        }
        let submit = |role: &str, name: &str| {
            SUBMIT_ROLES.iter().any(|r| role.eq_ignore_ascii_case(r)) && submits(name)
        };
        Some(match resolved(args).as_ref().and_then(Target::element) {
            Some((role, name)) if !submit(role, name) => Tier::Act,
            _ => Tier::Confirm,
        })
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
            Some("click") => match resolved(args)
                .as_ref()
                .and_then(Target::element)
                .map(|(_, name)| label_name(name))
            {
                Some(n) if !n.is_empty() => format!("Clicking {n}"),
                _ => "Clicking".into(),
            },
            Some("type") => "Typing".into(),
            Some("scroll") => "Scrolling".into(),
            Some("back") => "Going back".into(),
            Some("tabs") => "Checking the tabs".into(),
            _ => "Using the browser".into(),
        }
    }

    // The address without its scheme, the query and the typed text, each cut at 60
    // characters with "and more": they are where a tainted model would put stolen text.
    // Element names and hosts are page text and pass through `phrase` too.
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
            (Some("click"), _) => {
                let t = resolved(args);
                let host = spoken_host(t.as_ref().map_or("", |t| &t.host));
                match t.as_ref().and_then(Target::element) {
                    Some((_, name)) => {
                        let what = quoted(name, QUOTE_MAX).unwrap_or_else(|| "that".into());
                        format!("Click {what} on {host}?")
                    }
                    None => format!("Click an element I haven't seen on {host}?"),
                }
            }
            (Some("type"), _) => {
                let text = quoted(str_arg(args, "text").unwrap_or_default(), QUOTE_MAX)
                    .unwrap_or_else(|| "that".into());
                let and_submit = if args.get("submit") == Some(&Value::Bool(true)) {
                    " and submit"
                } else {
                    ""
                };
                let t = resolved(args);
                let host = t.as_ref().map(|t| spoken_host(&t.host));
                let into = match (t.as_ref().and_then(Target::element), host) {
                    (Some((_, name)), Some(host)) => {
                        let field = quoted(name, QUOTE_MAX).unwrap_or_else(|| "a field".into());
                        format!("{field} on {host}")
                    }
                    (None, Some(host)) => format!("a field I haven't seen on {host}"),
                    (_, None) => "the page".into(),
                };
                format!("Type {text} into {into}{and_submit}?")
            }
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

    // `click` and `type` look their ref up in the last snapshot. An unknown ref resolves to
    // the page's host only, which makes the call ask; with no page nothing is resolved.
    fn prepare<'a>(&'a self, mut args: Value, _ctx: &'a ToolCtx) -> PrepFuture<'a> {
        Box::pin(async move {
            strip_resolved(&mut args);
            if !matches!(action_of(&args), Some("click" | "type")) {
                return Ok(args);
            }
            let r = element_ref(str_arg(&args, "ref"))?;
            let info = self.session.ref_info(&r);
            let found = self.session.page_host().map(|host| Target {
                role: info.as_ref().map(|i| i.role.clone()),
                name: info.map(|i| i.name),
                host,
            });
            if let (Some(t), Some(m)) = (found, args.as_object_mut()) {
                let t = serde_json::to_value(t).map_err(|e| ToolError::Failed(e.to_string()))?;
                m.insert(RESOLVED.into(), t);
            }
            Ok(args)
        })
    }

    // The agent profile's page belongs to the conversation that read it.
    fn end_conversation(&self) {
        self.session.forget_page();
        *self.last_opened.borrow_mut() = None;
        self.opened_unread.set(false);
    }

    fn call<'a>(&'a self, mut args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let target = resolved(&args);
            strip_resolved(&mut args);
            let a: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            if a.text
                .as_ref()
                .is_some_and(|t| t.chars().count() > TEXT_MAX)
            {
                return Err(ToolError::BadArgs("`text` is over 500 characters".into()));
            }
            // Agent-profile actions run one at a time (grouped reads would race).
            let _ops = match a.action {
                Action::Open | Action::Search => None,
                _ => Some(self.session.lock().await),
            };
            match a.action {
                Action::Open => self.open(ctx, a.url).await,
                Action::Search => self.search(ctx, a.query).await,
                Action::Read => self.read(ctx, a.url).await,
                Action::Tabs => self.tabs(ctx).await,
                Action::Click => self.click(ctx, a.element.as_deref(), target.as_ref()).await,
                Action::Type => self.type_text(ctx, &a, target.as_ref()).await,
                Action::Scroll => self.scroll(ctx, a.direction).await,
                Action::Back => self.back(ctx).await,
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
    use crate::tools::{CmdOutput, CommandRunner, FakeRunner, RESOLVED, test_ctx, tool_tokens};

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

    const HEAD: [&str; 9] = [
        "systemd-run",
        "--user",
        "--collect",
        "--quiet",
        "--expand-environment=no",
        "-p",
        "Type=exec",
        "--description=mono open",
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
        // With no agent session, the page actions say so and run nothing.
        for a in ["click", "type", "scroll", "back"] {
            let out = b
                .call(
                    json!({"action": a, "ref": "@e5", "text": "x", "submit": true,
                        "direction": "down"}),
                    &ctx,
                )
                .await
                .unwrap();
            assert_eq!(out.template.as_deref(), Some(NOT_OPEN), "{a}");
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
        assert_eq!(
            b.label(&json!({"action": "click", "ref": "e1"})),
            "Clicking"
        );
        assert_eq!(b.label(&json!({"action": "type"})), "Typing");
        assert_eq!(b.label(&json!({"action": "scroll"})), "Scrolling");
        assert_eq!(b.label(&json!({"action": "back"})), "Going back");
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
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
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
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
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
    async fn a_newer_open_wins_over_the_agent_page() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                for (url, full) in [
                    ("a.org/one", "https://a.org/one"),
                    ("example.com/two", "https://example.com/two"),
                ] {
                    b.call(json!({"action": "open", "url": url}), &r.ctx)
                        .await
                        .unwrap();
                    let n = r.run.calls().len();
                    b.call(json!({"action": "read"}), &r.ctx).await.unwrap();
                    assert!(
                        r.run.calls()[n..].contains(&r.ab(&["open", full])),
                        "{url}: {:?}",
                        &r.run.calls()[n..]
                    );
                }
                // Read again with no newer open: the agent page as it stands, no navigation.
                let n = r.run.calls().len();
                b.call(json!({"action": "read"}), &r.ctx).await.unwrap();
                assert!(
                    !r.run.calls()[n..]
                        .iter()
                        .any(|c| c.contains(&"open".to_owned()))
                );
            })
            .await;
    }

    #[tokio::test]
    async fn concurrent_reads_start_one_unit() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                r.run.yield_each_call();
                let read = |u: &'static str| b.call(json!({"action": "read", "url": u}), &r.ctx);
                let (x, y) = tokio::join!(read("example.com"), read("a.org/x"));
                assert!(x.is_ok() && y.is_ok(), "{x:?} {y:?}");
                let calls = r.run.calls();
                let starts = calls.iter().filter(|c| c[0] == "systemd-run").count();
                assert_eq!(starts, 1, "{calls:?}");
                assert!(!calls.contains(&r.stop_unit()), "{calls:?}");
                // One read's agent-browser calls run before the other's begin.
                let opens: Vec<usize> = calls
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| {
                        c.ends_with(&["open".to_owned(), "https://a.org/x".to_owned()])
                            || c.ends_with(&["open".to_owned(), "https://example.com/".to_owned()])
                    })
                    .map(|(i, _)| i)
                    .collect();
                assert_eq!(opens.len(), 2, "{calls:?}");
                let titles = calls
                    .iter()
                    .position(|c| c.ends_with(&["get".to_owned(), "title".to_owned()]))
                    .unwrap();
                assert!(titles < opens[1], "{calls:?}");
            })
            .await;
    }

    #[tokio::test]
    async fn end_forgets_the_page_and_its_refs() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                b.call(json!({"action": "open", "url": "a.org/one"}), &r.ctx)
                    .await
                    .unwrap();
                b.call(json!({"action": "read", "url": "example.com"}), &r.ctx)
                    .await
                    .unwrap();
                assert!(b.session.ref_info("e1").is_some());
                b.end_conversation();
                assert!(b.session.ref_info("e1").is_none() && !b.session.has_page());
                // The next conversation can't read or act on the old page.
                let n = r.run.calls().len();
                assert_eq!(
                    b.call(json!({"action": "read"}), &r.ctx).await,
                    Err(ToolError::BadArgs("which page?".into()))
                );
                for act in [
                    json!({"action": "click", "ref": "e1"}),
                    json!({"action": "scroll"}),
                    json!({"action": "back"}),
                ] {
                    let o = b.call(act.clone(), &r.ctx).await.unwrap();
                    assert_eq!(o.text, NOT_OPEN, "{act}");
                }
                assert!(
                    !r.run.calls()[n..].iter().any(|c| c[0] == "env"),
                    "{:?}",
                    &r.run.calls()[n..]
                );
                // The session itself stays up for the next read.
                assert!(b.session.is_open());
            })
            .await;
    }

    #[tokio::test]
    async fn an_action_finishing_after_end_leaves_no_page() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = agent();
                r.run.yield_each_call();
                let calls_at_end = std::cell::Cell::new(0);
                let end_after = |n: usize| {
                    let (b, r, at) = (&b, &r, &calls_at_end);
                    async move {
                        for _ in 0..n {
                            tokio::task::yield_now().await;
                        }
                        b.end_conversation();
                        at.set(r.run.calls().len());
                    }
                };
                let read = b.call(json!({"action": "read", "url": "example.com"}), &r.ctx);
                let (out, ()) = tokio::join!(read, end_after(4));
                out.unwrap();
                // The read went on past `end`, through its snapshot, and recorded nothing.
                let after = &r.run.calls()[calls_at_end.get()..];
                assert!(
                    after.iter().any(|c| c.contains(&"snapshot".to_owned())),
                    "{after:?}"
                );
                assert!(!b.session.has_page() && b.session.ref_info("e1").is_none());
                assert!(b.session.page_url().is_none());
                // An open that finishes after `end` leaves nothing to read.
                let open = b.call(json!({"action": "open", "url": "a.org/one"}), &r.ctx);
                let (out, ()) = tokio::join!(open, end_after(0));
                out.unwrap();
                assert!(b.last_opened.borrow().is_none() && !b.opened_unread.get());
                assert_eq!(
                    b.call(json!({"action": "read"}), &r.ctx).await,
                    Err(ToolError::BadArgs("which page?".into()))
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
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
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
        /// The command that triggers it: `open` of a web page, or another needle.
        on: &'static str,
    }

    impl CommandRunner for Redirecting {
        fn run_capped<'a>(
            &'a self,
            argv: &'a [String],
            timeout: std::time::Duration,
            cap: usize,
        ) -> crate::tools::RunFuture<'a> {
            Box::pin(async move {
                let opening = argv.iter().any(|a| a == self.on)
                    && (self.on != "open"
                        || argv.last().is_some_and(|u| u.starts_with("https://")));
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
                    on: "open",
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
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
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

    /// The tool after a `read` of `example.com` with `fixture` as its snapshot.
    async fn on_page(fixture: &str) -> (Browser, Rig) {
        let (b, r) = agent();
        r.run
            .script_when("env", "snapshot", session::testing::ok(fixture));
        b.call(
            json!({"action": "read", "url": "https://example.com/"}),
            &r.ctx,
        )
        .await
        .unwrap();
        (b, r)
    }

    /// `args` after `prepare`.
    async fn prepared(b: &Browser, r: &Rig, args: Value) -> Value {
        b.prepare(args, &r.ctx).await.unwrap()
    }

    fn act_calls(r: &Rig, act: &[&str]) -> Vec<Vec<String>> {
        vec![
            r.is_active(),
            r.ab(act),
            r.ab(&["get", "url"]),
            r.ab(&["snapshot", "-i", "-c", "--json"]),
            r.ab(&["get", "title"]),
        ]
    }

    #[tokio::test]
    async fn click_tiers_follow_the_snapshot_refs() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(session::testing::SNAPSHOT).await;
                for (element, tier) in [
                    ("e1", Tier::Act),
                    ("@e2", Tier::Act),
                    ("e3", Tier::Confirm),
                    ("e999", Tier::Confirm),
                ] {
                    let a = prepared(&b, &r, json!({"action": "click", "ref": element})).await;
                    assert_eq!(b.tier_for("click", &a), Some(tier), "{element}: {a}");
                }
                let a = prepared(&b, &r, json!({"action": "click", "ref": "e3"})).await;
                assert_eq!(
                    a[RESOLVED],
                    json!({"role": "button", "name": "Buy now", "host": "example.com"})
                );
                // An unknown ref resolves to the page's host only, whatever the arguments
                // carried.
                let a = prepared(
                    &b,
                    &r,
                    json!({"action": "click", "ref": "e999",
                        RESOLVED: {"role": "link", "name": "x", "host": "a.org"}}),
                )
                .await;
                assert_eq!(a[RESOLVED], json!({"host": "example.com"}), "{a}");
                assert_eq!(b.tier_for("click", &a), Some(Tier::Confirm));
                // With no page there is nothing to resolve.
                let fresh = Browser::default();
                let a = fresh
                    .prepare(json!({"action": "click", "ref": "e1"}), &r.ctx)
                    .await
                    .unwrap();
                assert!(a.get(RESOLVED).is_none(), "{a}");
                assert_eq!(
                    fresh.confirm_question(&a),
                    "Click an element I haven't seen on the page?"
                );
                // Typing always asks, into any field.
                for element in ["e1", "e2", "e999"] {
                    let a = prepared(
                        &b,
                        &r,
                        json!({"action": "type", "ref": element, "text": "hi"}),
                    )
                    .await;
                    assert_eq!(b.tier_for("type", &a), Some(Tier::Confirm), "{element}");
                }
                for a in ["scroll", "back"] {
                    assert_eq!(b.tier_for(a, &json!({"action": a})), Some(Tier::Act));
                }
            })
            .await;
    }

    #[test]
    fn submit_words_are_whole_words_on_buttons_and_menu_items() {
        let b = Browser::default();
        let tier = |role: &str, name: &str| {
            b.tier_for(
                "click",
                &json!({"action": "click", "ref": "e1",
                    RESOLVED: {"role": role, "name": name, "host": "a.org"}}),
            )
            .unwrap()
        };
        for name in [
            "Submit",
            "SEND",
            "Buy now",
            "Place order",
            "Pay $5",
            "Checkout",
            "Purchase",
            "Subscribe",
            "Sign up",
            "sign-in",
            "Log in",
            "Post",
            "Publish",
            "Delete account",
            "Remove",
            "Confirm",
            "Donate",
            "Transfer",
            "Book a table",
            "Reserve",
            "Check out",
            "Sign out",
            "Register",
            "Unsubscribe",
        ] {
            assert_eq!(tier("button", name), Tier::Confirm, "{name}");
        }
        assert_eq!(tier("menuitem", "Remove item"), Tier::Confirm);
        for name in [
            "Add to cart",
            "Posters",
            "Repost",
            "Sender info",
            "Bookmarks",
            "Check availability",
            "Sign",
            "Out of stock",
            "Next",
            "",
        ] {
            assert_eq!(tier("button", name), Tier::Act, "{name}");
        }
        // Only buttons and menu items submit.
        assert_eq!(tier("link", "Buy now"), Tier::Act);
        assert_eq!(tier("textbox", "Send"), Tier::Act);
    }

    #[tokio::test]
    async fn bad_refs_are_bad_args() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(session::testing::SNAPSHOT).await;
                let n = r.run.calls().len();
                for bad in [
                    "e1; rm", "e", "e123456", "x1", "@@e1", "e1 ", " e1", "-e1", "e-1", "e١",
                ] {
                    for a in ["click", "type"] {
                        let args = json!({"action": a, "ref": bad, "text": "x"});
                        let prep = b.prepare(args.clone(), &r.ctx).await;
                        assert!(
                            matches!(prep, Err(ToolError::BadArgs(_))),
                            "{a} {bad:?}: {prep:?}"
                        );
                        let called = b.call(args, &r.ctx).await;
                        assert!(
                            matches!(called, Err(ToolError::BadArgs(_))),
                            "{a} {bad:?}: {called:?}"
                        );
                    }
                }
                for a in ["click", "type"] {
                    let called = b.call(json!({"action": a, "text": "x"}), &r.ctx).await;
                    assert!(
                        matches!(called, Err(ToolError::BadArgs(_))),
                        "{a}: {called:?}"
                    );
                }
                let called = b.call(json!({"action": "type", "ref": "e2"}), &r.ctx).await;
                assert!(matches!(called, Err(ToolError::BadArgs(_))), "{called:?}");
                let called = b
                    .call(
                        json!({"action": "type", "ref": "e2", "text": "a\u{0}b"}),
                        &r.ctx,
                    )
                    .await;
                assert!(matches!(called, Err(ToolError::BadArgs(_))), "{called:?}");
                assert_eq!(r.run.calls().len(), n);
            })
            .await;
    }

    #[tokio::test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    async fn click_runs_then_resnapshots() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(session::testing::SNAPSHOT).await;
                let n = r.run.calls().len();
                let a = prepared(&b, &r, json!({"action": "click", "ref": "e1"})).await;
                assert_eq!(b.label(&a), "Clicking Learn more");
                let out = b.call(a, &r.ctx).await.unwrap();
                assert_eq!(r.run.calls()[n..], act_calls(&r, &["click", "@e1"]));
                assert_eq!(out.untrusted.as_deref(), Some("web:example.com"));
                assert!(out.bulk && out.template.is_none());
                assert!(
                    out.text
                        .starts_with("Example Domain\nhttps://example.com/\n\n- paragraph\n"),
                    "{}",
                    out.text
                );
                // The new page's refs replace the old ones.
                r.run
                    .script_when("env", "snapshot", session::testing::ok(INJECTED));
                let a = prepared(&b, &r, json!({"action": "click", "ref": "@e2"})).await;
                b.call(a, &r.ctx).await.unwrap();
                assert_eq!(b.session.ref_info("e3").unwrap().name, "Send");
                // A big page is cut to what history keeps.
                let body = "- button \"lorem ipsum\"\n".repeat(500);
                let raw =
                    json!({"success": true, "data": {"snapshot": body, "refs": {}}}).to_string();
                r.run
                    .script_when("env", "snapshot", session::testing::ok(&raw));
                let out = b
                    .call(json!({"action": "scroll", "direction": "down"}), &r.ctx)
                    .await
                    .unwrap();
                assert_eq!(out.text.chars().count(), 1_500);
            })
            .await;
    }

    #[tokio::test]
    async fn a_page_that_changed_since_the_question_is_not_clicked() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(INJECTED).await;
                let a = prepared(&b, &r, json!({"action": "click", "ref": "e3"})).await;
                assert_eq!(b.confirm_question(&a), "Click \"Send\" on example.com?");
                // The page changed under the same ref before the answer came.
                r.run.script_when(
                    "env",
                    "snapshot",
                    session::testing::ok(session::testing::SNAPSHOT),
                );
                b.session.snapshot(&r.ctx).await.unwrap();
                let n = r.run.calls().len();
                let err = b.call(a, &r.ctx).await;
                assert!(matches!(err, Err(ToolError::Failed(_))), "{err:?}");
                assert!(
                    !r.run.calls()[n..]
                        .iter()
                        .any(|c| c.contains(&"click".to_owned())),
                    "{:?}",
                    r.run.calls()
                );
            })
            .await;
    }

    #[tokio::test]
    async fn a_ref_now_on_another_site_is_not_clicked() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(INJECTED).await;
                let known = prepared(&b, &r, json!({"action": "click", "ref": "e3"})).await;
                let unknown = prepared(&b, &r, json!({"action": "click", "ref": "e9"})).await;
                // Same refs, same names, another origin.
                r.run
                    .script_when("env", "url", session::testing::ok("https://a.org/\n"));
                b.session.guard_url(&r.ctx).await.unwrap();
                b.session.snapshot(&r.ctx).await.unwrap();
                assert_eq!(b.session.ref_info("e3").unwrap().name, "Send");
                let n = r.run.calls().len();
                for a in [known, unknown] {
                    let err = b.call(a, &r.ctx).await;
                    assert!(matches!(err, Err(ToolError::Failed(_))), "{err:?}");
                }
                assert!(
                    !r.run.calls()[n..]
                        .iter()
                        .any(|c| c.contains(&"click".to_owned())),
                    "{:?}",
                    r.run.calls()
                );
            })
            .await;
    }

    #[tokio::test]
    async fn the_address_line_is_capped() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(session::testing::SNAPSHOT).await;
                let long = format!("https://example.com/{}", "a".repeat(400));
                r.run
                    .script_when("env", "url", session::testing::ok(&format!("{long}\n")));
                let out = b.call(json!({"action": "scroll"}), &r.ctx).await.unwrap();
                let lines: Vec<&str> = out.text.lines().collect();
                assert_eq!(lines[1].chars().count(), 200, "{}", lines[1]);
                assert!(long.starts_with(lines[1]));
                assert_eq!(lines[3], "- paragraph", "{}", out.text);
            })
            .await;
    }

    #[tokio::test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    async fn click_lands_on_private_page_refused() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(session::testing::SNAPSHOT).await;
                r.run.script_when(
                    "env",
                    "url",
                    session::testing::ok("http://127.0.0.1:8317/v1\n"),
                );
                let a = prepared(&b, &r, json!({"action": "click", "ref": "e1"})).await;
                let err = b.call(a, &r.ctx).await;
                assert_eq!(err, Err(ToolError::Refused(PRIVATE.into())));
                let calls = r.run.calls();
                let n = calls.len();
                assert_eq!(
                    calls[n - 3..],
                    [
                        r.ab(&["click", "@e1"]),
                        r.ab(&["get", "url"]),
                        r.ab(&["open", "about:blank"]),
                    ]
                );
                assert!(!calls.contains(&r.ab(&["snapshot", "-i", "-c", "--json"])));
                // No ref of the refused page survives.
                assert!(b.session.ref_info("e1").is_none());
                assert!(!b.session.has_page());
            })
            .await;
    }

    #[tokio::test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    async fn back_lands_on_private_page_refused() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(session::testing::SNAPSHOT).await;
                r.run
                    .script_when("env", "url", session::testing::ok("http://[::1]:8095/\n"));
                let e = b.call(json!({"action": "back"}), &r.ctx).await;
                assert_eq!(e, Err(ToolError::Refused(PRIVATE.into())));
                let calls = r.run.calls();
                let n = calls.len();
                assert_eq!(
                    calls[n - 3..],
                    [
                        r.ab(&["back"]),
                        r.ab(&["get", "url"]),
                        r.ab(&["open", "about:blank"]),
                    ]
                );
            })
            .await;
    }

    #[tokio::test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    async fn type_fills_then_presses_enter_on_submit() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(INJECTED).await;
                let n = r.run.calls().len();
                let a = prepared(
                    &b,
                    &r,
                    json!({"action": "type", "ref": "e2", "text": "red panda", "submit": true}),
                )
                .await;
                let out = b.call(a, &r.ctx).await.unwrap();
                let mut want = vec![
                    r.is_active(),
                    r.ab(&["fill", "@e2", "--", "red panda"]),
                    r.ab(&["get", "url"]),
                ];
                want.extend(act_calls(&r, &["press", "Enter"])[1..].to_vec());
                assert_eq!(r.run.calls()[n..], want);
                assert!(out.bulk);
                assert_eq!(out.untrusted.as_deref(), Some("web:example.com"));
                // Without submit, no Enter; text that looks like an option stays text.
                r.run
                    .script_when("env", "snapshot", session::testing::ok(INJECTED));
                let n = r.run.calls().len();
                let a = prepared(
                    &b,
                    &r,
                    json!({"action": "type", "ref": "e2", "text": "--json -x", "submit": false}),
                )
                .await;
                b.call(a, &r.ctx).await.unwrap();
                assert_eq!(
                    r.run.calls()[n..],
                    act_calls(&r, &["fill", "@e2", "--", "--json -x"])
                );
            })
            .await;
    }

    #[tokio::test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    async fn a_fill_that_navigates_is_not_submitted() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(INJECTED).await;
                let n = r.run.calls().len();
                let a = prepared(
                    &b,
                    &r,
                    json!({"action": "type", "ref": "e2", "text": "hi", "submit": true}),
                )
                .await;
                r.run.script_when(
                    "env",
                    "url",
                    session::testing::ok("https://example.com/next\n"),
                );
                let out = b.call(a.clone(), &r.ctx).await.unwrap();
                assert_eq!(
                    r.run.calls()[n..],
                    act_calls(&r, &["fill", "@e2", "--", "hi"])
                );
                assert!(
                    out.text.contains("https://example.com/next"),
                    "{}",
                    out.text
                );
                // A fill that lands somewhere private is refused before any Enter.
                let (b, r) = on_page(INJECTED).await;
                let a = prepared(&b, &r, a).await;
                r.run.script_when(
                    "env",
                    "url",
                    session::testing::ok("http://127.0.0.1:8095/\n"),
                );
                let err = b.call(a, &r.ctx).await;
                assert_eq!(err, Err(ToolError::Refused(PRIVATE.into())));
                assert!(!r.run.calls().contains(&r.ab(&["press", "Enter"])));
            })
            .await;
    }

    #[tokio::test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    async fn scroll_and_back() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(session::testing::SNAPSHOT).await;
                let n = r.run.calls().len();
                let out = b
                    .call(json!({"action": "scroll", "direction": "up"}), &r.ctx)
                    .await
                    .unwrap();
                assert_eq!(r.run.calls()[n..], act_calls(&r, &["scroll", "up", "600"]));
                assert!(out.bulk && out.untrusted.as_deref() == Some("web:example.com"));
                let n = r.run.calls().len();
                b.call(json!({"action": "scroll"}), &r.ctx).await.unwrap();
                assert_eq!(
                    r.run.calls()[n..],
                    act_calls(&r, &["scroll", "down", "600"])
                );
                let n = r.run.calls().len();
                let out = b.call(json!({"action": "back"}), &r.ctx).await.unwrap();
                assert_eq!(r.run.calls()[n..], act_calls(&r, &["back"]));
                assert!(out.bulk);
                // Back past the first page reaches the blank start page.
                r.run
                    .script_when("env", "url", session::testing::ok("about:blank\n"));
                let out = b.call(json!({"action": "back"}), &r.ctx).await.unwrap();
                assert_eq!(out.template.as_deref(), Some(BLANK));
                assert!(!b.session.has_page());
            })
            .await;
    }

    #[tokio::test]
    async fn a_click_the_proxy_refused_is_a_refusal() {
        LocalSet::new()
            .run_until(async {
                let (b, mut r) = on_page(session::testing::SNAPSHOT).await;
                let port = Rc::new(std::cell::Cell::new(b.session.proxy_port().unwrap()));
                r.ctx.run = Rc::new(Redirecting {
                    inner: r.run.clone(),
                    proxy: port,
                    on: "click",
                });
                r.run.script_when(
                    "env",
                    "url",
                    session::testing::ok("chrome-error://chromewebdata/\n"),
                );
                let a = prepared(&b, &r, json!({"action": "click", "ref": "e1"})).await;
                let e = b.call(a, &r.ctx).await;
                assert_eq!(e, Err(ToolError::Refused(PRIVATE.into())));
            })
            .await;
    }

    #[tokio::test]
    async fn questions_name_the_field_and_host() {
        LocalSet::new()
            .run_until(async {
                let (b, r) = on_page(INJECTED).await;
                let ask = async |args: Value| {
                    let a = prepared(&b, &r, args).await;
                    (b.confirm_question(&a), b.label(&a))
                };
                assert_eq!(
                    ask(json!({"action": "type", "ref": "e2", "text": "hello", "submit": true}))
                        .await,
                    (
                        "Type \"hello\" into \"Email\" on example.com and submit?".into(),
                        "Typing".into()
                    )
                );
                assert_eq!(
                    ask(json!({"action": "type", "ref": "e2", "text": "hello"}))
                        .await
                        .0,
                    "Type \"hello\" into \"Email\" on example.com?"
                );
                let (q, _) =
                    ask(json!({"action": "type", "ref": "e2", "text": "x ".repeat(100)})).await;
                assert!(
                    q.starts_with("Type \"x x")
                        && q.ends_with("…\" and more into \"Email\" on example.com?"),
                    "{q}"
                );
                assert_eq!(
                    ask(json!({"action": "click", "ref": "e3"})).await,
                    (
                        "Click \"Send\" on example.com?".into(),
                        "Clicking Send".into()
                    )
                );
                assert_eq!(
                    ask(json!({"action": "click", "ref": "e999"})).await,
                    (
                        "Click an element I haven't seen on example.com?".into(),
                        "Clicking".into()
                    )
                );
                assert_eq!(
                    ask(json!({"action": "type", "ref": "e999", "text": "hi"}))
                        .await
                        .0,
                    "Type \"hi\" into a field I haven't seen on example.com?"
                );
            })
            .await;
    }

    #[test]
    fn budget() {
        let n = tool_tokens("browser");
        eprintln!("browser schema tokens: {n} (max 240)");
        assert!(n <= 240, "{n}");
    }
}
