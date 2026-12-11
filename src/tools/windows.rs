//! `windows` tool: list, focus, move, fullscreen, float and close windows over the Hyprland
//! socket. `prepare` resolves the target once; `call` acts only on that address.

use nucleo_matcher::pattern::{AtomKind, CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher, Utf32Str};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::apps::clean;
use super::{
    PrepFuture, RESOLVED, Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema,
};
use crate::hypr::{HClient, lua_address};

/// Minimum normalised score for a window to match.
const MIN_SCORE: f32 = 0.5;
/// Windows returned by `list`.
const LIST_MAX: usize = 20;
/// Longest title in a confirm question.
const TITLE_MAX: usize = 60;
/// Untrusted source of window classes and titles.
const SOURCE: &str = "windows";

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    List,
    Focus,
    MoveToWorkspace,
    Fullscreen,
    Float,
    Close,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    action: Action,
    /// App or title words; omit for the focused window.
    window: Option<String>,
    // Schema text for the model, not rustdoc.
    #[allow(clippy::doc_markdown)]
    /// For move_to_workspace: 1 to 10.
    #[schemars(range(min = 1, max = 10))]
    workspace: Option<u8>,
}

/// The window `prepare` resolved, stored under [`RESOLVED`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Target {
    address: String,
    class: String,
    title: String,
    #[serde(default)]
    floating: bool,
}

impl Target {
    fn of(c: &HClient) -> Self {
        Self {
            address: c.address.clone(),
            class: clean(&c.class),
            title: clean(&c.title),
            floating: c.floating,
        }
    }

    /// The class as spoken, or "the window" when the app set none.
    fn who(&self) -> String {
        if self.class.is_empty() {
            "the window".into()
        } else {
            self.class.clone()
        }
    }
}

/// Validated call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    List,
    Focus,
    Move(u8),
    Fullscreen,
    Float,
    Close,
}

/// The model's arguments and what `prepare` resolved, if anything. Unknown keys (a model's
/// own `address`) are refused.
fn parse(args: &Value) -> Result<(Op, Option<String>, Option<Target>), ToolError> {
    let mut args = args.clone();
    let resolved = args.as_object_mut().and_then(|m| m.remove(RESOLVED));
    let a: Args = serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
    let op = match a.action {
        Action::List => Op::List,
        Action::Focus => Op::Focus,
        Action::MoveToWorkspace => match a.workspace {
            Some(n @ 1..=10) => Op::Move(n),
            _ => {
                return Err(ToolError::BadArgs(
                    "move_to_workspace needs `workspace` 1 to 10".into(),
                ));
            }
        },
        Action::Fullscreen => Op::Fullscreen,
        Action::Float => Op::Float,
        Action::Close => Op::Close,
    };
    let window = a.window.as_deref().map(clean).filter(|w| !w.is_empty());
    let target = resolved
        .map(serde_json::from_value::<Target>)
        .transpose()
        .map_err(|e| ToolError::Failed(format!("bad resolved window: {e}")))?;
    Ok((op, window, target))
}

/// The resolved target in `args`, for labels and questions; `None` before `prepare`.
fn resolved(args: &Value) -> Option<Target> {
    serde_json::from_value(args.get(RESOLVED)?.clone()).ok()
}

/// A window Mono may act on: on screen, with an address Hyprland could have issued.
fn usable(c: &HClient) -> bool {
    c.mapped && !c.hidden && lua_address(&c.address).is_some()
}

/// Recency rank: most recently focused first; never focused (`focusHistoryID` -1) last.
fn recency(c: &HClient) -> (bool, i64) {
    (c.focus_history_id < 0, c.focus_history_id)
}

/// The best match for `query`, scoring at least [`MIN_SCORE`] of the query's own score.
/// Class and initial class come first; titles count only when no class matches. Ties go to
/// the most recently focused.
fn best<'a>(clients: &'a [HClient], query: &str) -> Option<&'a HClient> {
    let pat = Pattern::new(
        query,
        CaseMatching::Ignore,
        Normalization::Smart,
        AtomKind::Fuzzy,
    );
    let mut m = Matcher::new(Config::DEFAULT);
    let mut buf = Vec::new();
    let mut score = |hay: &str| pat.score(Utf32Str::new(hay, &mut buf), &mut m).unwrap_or(0);
    let ceiling = score(query);
    if ceiling == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let strong = |raw: u32| raw as f32 / ceiling as f32 >= MIN_SCORE;
    let usable: Vec<&HClient> = clients.iter().filter(|c| usable(c)).collect();
    let mut pick = |field: fn(&HClient) -> [&str; 2]| {
        usable
            .iter()
            .map(|c| (*c, field(c).into_iter().map(&mut score).max().unwrap_or(0)))
            .filter(|(_, raw)| strong(*raw))
            .min_by(|(a, ra), (b, rb)| rb.cmp(ra).then_with(|| recency(a).cmp(&recency(b))))
            .map(|(c, _)| c)
    };
    pick(|c| [&c.class, &c.initial_class]).or_else(|| pick(|c| [&c.title, ""]))
}

/// `s` as one quotable phrase: no quotes, sentence marks or line breaks, at most `max` chars.
pub(super) fn phrase(s: &str, max: usize) -> String {
    let mut flat: String = s
        .chars()
        .map(|c| if matches!(c, '"' | '?' | '!') { ' ' } else { c })
        .collect();
    // Clean, then drop sentence ends, until stable: "a.. b" and "a.\nb" both need a second pass.
    let flat = loop {
        flat = clean(&flat);
        if !flat.contains(". ") {
            break flat;
        }
        flat = flat.replace(". ", " ");
    };
    flat.chars().take(max).collect::<String>().trim().to_owned()
}

/// The `list` text: up to [`LIST_MAX`] `class — title (workspace N)` lines, most recent first
/// and never-focused windows last.
fn list_text(mut clients: Vec<HClient>) -> String {
    clients.retain(usable);
    if clients.is_empty() {
        return "No windows are open.".into();
    }
    clients.sort_by_key(recency);
    clients
        .iter()
        .take(LIST_MAX)
        .map(|c| {
            let ws = if c.workspace.id > 0 {
                c.workspace.id.to_string()
            } else {
                clean(&c.workspace.name)
            };
            let title = clean(&c.title);
            let class = clean(&c.class);
            if title.is_empty() {
                format!("{class} (workspace {ws})")
            } else {
                format!("{class} — {title} (workspace {ws})")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The Lua dispatches for `op` on the window at `addr` (`address:0x…`), and the reply.
fn plan(op: Op, addr: &str, t: &Target) -> (Vec<String>, String) {
    let who = t.who();
    match op {
        Op::Focus => (
            vec![format!("hl.dsp.focus({{ window = \"{addr}\" }})")],
            format!("Focused {who}."),
        ),
        Op::Move(n) => (
            vec![format!(
                "hl.dsp.window.move({{ window = \"{addr}\", workspace = {n}, follow = false }})"
            )],
            format!("Moved {who} to workspace {n}."),
        ),
        Op::Fullscreen => (
            vec![format!(
                "hl.dsp.window.fullscreen({{ window = \"{addr}\", action = \"set\" }})"
            )],
            format!("Made {who} full screen."),
        ),
        Op::Float => {
            let mut lua = vec![format!(
                "hl.dsp.window.float({{ window = \"{addr}\", action = \"toggle\" }})"
            )];
            // Hyprland refuses to centre a tiled window, so only one that now floats.
            if !t.floating {
                lua.push(format!("hl.dsp.window.center({{ window = \"{addr}\" }})"));
            }
            (lua, format!("Toggled floating for {who}."))
        }
        Op::Close => (
            vec![format!("hl.dsp.window.close({{ window = \"{addr}\" }})")],
            format!("Closed {who}."),
        ),
        Op::List => (Vec::new(), String::new()),
    }
}

/// The `windows` tool.
#[derive(Debug, Default)]
pub struct Windows;

impl Tool for Windows {
    fn name(&self) -> &'static str {
        "windows"
    }

    fn description(&self) -> &'static str {
        "List, focus, move, fullscreen, float or close open windows."
    }

    fn capability(&self) -> &'static str {
        "list, focus, move, fullscreen, float and close windows"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &[
            "list",
            "focus",
            "move_to_workspace",
            "fullscreen",
            "float",
            "close",
        ]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        match action {
            "list" => Some(Tier::Read),
            "focus" | "move_to_workspace" | "fullscreen" | "float" => Some(Tier::Act),
            "close" => Some(Tier::Confirm),
            _ => None,
        }
    }

    fn label(&self, args: &Value) -> String {
        let who = resolved(args).map_or_else(|| "a window".to_owned(), |t| t.who());
        match args.get("action").and_then(Value::as_str) {
            Some("list") => "Listing windows".into(),
            Some("focus") => format!("Focusing {who}"),
            Some("move_to_workspace") => format!("Moving {who}"),
            Some("fullscreen") => format!("Making {who} full screen"),
            Some("float") => format!("Floating {who}"),
            Some("close") => format!("Closing {who}"),
            _ => "Arranging windows".into(),
        }
    }

    fn confirm_question(&self, args: &Value) -> String {
        let Some(t) = resolved(args) else {
            return "Close that window?".into();
        };
        let class = phrase(&t.class, TITLE_MAX);
        let what = if class.is_empty() {
            "the window".to_owned()
        } else {
            format!("the {class} window")
        };
        match phrase(&t.title, TITLE_MAX) {
            title if title.is_empty() => format!("Close {what}?"),
            title => format!("Close {what} \"{title}\"?"),
        }
    }

    fn prepare<'a>(&'a self, mut args: Value, ctx: &'a ToolCtx) -> PrepFuture<'a> {
        Box::pin(async move {
            let (op, window, _) = parse(&args)?;
            if op == Op::List {
                return Ok(args);
            }
            let found = match &window {
                Some(w) => {
                    let clients = ctx.hypr.clients().await?;
                    best(&clients, w)
                        .map(Target::of)
                        .ok_or_else(|| ToolError::NotFound(format!("a window called {w}")))?
                }
                None => ctx
                    .hypr
                    .active_window()
                    .await?
                    .filter(usable)
                    .map(|c| Target::of(&c))
                    .ok_or_else(|| ToolError::NotFound("a focused window".into()))?,
            };
            let found =
                serde_json::to_value(found).map_err(|e| ToolError::Failed(e.to_string()))?;
            if let Some(m) = args.as_object_mut() {
                m.insert(RESOLVED.into(), found);
            }
            Ok(args)
        })
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let (op, _, target) = parse(&args)?;
            if op == Op::List {
                return Ok(ToolOutput {
                    text: list_text(ctx.hypr.clients().await?),
                    untrusted: Some(SOURCE.into()),
                    ..ToolOutput::default()
                });
            }
            // Only what `prepare` resolved is acted on; nothing is looked up again.
            let t = target.ok_or_else(|| ToolError::Failed("windows call not prepared".into()))?;
            let addr = lua_address(&t.address)
                .ok_or_else(|| ToolError::Failed("resolved window address invalid".into()))?;
            let (lua, text) = plan(op, &addr, &t);
            for l in &lua {
                ctx.hypr.dispatch(l).await?;
            }
            Ok(ToolOutput {
                template: Some(text.clone()),
                text,
                untrusted: Some(SOURCE.into()),
                ..ToolOutput::default()
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use serde_json::json;

    use super::*;
    use crate::hypr::Hypr;
    use crate::hypr_fake::FakeHypr;
    use crate::safety::Promotion;
    use crate::tools::{FakeRunner, RESOLVED, ToolOutput, test_ctx, tool_tokens};

    fn client(addr: &str, class: &str, title: &str, ws: i64, focus: i64) -> Value {
        json!({
            "address": addr, "mapped": true, "hidden": false,
            "workspace": {"address": "1", "id": ws, "type": "normal", "name": ws.to_string()},
            "floating": false, "class": class, "initialClass": class, "title": title,
            "pid": 100, "fullscreen": 0, "focusHistoryID": focus,
        })
    }

    fn desk() -> Value {
        json!([
            client("0x1", "kitty", "Placeholder terminal", 1, 0),
            client("0x2", "Spotify", "Placeholder Song", 2, 1),
            client("0x3", "brave-browser", "Placeholder page - Brave", 1, 2),
        ])
    }

    struct Rig {
        _dir: tempfile::TempDir,
        fake: FakeHypr,
        ctx: ToolCtx,
    }

    fn rig(clients: &Value) -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let fake = FakeHypr::start(dir.path());
        fake.reply("j/clients", &clients.to_string());
        fake.reply("/dispatch", "ok");
        let ctx = test_ctx(Rc::new(FakeRunner::new())).with_hypr(Hypr::at(fake.path()));
        Rig {
            _dir: dir,
            fake,
            ctx,
        }
    }

    impl Rig {
        async fn run(&self, args: Value) -> Result<ToolOutput, ToolError> {
            let prepared = Windows.prepare(args, &self.ctx).await?;
            Windows.call(prepared, &self.ctx).await
        }

        fn dispatches(&self) -> Vec<String> {
            self.fake
                .requests()
                .into_iter()
                .filter(|r| r.starts_with("/dispatch"))
                .collect()
        }
    }

    #[tokio::test]
    async fn move_spotify_3() {
        let r = rig(&desk());
        let o = r
            .run(json!({"action": "move_to_workspace", "window": "spotify", "workspace": 3}))
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            [
                "/dispatch hl.dsp.window.move({ window = \"address:0x2\", workspace = 3, follow = false })"
            ]
        );
        assert_eq!(o.template.as_deref(), Some("Moved Spotify to workspace 3."));
        assert_eq!(o.untrusted.as_deref(), Some("windows"));
        assert!(!o.bulk);
    }

    #[tokio::test]
    async fn focused_by_default() {
        let r = rig(&desk());
        r.fake.reply(
            "j/activewindow",
            &client("0x3", "brave-browser", "Page", 1, 0).to_string(),
        );
        let o = r.run(json!({"action": "fullscreen"})).await.unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.window.fullscreen({ window = \"address:0x3\", action = \"set\" })"]
        );
        assert_eq!(
            o.template.as_deref(),
            Some("Made brave-browser full screen.")
        );
        assert!(!r.fake.requests().contains(&"j/clients".to_owned()));
    }

    #[tokio::test]
    async fn nothing_focused_is_not_found() {
        let r = rig(&desk());
        r.fake.reply("j/activewindow", "{}");
        assert_eq!(
            r.run(json!({"action": "focus"})).await,
            Err(ToolError::NotFound("a focused window".into()))
        );
        assert!(r.dispatches().is_empty());
    }

    #[tokio::test]
    async fn each_dispatch_form() {
        for (action, want, template) in [
            (
                "focus",
                vec!["hl.dsp.focus({ window = \"address:0x2\" })"],
                "Focused Spotify.",
            ),
            (
                "close",
                vec!["hl.dsp.window.close({ window = \"address:0x2\" })"],
                "Closed Spotify.",
            ),
            (
                "float",
                vec![
                    "hl.dsp.window.float({ window = \"address:0x2\", action = \"toggle\" })",
                    "hl.dsp.window.center({ window = \"address:0x2\" })",
                ],
                "Toggled floating for Spotify.",
            ),
        ] {
            let r = rig(&desk());
            let o = r
                .run(json!({"action": action, "window": "Spotify"}))
                .await
                .unwrap();
            let want: Vec<String> = want.iter().map(|w| format!("/dispatch {w}")).collect();
            assert_eq!(r.dispatches(), want, "{action}");
            assert_eq!(o.template.as_deref(), Some(template), "{action}");
        }
    }

    /// Floating a window that already floats tiles it, and a tiled window can't be centred.
    #[tokio::test]
    async fn unfloat_skips_center() {
        let mut c = desk();
        c[1]["floating"] = json!(true);
        let r = rig(&c);
        r.run(json!({"action": "float", "window": "spotify"}))
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.window.float({ window = \"address:0x2\", action = \"toggle\" })"]
        );
    }

    #[tokio::test]
    async fn title_words_match() {
        let r = rig(&desk());
        r.run(json!({"action": "focus", "window": "placeholder page"}))
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.focus({ window = \"address:0x3\" })"]
        );
    }

    #[tokio::test]
    async fn ties_go_to_the_most_recent() {
        let r = rig(&json!([
            client("0x7", "kitty", "one", 1, 4),
            client("0x8", "kitty", "two", 2, 1),
            client("0x9", "kitty", "three", 3, 6),
        ]));
        r.run(json!({"action": "focus", "window": "kitty"}))
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.focus({ window = \"address:0x8\" })"]
        );
    }

    /// A never-focused window (`focusHistoryID` -1) ranks after every focused one.
    #[tokio::test]
    async fn never_focused_sorts_last() {
        let c = json!([
            client("0x7", "kitty", "one", 1, -1),
            client("0x8", "kitty", "two", 2, 3),
            client("0x9", "foot", "three", 3, 0),
        ]);
        let r = rig(&c);
        r.run(json!({"action": "focus", "window": "kitty"}))
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.focus({ window = \"address:0x8\" })"]
        );
        let o = rig(&c).run(json!({"action": "list"})).await.unwrap();
        let classes: Vec<&str> = o
            .text
            .lines()
            .map(|l| l.split(' ').next().unwrap())
            .collect();
        assert_eq!(classes, ["foot", "kitty", "kitty"]);
        assert!(o.text.lines().last().unwrap().contains("one"), "{}", o.text);
    }

    /// A class match wins over a title match; titles count only when no class matches.
    #[tokio::test]
    async fn class_beats_title() {
        let tab = client("0x3", "brave-browser", "Spotify – Web Player", 1, 0);
        let r = rig(&json!([client("0x1", "kitty", "shell", 1, 1), tab.clone()]));
        r.run(json!({"action": "focus", "window": "spotify"}))
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.focus({ window = \"address:0x3\" })"]
        );

        // The app's class is a weaker raw match than the tab's title word, yet it wins.
        let mut app = client("0x2", "com.spotify.Client", "Placeholder Song", 2, 5);
        app["initialClass"] = json!("spotify-launcher");
        let r = rig(&json!([tab, app]));
        r.run(json!({"action": "focus", "window": "spotify"}))
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.focus({ window = \"address:0x2\" })"]
        );
    }

    #[tokio::test]
    async fn hidden_and_unmapped_are_skipped() {
        let mut c = desk();
        c[1]["hidden"] = json!(true);
        let mut gone = client("0x4", "Spotify", "x", 3, 3);
        gone["mapped"] = json!(false);
        c.as_array_mut().unwrap().push(gone);
        let r = rig(&c);
        assert_eq!(
            r.run(json!({"action": "focus", "window": "spotify"})).await,
            Err(ToolError::NotFound("a window called spotify".into()))
        );
        assert!(r.dispatches().is_empty());
    }

    #[tokio::test]
    async fn weak_match_is_not_found() {
        let r = rig(&desk());
        assert_eq!(
            r.run(json!({"action": "close", "window": "gimp"})).await,
            Err(ToolError::NotFound("a window called gimp".into()))
        );
        assert!(r.dispatches().is_empty());
    }

    #[tokio::test]
    async fn injection_never_interpolated() {
        let r = rig(&desk());
        let evil = "x\" }) hl.dsp.exit() --";
        assert!(matches!(
            r.run(json!({"action": "close", "window": evil})).await,
            Err(ToolError::NotFound(_))
        ));
        assert!(r.dispatches().is_empty(), "{:?}", r.fake.requests());

        let hostile = "evil\" }) hl.dsp.exit() --";
        let r = rig(&json!([client("0x5", "evil", hostile, 1, 0)]));
        let o = r
            .run(json!({"action": "focus", "window": "evil"}))
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.focus({ window = \"address:0x5\" })"]
        );
        assert!(!o.text.contains("hl.dsp.exit") || o.untrusted.is_some());

        // An address Hyprland could not have issued is never used.
        let r = rig(&json!([client("0x5\"})", "evil", "x", 1, 0)]));
        assert!(matches!(
            r.run(json!({"action": "focus", "window": "evil"})).await,
            Err(ToolError::NotFound(_))
        ));
        assert!(r.dispatches().is_empty());
    }

    #[tokio::test]
    async fn workspace_out_of_range() {
        for ws in [
            json!(0),
            json!(11),
            json!(-1),
            json!(300),
            json!("1); os.execute(\"x\")"),
        ] {
            let r = rig(&desk());
            let got = r
                .run(json!({"action": "move_to_workspace", "window": "spotify", "workspace": ws}))
                .await;
            assert!(matches!(got, Err(ToolError::BadArgs(_))), "{ws}: {got:?}");
            assert!(r.fake.requests().is_empty(), "{ws}");
        }
        let r = rig(&desk());
        assert!(matches!(
            r.run(json!({"action": "move_to_workspace", "window": "spotify"}))
                .await,
            Err(ToolError::BadArgs(_))
        ));
    }

    #[tokio::test]
    async fn close_is_confirm() {
        assert_eq!(Windows.tier("close"), Some(Tier::Confirm));
        let r = rig(&desk());
        let p = Windows
            .prepare(json!({"action": "close", "window": "spotify"}), &r.ctx)
            .await
            .unwrap();
        assert_eq!(
            Windows.confirm_question(&p),
            "Close the Spotify window \"Placeholder Song\"?"
        );
        assert_eq!(Windows.label(&p), "Closing Spotify");
        assert!(r.dispatches().is_empty(), "prepare must not act");
    }

    #[test]
    fn close_question_is_one_clean_sentence() {
        let long = format!("Inbox? (3) Mr. Smith!\n\"quoted\" {}", "x".repeat(80));
        let p = json!({"action": "close", RESOLVED: {"address": "0x1", "class": "Mail\napp", "title": long}});
        let q = Windows.confirm_question(&p);
        let body = &q[..q.len() - 1];
        assert!(
            q.starts_with("Close the Mail app window \"") && q.ends_with("\"?"),
            "{q}"
        );
        assert!(
            !body.contains(['?', '!', '\n']) && !body.contains(". "),
            "{q}"
        );
        let title = body.split('"').nth(1).unwrap();
        assert!(title.chars().count() <= 60, "{title}");
        assert_eq!(
            Windows.confirm_question(&json!({"action": "close"})),
            "Close that window?"
        );
    }

    #[tokio::test]
    async fn close_acts_on_resolved_address() {
        let r = rig(&desk());
        let p = Windows
            .prepare(json!({"action": "close", "window": "spotify"}), &r.ctx)
            .await
            .unwrap();
        r.fake.replace(
            "j/clients",
            &json!([client("0x9", "Spotify", "Placeholder Song", 2, 0)]).to_string(),
        );
        Windows.call(p, &r.ctx).await.unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.window.close({ window = \"address:0x2\" })"]
        );
        let lookups = r
            .fake
            .requests()
            .iter()
            .filter(|q| q.starts_with("j/"))
            .count();
        assert_eq!(lookups, 1, "{:?}", r.fake.requests());
    }

    /// The model cannot name an address: a top-level `address` is refused, and `call` acts
    /// only on `_resolved.address`, never on `window`.
    #[tokio::test]
    async fn model_address_is_refused() {
        let r = rig(&desk());
        let got = Windows
            .prepare(
                json!({"action": "close", "window": "spotify", "address": "0x9"}),
                &r.ctx,
            )
            .await;
        assert!(matches!(got, Err(ToolError::BadArgs(_))), "{got:?}");
        assert!(matches!(
            Windows
                .call(json!({"action": "focus", "address": "0x9"}), &r.ctx)
                .await,
            Err(ToolError::BadArgs(_))
        ));
        // Unprepared: no target, no lookup of its own.
        assert!(matches!(
            Windows
                .call(json!({"action": "focus", "window": "spotify"}), &r.ctx)
                .await,
            Err(ToolError::Failed(_))
        ));
        assert!(r.fake.requests().is_empty(), "{:?}", r.fake.requests());

        let o = Windows
            .call(
                json!({"action": "focus", "window": "spotify",
                       RESOLVED: {"address": "0x7", "class": "Notes", "title": "t"}}),
                &r.ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            r.dispatches(),
            ["/dispatch hl.dsp.focus({ window = \"address:0x7\" })"]
        );
        assert_eq!(o.template.as_deref(), Some("Focused Notes."));
        assert!(!r.fake.requests().iter().any(|q| q.starts_with("j/")));

        let bad = Windows
            .call(
                json!({"action": "close", RESOLVED: {"address": "0x1\" }) hl.dsp.exit() --", "class": "x", "title": "t"}}),
                &r.ctx,
            )
            .await;
        assert!(matches!(bad, Err(ToolError::Failed(_))), "{bad:?}");
        assert_eq!(r.dispatches().len(), 1);
    }

    #[tokio::test]
    async fn list_wrapped_not_bulk() {
        let mut c = desk();
        c[2]["hidden"] = json!(true);
        for i in 0..25 {
            c.as_array_mut().unwrap().push(client(
                &format!("0x{:x}", 0x100 + i),
                "foot",
                "shell",
                4,
                10 + i,
            ));
        }
        let r = rig(&c);
        let p = Windows
            .prepare(json!({"action": "list"}), &r.ctx)
            .await
            .unwrap();
        assert!(p.get(RESOLVED).is_none());
        assert_eq!(Windows.label(&p), "Listing windows");
        let o = Windows.call(p, &r.ctx).await.unwrap();
        assert_eq!(o.untrusted.as_deref(), Some("windows"));
        assert!(!o.bulk && o.template.is_none());
        let lines: Vec<&str> = o.text.lines().collect();
        assert_eq!(lines.len(), 20);
        assert_eq!(lines[0], "kitty — Placeholder terminal (workspace 1)");
        assert_eq!(lines[1], "Spotify — Placeholder Song (workspace 2)");
        assert!(!o.text.contains("brave"), "{}", o.text);
        assert!(r.dispatches().is_empty());

        let r = rig(&json!([]));
        let o = r.run(json!({"action": "list"})).await.unwrap();
        assert_eq!(o.text, "No windows are open.");
    }

    #[tokio::test]
    async fn no_hyprland_is_unavailable() {
        let ctx = test_ctx(Rc::new(FakeRunner::new()));
        assert_eq!(
            Windows.prepare(json!({"action": "focus"}), &ctx).await,
            Err(ToolError::Unavailable("Hyprland".into()))
        );
        assert_eq!(
            Windows.call(json!({"action": "list"}), &ctx).await,
            Err(ToolError::Unavailable("Hyprland".into()))
        );
    }

    #[test]
    fn tiers_labels_and_promotion() {
        let tiers: Vec<_> = Windows
            .actions()
            .iter()
            .map(|a| (*a, Windows.tier(a).unwrap()))
            .collect();
        assert_eq!(
            tiers,
            [
                ("list", Tier::Read),
                ("focus", Tier::Act),
                ("move_to_workspace", Tier::Act),
                ("fullscreen", Tier::Act),
                ("float", Tier::Act),
                ("close", Tier::Confirm),
            ]
        );
        assert_eq!(Windows.tier("kill"), None);
        let res = |a: &str| json!({"action": a, RESOLVED: {"address": "0x2", "class": "Spotify", "title": "t"}});
        for a in Windows.actions() {
            assert_eq!(Windows.promotion(a, &res(a)), Promotion::No, "{a}");
        }
        assert_eq!(Windows.label(&res("move_to_workspace")), "Moving Spotify");
        assert_eq!(Windows.label(&res("focus")), "Focusing Spotify");
        assert_eq!(Windows.label(&res("close")), "Closing Spotify");
        assert_eq!(
            Windows.label(&json!({"action": "close"})),
            "Closing a window"
        );
    }

    #[test]
    fn phrase_leaves_no_sentence_end() {
        for s in ["a.. b", "a.\nb", "Mr. Smith? \"x\"! y", ". . a"] {
            let p = phrase(s, 60);
            assert!(!p.contains(". ") && !p.contains('"'), "{s:?} -> {p:?}");
            assert!(!p.contains(['?', '!', '\n']), "{s:?} -> {p:?}");
        }
        assert_eq!(phrase(&"ab ".repeat(40), 10), "ab ab ab a");
    }

    #[test]
    fn registered_after_apps() {
        let r = crate::tools::Registry::default_v1();
        let names: Vec<_> = r.capabilities().iter().map(|c| c.0).collect();
        let at = names.iter().position(|n| *n == "apps").unwrap();
        assert_eq!(names.get(at + 1), Some(&"windows"));
    }

    #[test]
    fn budget() {
        let n = tool_tokens("windows");
        eprintln!("windows schema tokens: {n} (max 150)");
        assert!(n <= 150, "{n}");
    }
}
