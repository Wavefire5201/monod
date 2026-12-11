//! `desktop` tool: the launcher, do-not-disturb and the backlight, through `monoline ipc`.
//!
//! `qs ipc` exits 0 even when the target is missing ("Target not found."), so a call first asks
//! monoline a question that has a boolean answer; only stdout `true` or `false` counts.

use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::{CmdOutput, Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::text::single_line;

/// Limit for every `monoline ipc` call.
const IPC_TIMEOUT: Duration = Duration::from_secs(1);
/// Longest launcher text, in characters.
const TEXT_MAX: usize = 100;
/// Brightness step when `step` is absent, in percent.
const DEFAULT_STEP: u8 = 10;
/// Largest brightness step, in percent.
const STEP_MAX: u8 = 50;

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    LauncherSearch,
    Dnd,
    Brightness,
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
    /// Launcher text, up to 100 characters.
    text: Option<String>,
    /// For dnd: true turns it on.
    on: Option<bool>,
    /// For brightness.
    direction: Option<Direction>,
    /// Brightness percent, 1 to 50; default 10.
    #[schemars(range(min = 1, max = 50))]
    step: Option<u8>,
}

/// The `desktop` tool.
#[derive(Debug, Default)]
pub struct Desktop;

/// Asks monoline `monoline ipc <target> <function>` and reads a `true`/`false` answer. Only a
/// zero exit with that stdout counts (`qs ipc` exits 0 on "Target not found."); a non-zero exit,
/// anything else on stdout, a missing binary or no answer within a second is `Unavailable`.
/// Shared with `screen`.
pub(super) async fn monoline_bool(
    ctx: &ToolCtx,
    target: &str,
    function: &str,
) -> Result<bool, ToolError> {
    let out = ipc(ctx, &[target, function]).await?;
    match out.stdout.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(gone()),
    }
}

fn gone() -> ToolError {
    ToolError::Unavailable("monoline".into())
}

/// Runs `monoline ipc <rest>`; a missing binary, a hang or a non-zero exit is [`gone`].
async fn ipc(ctx: &ToolCtx, rest: &[&str]) -> Result<CmdOutput, ToolError> {
    let argv: Vec<String> = ["monoline", "ipc"]
        .into_iter()
        .chain(rest.iter().copied())
        .map(String::from)
        .collect();
    match ctx.run.run(&argv, IPC_TIMEOUT).await {
        Ok(o) if o.status == 0 => Ok(o),
        Ok(_) | Err(ToolError::Timeout | ToolError::Unavailable(_)) => Err(gone()),
        Err(e) => Err(e),
    }
}

/// Fails unless monoline answers a boolean question: `qs ipc` exits 0 on "Target not found.".
async fn running(ctx: &ToolCtx) -> Result<(), ToolError> {
    match monoline_bool(ctx, "lock", "isLocked").await {
        Ok(_) => Ok(()),
        Err(ToolError::Unavailable(_)) => {
            Err(ToolError::Refused("The desktop bar isn't running.".into()))
        }
        Err(e) => Err(e),
    }
}

/// Runs an action call after [`running`] passed; any failure, a timeout included, is `Failed`
/// and is never retried.
async fn act(ctx: &ToolCtx, rest: &[&str]) -> Result<(), ToolError> {
    ipc(ctx, rest)
        .await
        .map(drop)
        .map_err(|_| ToolError::Failed(format!("monoline ipc {} failed", rest[..2].join(" "))))
}

/// The launcher text: one clean line, 1 to 100 characters.
fn launcher_text(text: Option<String>) -> Result<String, ToolError> {
    let bad = |m: &str| Err(ToolError::BadArgs(m.into()));
    let Some(text) = text else {
        return bad("`text` is needed");
    };
    if text.contains('\0') {
        return bad("text can't contain a NUL character");
    }
    if text.chars().count() > TEXT_MAX {
        return bad("`text` is over 100 characters");
    }
    let line = single_line(&text, TEXT_MAX);
    if line.is_empty() {
        return bad("`text` is empty");
    }
    Ok(line)
}

fn done(text: String) -> ToolOutput {
    ToolOutput {
        template: Some(text.clone()),
        text,
        ..ToolOutput::default()
    }
}

async fn launcher_search(ctx: &ToolCtx, text: Option<String>) -> Result<ToolOutput, ToolError> {
    let text = launcher_text(text)?;
    running(ctx).await?;
    // After `--` the text is a plain argument even when it starts with `-`.
    act(ctx, &["launcher", "search", "--", &text]).await?;
    Ok(done(format!("Searching the launcher for {text}.")))
}

async fn dnd(ctx: &ToolCtx, on: Option<bool>) -> Result<ToolOutput, ToolError> {
    let on = on.ok_or_else(|| ToolError::BadArgs("`on` is needed".into()))?;
    running(ctx).await?;
    if monoline_bool(ctx, "notifications", "dnd").await? != on {
        act(ctx, &["notifications", "toggleDnd"]).await?;
    }
    Ok(done(format!(
        "Do not disturb is {}.",
        if on { "on" } else { "off" }
    )))
}

async fn brightness(
    ctx: &ToolCtx,
    direction: Option<Direction>,
    step: Option<u8>,
) -> Result<ToolOutput, ToolError> {
    let direction = direction.ok_or_else(|| ToolError::BadArgs("`direction` is needed".into()))?;
    let step = step.unwrap_or(DEFAULT_STEP);
    if !(1..=STEP_MAX).contains(&step) {
        return Err(ToolError::BadArgs("`step` is 1 to 50".into()));
    }
    running(ctx).await?;
    if !monoline_bool(ctx, "brightness", "available").await? {
        return Err(ToolError::Refused(
            "I can't change the brightness on this screen.".into(),
        ));
    }
    // `qs ipc call` takes a leading `-` number as a value, so the sign needs no `--`.
    let (arg, word) = match direction {
        Direction::Up => (step.to_string(), "up"),
        Direction::Down => (format!("-{step}"), "down"),
    };
    act(ctx, &["brightness", "step", &arg]).await?;
    Ok(done(format!("Brightness {word}.")))
}

impl Tool for Desktop {
    fn name(&self) -> &'static str {
        "desktop"
    }

    fn description(&self) -> &'static str {
        "Search the launcher, set do not disturb, change the brightness."
    }

    fn capability(&self) -> &'static str {
        "search the launcher, toggle do not disturb and change the brightness"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["launcher_search", "dnd", "brightness"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        self.actions().contains(&action).then_some(Tier::Act)
    }

    fn label(&self, args: &Value) -> String {
        match args.get("action").and_then(Value::as_str) {
            Some("launcher_search") => "Searching the launcher",
            Some("dnd") => "Changing do not disturb",
            _ => "Changing the brightness",
        }
        .into()
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let a: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            match a.action {
                Action::LauncherSearch => launcher_search(ctx, a.text).await,
                Action::Dnd => dnd(ctx, a.on).await,
                Action::Brightness => brightness(ctx, a.direction, a.step).await,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use serde_json::json;

    use super::*;
    use crate::tools::{CmdOutput, FakeRunner, test_ctx, tool_tokens};

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_owned()).collect()
    }

    fn ok(stdout: &str) -> CmdOutput {
        CmdOutput {
            stdout: stdout.into(),
            ..CmdOutput::default()
        }
    }

    /// A runner where monoline runs (`lock isLocked` answers) and `extra` is scripted.
    fn rig(extra: &[(&str, &str)]) -> (Rc<FakeRunner>, ToolCtx) {
        let f = Rc::new(FakeRunner::new());
        f.script_when("monoline", "isLocked", ok("false\n"));
        for (needle, out) in extra {
            f.script_when("monoline", needle, ok(out));
        }
        let ctx = test_ctx(f.clone());
        (f, ctx)
    }

    fn ipc(rest: &[&str]) -> Vec<String> {
        let mut v = argv(&["monoline", "ipc"]);
        v.extend(rest.iter().map(|s| (*s).to_owned()));
        v
    }

    #[tokio::test]
    async fn launcher_search_argv_is_exact() {
        let (f, ctx) = rig(&[("search", "")]);
        let o = Desktop
            .call(
                json!({"action": "launcher_search", "text": "dark mode"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            f.calls(),
            [
                ipc(&["lock", "isLocked"]),
                ipc(&["launcher", "search", "--", "dark mode"])
            ]
        );
        assert_eq!(
            o.template.as_deref(),
            Some("Searching the launcher for dark mode.")
        );
        assert!(!o.bulk && o.untrusted.is_none());
    }

    #[tokio::test]
    async fn launcher_text_is_one_argv_after_double_dash() {
        // `qs ipc call` rejects an unknown `--flag` and takes `-x` as an option; after `--`
        // both are plain text (probed against a throwaway Quickshell instance).
        for text in ["--help", "-x", "--", "a; rm -rf /", "$(id) `id`"] {
            let (f, ctx) = rig(&[("search", "")]);
            Desktop
                .call(json!({"action": "launcher_search", "text": text}), &ctx)
                .await
                .unwrap();
            let last = f.calls().pop().unwrap();
            assert_eq!(last, ipc(&["launcher", "search", "--", text]), "{text}");
        }
    }

    #[tokio::test]
    async fn launcher_text_is_one_clean_line_within_the_cap() {
        let (f, ctx) = rig(&[("search", "")]);
        Desktop
            .call(
                json!({"action": "launcher_search", "text": "a\n<b>\t c"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            f.calls().pop().unwrap(),
            ipc(&["launcher", "search", "--", "a b c"])
        );
        for args in [
            json!({"action": "launcher_search"}),
            json!({"action": "launcher_search", "text": " \n "}),
            json!({"action": "launcher_search", "text": "<>"}),
            json!({"action": "launcher_search", "text": "x".repeat(101)}),
            json!({"action": "launcher_search", "text": "a\0b"}),
        ] {
            let (f, ctx) = rig(&[]);
            let r = Desktop.call(args.clone(), &ctx).await;
            assert!(matches!(r, Err(ToolError::BadArgs(_))), "{args}: {r:?}");
            assert!(f.calls().is_empty(), "{args}");
        }
        let (_, ctx) = rig(&[("search", "")]);
        let edge = "é".repeat(100);
        Desktop
            .call(json!({"action": "launcher_search", "text": edge}), &ctx)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn dnd_already_there_does_not_toggle() {
        for (state, on, word) in [("true", true, "on"), ("false", false, "off")] {
            let (f, ctx) = rig(&[("dnd", state)]);
            let o = Desktop
                .call(json!({"action": "dnd", "on": on}), &ctx)
                .await
                .unwrap();
            assert_eq!(
                f.calls(),
                [ipc(&["lock", "isLocked"]), ipc(&["notifications", "dnd"])]
            );
            assert_eq!(
                o.template.as_deref(),
                Some(format!("Do not disturb is {word}.").as_str())
            );
        }
    }

    #[tokio::test]
    async fn dnd_toggles_only_when_it_differs() {
        for (state, on, word) in [("false\n", true, "on"), (" true ", false, "off")] {
            let (f, ctx) = rig(&[("dnd", state), ("toggleDnd", "")]);
            let o = Desktop
                .call(json!({"action": "dnd", "on": on}), &ctx)
                .await
                .unwrap();
            assert_eq!(
                f.calls(),
                [
                    ipc(&["lock", "isLocked"]),
                    ipc(&["notifications", "dnd"]),
                    ipc(&["notifications", "toggleDnd"])
                ]
            );
            assert_eq!(
                o.template.as_deref(),
                Some(format!("Do not disturb is {word}.").as_str())
            );
        }
    }

    #[tokio::test]
    async fn dnd_needs_on() {
        let (f, ctx) = rig(&[]);
        let r = Desktop.call(json!({"action": "dnd"}), &ctx).await;
        assert!(matches!(r, Err(ToolError::BadArgs(_))), "{r:?}");
        assert!(f.calls().is_empty());
    }

    #[tokio::test]
    async fn dnd_garbage_state_never_toggles() {
        let (f, ctx) = rig(&[("dnd", "Target not found.\n")]);
        let r = Desktop
            .call(json!({"action": "dnd", "on": true}), &ctx)
            .await;
        assert_eq!(r, Err(ToolError::Unavailable("monoline".into())));
        assert!(f.calls().iter().all(|c| !c.contains(&"toggleDnd".into())));
    }

    #[tokio::test]
    async fn monoline_absent_is_refused() {
        let ctx = test_ctx(Rc::new(FakeRunner::new()));
        for args in [
            json!({"action": "launcher_search", "text": "x"}),
            json!({"action": "dnd", "on": true}),
            json!({"action": "brightness", "direction": "up"}),
        ] {
            let r = Desktop.call(args, &ctx).await;
            assert_eq!(
                r,
                Err(ToolError::Refused("The desktop bar isn't running.".into()))
            );
        }
    }

    #[tokio::test]
    async fn target_not_found_with_status_zero_is_refused() {
        let f = Rc::new(FakeRunner::new());
        f.script("monoline", ok("Target not found.\n"));
        let ctx = test_ctx(f.clone());
        let r = Desktop
            .call(json!({"action": "launcher_search", "text": "x"}), &ctx)
            .await;
        assert_eq!(
            r,
            Err(ToolError::Refused("The desktop bar isn't running.".into()))
        );
        assert_eq!(f.calls(), [ipc(&["lock", "isLocked"])]);
    }

    #[tokio::test]
    async fn nonzero_exit_is_refused_even_with_an_answer() {
        let f = Rc::new(FakeRunner::new());
        f.script(
            "monoline",
            CmdOutput {
                status: 1,
                stdout: "false\n".into(),
                ..CmdOutput::default()
            },
        );
        let ctx = test_ctx(f.clone());
        let r = Desktop
            .call(json!({"action": "launcher_search", "text": "x"}), &ctx)
            .await;
        assert_eq!(
            r,
            Err(ToolError::Refused("The desktop bar isn't running.".into()))
        );
        assert_eq!(f.calls(), [ipc(&["lock", "isLocked"])]);
    }

    #[tokio::test(start_paused = true)]
    async fn hanging_monoline_is_refused_within_a_second() {
        let f = Rc::new(FakeRunner::new());
        f.script_hang("monoline", "isLocked");
        let ctx = test_ctx(f.clone());
        let t0 = tokio::time::Instant::now();
        let r = Desktop
            .call(json!({"action": "dnd", "on": true}), &ctx)
            .await;
        assert_eq!(
            r,
            Err(ToolError::Refused("The desktop bar isn't running.".into()))
        );
        assert_eq!(t0.elapsed(), Duration::from_secs(1));
        assert_eq!(f.calls(), [ipc(&["lock", "isLocked"])]);
    }

    #[tokio::test(start_paused = true)]
    async fn action_timeout_after_the_check_is_failed_and_not_retried() {
        for (args, hung) in [
            (json!({"action": "launcher_search", "text": "x"}), "search"),
            (json!({"action": "dnd", "on": true}), "toggleDnd"),
            (json!({"action": "brightness", "direction": "up"}), "step"),
        ] {
            let (f, ctx) = rig(&[("dnd", "false"), ("available", "true")]);
            f.script_hang("monoline", hung);
            let r = Desktop.call(args.clone(), &ctx).await;
            assert!(matches!(r, Err(ToolError::Failed(_))), "{args}: {r:?}");
            let n = f
                .calls()
                .iter()
                .filter(|c| c.contains(&hung.to_owned()))
                .count();
            assert_eq!(n, 1, "{args}");
        }
    }

    #[tokio::test]
    async fn brightness_unavailable_is_refused() {
        let (f, ctx) = rig(&[("available", "false\n")]);
        let r = Desktop
            .call(json!({"action": "brightness", "direction": "up"}), &ctx)
            .await;
        assert_eq!(
            r,
            Err(ToolError::Refused(
                "I can't change the brightness on this screen.".into()
            ))
        );
        assert!(f.calls().iter().all(|c| !c.contains(&"step".into())));
    }

    #[tokio::test]
    async fn brightness_garbage_availability_is_unavailable() {
        let (f, ctx) = rig(&[("available", "Function not found.\n")]);
        let r = Desktop
            .call(json!({"action": "brightness", "direction": "up"}), &ctx)
            .await;
        assert_eq!(r, Err(ToolError::Unavailable("monoline".into())));
        assert!(f.calls().iter().all(|c| !c.contains(&"step".into())));
    }

    #[tokio::test]
    async fn brightness_step_sign_and_default() {
        // `qs ipc call` takes a leading `-10` as a value (probed; monoline's own test t12 does
        // the same), so no `--` is needed.
        for (args, want, said) in [
            (json!({"direction": "up"}), "10", "Brightness up."),
            (json!({"direction": "down"}), "-10", "Brightness down."),
            (json!({"direction": "up", "step": 5}), "5", "Brightness up."),
            (
                json!({"direction": "down", "step": 50}),
                "-50",
                "Brightness down.",
            ),
            (
                json!({"direction": "down", "step": 1}),
                "-1",
                "Brightness down.",
            ),
        ] {
            let (f, ctx) = rig(&[("available", "true\n"), ("step", "")]);
            let mut a = args.clone();
            a["action"] = json!("brightness");
            let o = Desktop.call(a, &ctx).await.unwrap();
            assert_eq!(
                f.calls(),
                [
                    ipc(&["lock", "isLocked"]),
                    ipc(&["brightness", "available"]),
                    ipc(&["brightness", "step", want])
                ],
                "{args}"
            );
            assert_eq!(o.template.as_deref(), Some(said));
        }
    }

    #[tokio::test]
    async fn brightness_bad_args() {
        for args in [
            json!({"action": "brightness"}),
            json!({"action": "brightness", "direction": "up", "step": 0}),
            json!({"action": "brightness", "direction": "up", "step": 51}),
            json!({"action": "brightness", "direction": "sideways"}),
            json!({"action": "brightness", "direction": "up", "step": -5}),
            json!({"action": "brightness", "direction": "up", "step": 5.5}),
            json!({"action": "volume"}),
            json!({"action": "dnd", "on": true, "extra": 1}),
        ] {
            let (f, ctx) = rig(&[("available", "true\n")]);
            let r = Desktop.call(args.clone(), &ctx).await;
            assert!(matches!(r, Err(ToolError::BadArgs(_))), "{args}: {r:?}");
            assert!(f.calls().is_empty(), "{args}");
        }
    }

    #[test]
    fn declarations() {
        assert_eq!(Desktop.name(), "desktop");
        assert_eq!(Desktop.actions(), ["launcher_search", "dnd", "brightness"]);
        for a in Desktop.actions() {
            assert_eq!(Desktop.tier(a), Some(Tier::Act));
            assert_eq!(
                Desktop.promotion(a, &json!({"action": a})),
                crate::safety::Promotion::No
            );
        }
        assert_eq!(Desktop.tier("lock"), None);
        let l = |a: &str| Desktop.label(&json!({"action": a}));
        assert_eq!(l("launcher_search"), "Searching the launcher");
        assert_eq!(l("dnd"), "Changing do not disturb");
        assert_eq!(l("brightness"), "Changing the brightness");
        assert_eq!(
            Desktop.capability(),
            "search the launcher, toggle do not disturb and change the brightness"
        );
    }

    #[test]
    fn registered_after_notify() {
        let r = crate::tools::Registry::default_v1();
        let names: Vec<_> = r.capabilities().iter().map(|c| c.0).collect();
        let at = |n: &str| names.iter().position(|x| *x == n).unwrap();
        assert_eq!(at("desktop"), at("notify") + 1);
    }

    #[test]
    fn budget() {
        let n = tool_tokens("desktop");
        eprintln!("desktop schema tokens: {n} (max 175)");
        assert!(n <= 175, "{n}");
    }
}
