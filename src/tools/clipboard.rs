//! `clipboard` tool: read the Wayland clipboard with `wl-paste`, set it with `wl-copy`.

use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::detach::spawn_detached;
use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::safety::Promotion;
use crate::text::quoted;

/// Most characters `set` takes.
const SET_MAX: usize = 2000;
/// Most characters of clipboard text handed to the model.
const GET_MAX: usize = 12_000;
/// Longest text quoted in a confirm question.
const QUOTE_MAX: usize = 60;
/// Limit for each `wl-paste` call.
const TIMEOUT: Duration = Duration::from_secs(2);
/// Untrusted source of clipboard text.
const SOURCE: &str = "clipboard";
/// MIME type password managers add to what they copy.
const PASSWORD_HINT: &str = "x-kde-passwordManagerHint";
/// What an empty clipboard reads as.
const EMPTY: &str = "The clipboard is empty.";

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Get,
    Set,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    action: Action,
    /// For set, up to 2000 characters.
    text: Option<String>,
}

/// The clipboard's text, unless it was copied from a password manager.
async fn get(ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
    let empty = || ToolOutput {
        text: EMPTY.into(),
        ..ToolOutput::default()
    };
    let list = ["wl-paste", "--list-types"].map(String::from);
    let types = ctx.run.run(&list, TIMEOUT).await?;
    if types.status != 0 {
        return Ok(empty());
    }
    if types.stdout.lines().any(|l| l.trim() == PASSWORD_HINT) {
        return Err(ToolError::Refused(
            "That looks like a password, so I won't read it.".into(),
        ));
    }
    let read = ["wl-paste", "--no-newline", "--type", "text"].map(String::from);
    let out = ctx.run.run(&read, TIMEOUT).await?;
    if out.status != 0 || out.stdout.trim().is_empty() {
        return Ok(empty());
    }
    let text: String = out.stdout.chars().take(GET_MAX).collect();
    Ok(ToolOutput::bulk_from(SOURCE, text))
}

/// Copies `text`. `wl-copy` forks a server that holds the selection; it runs as its own unit
/// so a monod restart or its cgroup limits don't clear the clipboard. `--foreground` keeps
/// that server as the unit's main process: with `Type=exec` a forking `wl-copy`'s parent exits
/// and the unit's control-group kill would take the forked server with it.
async fn set(ctx: &ToolCtx, text: Option<String>) -> Result<ToolOutput, ToolError> {
    let bad = |m: &str| Err(ToolError::BadArgs(m.into()));
    let Some(text) = text.filter(|t| !t.is_empty()) else {
        return bad("`set` needs `text`");
    };
    // A NUL can't go in argv.
    if text.contains('\0') {
        return bad("`text` can't contain a NUL character");
    }
    if text.chars().count() > SET_MAX {
        return bad("`text` is over 2000 characters");
    }
    // Model text is one argv element after `--`; there is no shell.
    let cmd = ["wl-copy", "--foreground", "--"]
        .map(String::from)
        .into_iter()
        .chain([text])
        .collect::<Vec<_>>();
    spawn_detached(ctx, None, &cmd).await?;
    let text = "Copied to the clipboard.".to_owned();
    Ok(ToolOutput {
        template: Some(text.clone()),
        text,
        ..ToolOutput::default()
    })
}

/// The `clipboard` tool.
#[derive(Debug, Default)]
pub struct Clipboard;

impl Tool for Clipboard {
    fn name(&self) -> &'static str {
        "clipboard"
    }

    fn description(&self) -> &'static str {
        "Read or set the clipboard."
    }

    fn capability(&self) -> &'static str {
        "read and set the clipboard"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["get", "set"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        match action {
            "get" => Some(Tier::Read),
            "set" => Some(Tier::Act),
            _ => None,
        }
    }

    fn label(&self, args: &Value) -> String {
        match args.get("action").and_then(Value::as_str) {
            Some("get") => "Reading the clipboard".into(),
            _ => "Copying".into(),
        }
    }

    fn confirm_question(&self, args: &Value) -> String {
        let text = args.get("text").and_then(Value::as_str).unwrap_or_default();
        match quoted(text, QUOTE_MAX) {
            None => "Copy that to the clipboard?".into(),
            Some(q) => format!("Copy {q} to the clipboard?"),
        }
    }

    // Overwriting what the user copied is how outside text would steer a later paste.
    fn promotion(&self, action: &str, _args: &Value) -> Promotion {
        if action == "set" {
            Promotion::Always
        } else {
            Promotion::No
        }
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let a: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            match a.action {
                Action::Get => get(ctx).await,
                Action::Set => set(ctx, a.text).await,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::time::Duration;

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

    fn fail() -> CmdOutput {
        CmdOutput {
            status: 1,
            stderr: "Nothing is copied\n".into(),
            ..CmdOutput::default()
        }
    }

    /// A runner whose clipboard holds `text` with MIME `types`.
    fn rig(types: &str, text: &str) -> (Rc<FakeRunner>, ToolCtx) {
        let f = Rc::new(FakeRunner::new());
        f.script_when("wl-paste", "--list-types", ok(types));
        f.script_when("wl-paste", "--type", ok(text));
        let ctx = test_ctx(f.clone());
        (f, ctx)
    }

    #[tokio::test]
    async fn get_is_wrapped_and_bulk() {
        let (f, ctx) = rig("text/plain;charset=utf-8\ntext/plain\n", "hello\nthere");
        let o = Clipboard
            .call(json!({"action": "get"}), &ctx)
            .await
            .unwrap();
        assert_eq!(o.text, "hello\nthere");
        assert_eq!(o.untrusted.as_deref(), Some("clipboard"));
        assert!(o.bulk && o.template.is_none());
        assert_eq!(
            f.calls(),
            [
                argv(&["wl-paste", "--list-types"]),
                argv(&["wl-paste", "--no-newline", "--type", "text"]),
            ]
        );
    }

    #[tokio::test]
    async fn get_caps_the_text() {
        let (_, ctx) = rig("text/plain\n", &"é".repeat(13_000));
        let o = Clipboard
            .call(json!({"action": "get"}), &ctx)
            .await
            .unwrap();
        assert_eq!(o.text.chars().count(), 12_000);
    }

    #[tokio::test]
    async fn password_hint_is_refused_and_never_read() {
        let (f, ctx) = rig("text/plain\nx-kde-passwordManagerHint\n", "hunter2");
        let e = Clipboard
            .call(json!({"action": "get"}), &ctx)
            .await
            .unwrap_err();
        assert_eq!(
            e,
            ToolError::Refused("That looks like a password, so I won't read it.".into())
        );
        assert_eq!(
            e.to_string(),
            "That looks like a password, so I won't read it."
        );
        let calls = f.calls();
        assert_eq!(calls, [argv(&["wl-paste", "--list-types"])]);
        assert!(!calls.iter().flatten().any(|a| a == "--type"));
    }

    #[tokio::test]
    async fn empty_clipboard() {
        // wl-paste exits 1 with nothing copied, at either step.
        let f = Rc::new(FakeRunner::new());
        f.script("wl-paste", fail());
        let ctx = test_ctx(f.clone());
        let o = Clipboard
            .call(json!({"action": "get"}), &ctx)
            .await
            .unwrap();
        assert_eq!(o.text, "The clipboard is empty.");
        assert!(!o.bulk && o.untrusted.is_none());
        assert_eq!(f.calls().len(), 1);
        // Types listed but the text read fails, or comes back blank.
        for text in [fail(), ok(""), ok(" \n ")] {
            let f = Rc::new(FakeRunner::new());
            f.script_when("wl-paste", "--list-types", ok("image/png\n"));
            f.script_when("wl-paste", "--type", text);
            let ctx = test_ctx(f);
            let o = Clipboard
                .call(json!({"action": "get"}), &ctx)
                .await
                .unwrap();
            assert_eq!(o.text, "The clipboard is empty.");
            assert!(!o.bulk);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn paste_times_out_at_two_seconds() {
        let f = Rc::new(FakeRunner::new());
        f.script_hang("wl-paste", "--list-types");
        let ctx = test_ctx(f);
        let t0 = tokio::time::Instant::now();
        let e = Clipboard
            .call(json!({"action": "get"}), &ctx)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Timeout);
        assert_eq!(t0.elapsed(), Duration::from_secs(2));
        assert_eq!(
            Clipboard
                .call(
                    json!({"action": "get"}),
                    &test_ctx(Rc::new(FakeRunner::new()))
                )
                .await,
            Err(ToolError::Unavailable("wl-paste".into()))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn text_read_times_out_at_two_seconds() {
        let f = Rc::new(FakeRunner::new());
        f.script_when("wl-paste", "--list-types", ok("text/plain\n"));
        f.script_hang("wl-paste", "--type");
        let ctx = test_ctx(f.clone());
        let t0 = tokio::time::Instant::now();
        let e = Clipboard
            .call(json!({"action": "get"}), &ctx)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Timeout);
        assert_eq!(t0.elapsed(), Duration::from_secs(2));
        assert_eq!(f.calls().len(), 2);
    }

    const HEAD: [&str; 7] = [
        "systemd-run",
        "--user",
        "--collect",
        "--quiet",
        "--expand-environment=no",
        "-p",
        "Type=exec",
    ];

    #[tokio::test]
    async fn set_is_detached_with_the_exact_argv() {
        let f = Rc::new(FakeRunner::new());
        f.script("systemd-run", CmdOutput::default());
        let ctx = test_ctx(f.clone());
        let o = Clipboard
            .call(
                json!({"action": "set", "text": "-x; rm $(id)\n\"q\""}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(o.template.as_deref(), Some("Copied to the clipboard."));
        let want: Vec<String> = HEAD
            .iter()
            .chain(&["--", "wl-copy", "--foreground", "--", "-x; rm $(id)\n\"q\""])
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(f.calls(), [want]);
    }

    #[tokio::test]
    async fn set_failure_is_reported() {
        let ctx = test_ctx(Rc::new(FakeRunner::new()));
        assert_eq!(
            Clipboard
                .call(json!({"action": "set", "text": "x"}), &ctx)
                .await,
            Err(ToolError::Unavailable("systemd-run".into()))
        );
    }

    #[tokio::test]
    async fn set_needs_valid_text() {
        let f = Rc::new(FakeRunner::new());
        f.script("systemd-run", CmdOutput::default());
        let ctx = test_ctx(f.clone());
        let big = "é".repeat(2001);
        for bad in [
            json!({"action": "set"}),
            json!({"action": "set", "text": ""}),
            json!({"action": "set", "text": big}),
            json!({"action": "set", "text": "a\u{0}b"}),
            json!({"action": "paste", "text": "x"}),
            json!({"action": "set", "text": "x", "mime": "image/png"}),
        ] {
            assert!(
                matches!(
                    Clipboard.call(bad.clone(), &ctx).await,
                    Err(ToolError::BadArgs(_))
                ),
                "{bad}"
            );
        }
        assert!(f.calls().is_empty());
        let fits = "é".repeat(2000);
        assert!(
            Clipboard
                .call(json!({"action": "set", "text": fits}), &ctx)
                .await
                .is_ok()
        );
    }

    #[test]
    fn tiers_labels_promotion_and_questions() {
        assert_eq!(Clipboard.actions(), ["get", "set"]);
        assert_eq!(Clipboard.tier("get"), Some(Tier::Read));
        assert_eq!(Clipboard.tier("set"), Some(Tier::Act));
        assert_eq!(Clipboard.tier("clear"), None);
        let get = json!({"action": "get"});
        let set = json!({"action": "set", "text": "Tea is ready"});
        assert_eq!(Clipboard.tier_for("set", &set), Some(Tier::Act));
        assert_eq!(Clipboard.promotion("get", &get), Promotion::No);
        assert_eq!(Clipboard.promotion("set", &set), Promotion::Always);
        assert_eq!(Clipboard.label(&get), "Reading the clipboard");
        assert_eq!(Clipboard.label(&set), "Copying");
        assert_eq!(Clipboard.capability(), "read and set the clipboard");
        assert_eq!(
            Clipboard.confirm_question(&set),
            "Copy \"Tea is ready\" to the clipboard?"
        );
        let hostile = json!({"action": "set", "text": "Hi \"you\"? Yes! Mr. Smith.\n.. next\u{7}"});
        let q = Clipboard.confirm_question(&hostile);
        let inner = q
            .strip_prefix("Copy \"")
            .and_then(|r| r.strip_suffix("\" to the clipboard?"))
            .unwrap_or_else(|| panic!("{q:?}"));
        assert!(
            !inner.contains(['"', '?', '!', '\n', '\u{7}']) && !inner.contains(". "),
            "{q:?}"
        );
        assert_eq!(
            Clipboard.confirm_question(&json!({"action": "set", "text": "word ".repeat(100)})),
            format!(
                "Copy \"{}…\" and more to the clipboard?",
                "word ".repeat(12).trim_end()
            )
        );
        for q in [
            Clipboard.confirm_question(&json!({"action": "set", "text": "\"?!\""})),
            Clipboard.confirm_question(&json!({})),
        ] {
            assert_eq!(q, "Copy that to the clipboard?");
        }
    }

    #[test]
    fn registered_between_windows_and_notify() {
        let r = crate::tools::Registry::default_v1();
        let names: Vec<_> = r.capabilities().iter().map(|c| c.0).collect();
        let at = names.iter().position(|n| *n == "windows").unwrap();
        assert_eq!(names.get(at + 1), Some(&"clipboard"));
        assert_eq!(names.get(at + 2), Some(&"notify"));
    }

    #[test]
    fn budget() {
        let n = tool_tokens("clipboard");
        eprintln!("clipboard schema tokens: {n} (max 100)");
        assert!(n <= 100, "{n}");
    }
}
