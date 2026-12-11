//! `notify` tool: a desktop notification through `notify-send`.

use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::safety::Promotion;
use crate::text::{quoted, single_line};

/// Longest title, in characters.
const TITLE_MAX: usize = 80;
/// Longest body, in characters.
const BODY_MAX: usize = 300;
/// Longest body quoted in a confirm question.
const QUOTE_MAX: usize = 60;
/// `notify-send` can stall for about 25 s without a notification daemon.
const TIMEOUT: Duration = Duration::from_secs(5);
/// Title used when the model gives none.
const DEFAULT_TITLE: &str = "mono";

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Send,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    // The only action; parsing it rejects any other.
    #[allow(dead_code)]
    action: Action,
    /// Up to 80 characters.
    title: Option<String>,
    /// Up to 300 characters.
    body: String,
}

/// The notification's title (default [`DEFAULT_TITLE`]) and body, within their limits.
fn parse(args: Value) -> Result<(String, String), ToolError> {
    let a: Args = serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
    let bad = |m: &str| Err(ToolError::BadArgs(m.into()));
    // A NUL can't go in argv.
    if a.body.contains('\0') || a.title.as_deref().is_some_and(|t| t.contains('\0')) {
        return bad("text can't contain a NUL character");
    }
    if a.body.trim().is_empty() {
        return bad("`body` is empty");
    }
    if a.body.chars().count() > BODY_MAX {
        return bad("`body` is over 300 characters");
    }
    let title = a.title.unwrap_or_default();
    if title.chars().count() > TITLE_MAX {
        return bad("`title` is over 80 characters");
    }
    let title = match title.trim() {
        "" => DEFAULT_TITLE.to_owned(),
        t => t.to_owned(),
    };
    Ok((title, a.body))
}

/// The `notify` tool.
#[derive(Debug, Default)]
pub struct Notify;

impl Tool for Notify {
    fn name(&self) -> &'static str {
        "notify"
    }

    fn description(&self) -> &'static str {
        "Show a desktop notification."
    }

    fn capability(&self) -> &'static str {
        "show a desktop notification"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["send"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        (action == "send").then_some(Tier::Act)
    }

    fn label(&self, _args: &Value) -> String {
        "Sending a notification".into()
    }

    fn confirm_question(&self, args: &Value) -> String {
        let body = args.get("body").and_then(Value::as_str).unwrap_or_default();
        match quoted(body, QUOTE_MAX) {
            None => "Show a notification?".into(),
            Some(q) => format!("Show a notification saying {q}?"),
        }
    }

    // Anything the model wrote could carry outside text, so a tainted turn must ask first.
    fn promotion(&self, _action: &str, _args: &Value) -> Promotion {
        Promotion::Always
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let (title, body) = parse(args)?;
            // Model text is one argv element after `--`; there is no shell.
            let cmd = [
                "notify-send",
                "-a",
                "mono",
                "--expire-time=10000",
                "--",
                &title,
                &body,
            ]
            .map(String::from);
            let out = ctx.run.run(&cmd, TIMEOUT).await.map_err(|e| match e {
                ToolError::Timeout => ToolError::Failed("notify-send timed out".into()),
                e => e,
            })?;
            if out.status != 0 {
                return Err(ToolError::Failed(format!(
                    "notify-send exited {}: {}",
                    out.status,
                    single_line(&out.stderr, 200)
                )));
            }
            let text = "Sent the notification.".to_owned();
            Ok(ToolOutput {
                template: Some(text.clone()),
                text,
                ..ToolOutput::default()
            })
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

    fn rig() -> (Rc<FakeRunner>, ToolCtx) {
        let f = Rc::new(FakeRunner::new());
        f.script("notify-send", CmdOutput::default());
        let ctx = test_ctx(f.clone());
        (f, ctx)
    }

    #[tokio::test]
    async fn argv_is_exact() {
        let (f, ctx) = rig();
        let o = Notify
            .call(
                json!({"action": "send", "title": "Tea", "body": "Ready"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            f.calls(),
            [argv(&[
                "notify-send",
                "-a",
                "mono",
                "--expire-time=10000",
                "--",
                "Tea",
                "Ready"
            ])]
        );
        assert_eq!(o.template.as_deref(), Some("Sent the notification."));
        assert!(!o.bulk && o.untrusted.is_none());
    }

    #[tokio::test]
    async fn default_title_and_blank_title() {
        for title in [json!(null), json!(""), json!("  \n ")] {
            let (f, ctx) = rig();
            Notify
                .call(
                    json!({"action": "send", "title": title, "body": "Hi"}),
                    &ctx,
                )
                .await
                .unwrap();
            assert_eq!(
                f.calls()[0][4..],
                argv(&["--", "mono", "Hi"])[..],
                "{title}"
            );
        }
    }

    #[tokio::test]
    async fn hostile_text_stays_one_element_after_dashes() {
        let (f, ctx) = rig();
        Notify
            .call(
                json!({"action": "send", "title": "--help", "body": "-x; rm"}),
                &ctx,
            )
            .await
            .unwrap();
        let c = &f.calls()[0];
        assert_eq!(c.len(), 7, "{c:?}");
        assert_eq!(c[4], "--");
        assert_eq!((c[5].as_str(), c[6].as_str()), ("--help", "-x; rm"));
        let (f, ctx) = rig();
        let body = "a \"b\"\n$(touch x) `y` ${HOME}";
        Notify
            .call(json!({"action": "send", "body": body}), &ctx)
            .await
            .unwrap();
        assert_eq!(f.calls()[0][6], body);
    }

    #[tokio::test]
    async fn limits_are_bad_args() {
        let (f, ctx) = rig();
        let long = |n: usize| "é".repeat(n);
        assert!(
            Notify
                .call(json!({"action": "send", "body": long(300)}), &ctx)
                .await
                .is_ok()
        );
        assert!(
            Notify
                .call(
                    json!({"action": "send", "title": long(80), "body": "x"}),
                    &ctx
                )
                .await
                .is_ok()
        );
        let before = f.calls().len();
        for bad in [
            json!({"action": "send", "body": long(301)}),
            json!({"action": "send", "title": long(81), "body": "x"}),
            json!({"action": "send", "body": ""}),
            json!({"action": "send", "body": "a\u{0}b"}),
            json!({"action": "send", "title": "a\u{0}", "body": "x"}),
            json!({"action": "send", "body": " \n "}),
            json!({"action": "send"}),
            json!({"action": "shout", "body": "x"}),
            json!({"action": "send", "body": "x", "urgency": "critical"}),
        ] {
            assert!(
                matches!(
                    Notify.call(bad.clone(), &ctx).await,
                    Err(ToolError::BadArgs(_))
                ),
                "{bad}"
            );
        }
        assert_eq!(f.calls().len(), before, "a bad call must not spawn");
    }

    #[tokio::test]
    async fn failures() {
        let f = Rc::new(FakeRunner::new());
        let ctx = test_ctx(f.clone());
        let args = json!({"action": "send", "body": "x"});
        assert_eq!(
            Notify.call(args.clone(), &ctx).await,
            Err(ToolError::Unavailable("notify-send".into()))
        );
        f.script(
            "notify-send",
            CmdOutput {
                status: 1,
                stderr: "no bus\n".into(),
                ..CmdOutput::default()
            },
        );
        assert!(matches!(
            Notify.call(args, &ctx).await,
            Err(ToolError::Failed(_))
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn timeout_becomes_failed() {
        let f = Rc::new(FakeRunner::new());
        f.script_hang("notify-send", "hang");
        let ctx = test_ctx(f);
        let t0 = tokio::time::Instant::now();
        let e = Notify
            .call(json!({"action": "send", "body": "hang"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(e, ToolError::Failed(_)), "{e:?}");
        assert_eq!(t0.elapsed(), Duration::from_secs(5));
    }

    #[test]
    fn tiers_labels_and_questions() {
        assert_eq!(Notify.actions(), ["send"]);
        assert_eq!(Notify.tier("send"), Some(Tier::Act));
        assert_eq!(Notify.tier("shout"), None);
        let a = json!({"action": "send", "body": "x"});
        assert_eq!(Notify.tier_for("send", &a), Some(Tier::Act));
        assert_eq!(Notify.promotion("send", &a), Promotion::Always);
        assert_eq!(Notify.label(&a), "Sending a notification");
        assert_eq!(Notify.capability(), "show a desktop notification");
        assert_eq!(
            Notify.confirm_question(&json!({"action": "send", "body": "Tea is ready"})),
            "Show a notification saying \"Tea is ready\"?"
        );
        // 60 chars of "word " cut at a word edge, then the ellipsis and " and more".
        let long = json!({"action": "send", "body": "word ".repeat(40)});
        assert_eq!(
            Notify.confirm_question(&long),
            format!(
                "Show a notification saying \"{}…\" and more?",
                "word ".repeat(12).trim_end()
            )
        );
        let hostile =
            json!({"action": "send", "body": "Hi \"you\"? Yes! Mr. Smith.\n.. next\u{7}"});
        let q = Notify.confirm_question(&hostile);
        let inner = q
            .strip_prefix("Show a notification saying \"")
            .and_then(|r| r.strip_suffix("\"?"))
            .unwrap_or_else(|| panic!("{q:?}"));
        assert!(
            !inner.contains(['"', '?', '!', '\n', '\u{7}']) && !inner.contains(". "),
            "{q:?}"
        );
        assert_eq!(
            Notify.confirm_question(&json!({"action": "send", "body": "\"?!\""})),
            "Show a notification?"
        );
        let cut = Notify.confirm_question(&json!({"action": "send", "body": "a. ".repeat(80)}));
        assert!(
            cut.ends_with("…\" and more?") && !cut[..cut.len() - 1].contains(['?', '!']),
            "{cut}"
        );
        assert_eq!(Notify.confirm_question(&json!({})), "Show a notification?");
    }

    #[test]
    fn registered_after_clipboard() {
        let r = crate::tools::Registry::default_v1();
        let names: Vec<_> = r.capabilities().iter().map(|c| c.0).collect();
        let at = names.iter().position(|n| *n == "clipboard").unwrap();
        assert_eq!(names.get(at + 1), Some(&"notify"));
    }

    #[test]
    fn budget() {
        let n = tool_tokens("notify");
        eprintln!("notify schema tokens: {n} (max 110)");
        assert!(n <= 110, "{n}");
    }
}
