//! Test-only tools; monod registers them only when `MONO_TEST_TOOLS=1`.

use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::safety::Promotion;
use crate::text::single_line;

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Run,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    /// Always `run`.
    action: Action,
    /// Text to echo.
    text: String,
}

/// Confirm-tier tool that runs `echo <text>` through the command runner, so tests can
/// see whether a confirmed action ran.
#[derive(Debug, Clone, Copy)]
pub struct EchoConfirm;

impl Tool for EchoConfirm {
    fn name(&self) -> &'static str {
        "echo_confirm"
    }

    fn description(&self) -> &'static str {
        "Test tool: echoes text after the user confirms."
    }

    fn capability(&self) -> &'static str {
        "echo text back after the user confirms (a test tool)"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["run"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        (action == "run").then_some(Tier::Confirm)
    }

    fn label(&self, args: &Value) -> String {
        echo_label(args)
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(echo(args, ctx))
    }
}

fn parse(args: Value) -> Result<String, ToolError> {
    let args: Args = serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
    let Action::Run = args.action;
    Ok(args.text)
}

fn echo_label(args: &Value) -> String {
    let text = args.get("text").and_then(Value::as_str).unwrap_or("");
    format!("Echo {}", single_line(text, 60))
}

/// Runs `echo <text>` through the command runner.
async fn echo(args: Value, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
    let text = parse(args)?;
    let out = ctx
        .run
        .run(&["echo".into(), text], Duration::from_secs(2))
        .await?;
    let text = out.stdout.trim();
    Ok(ToolOutput {
        text: if text.is_empty() { "done" } else { text }.into(),
        ..ToolOutput::default()
    })
}

/// Act-tier tool that taint always promotes; runs `echo <text>` like [`EchoConfirm`].
#[derive(Debug, Clone, Copy)]
pub struct EchoAct;

impl Tool for EchoAct {
    fn name(&self) -> &'static str {
        "echo_act"
    }

    fn description(&self) -> &'static str {
        "Test tool: echoes text."
    }

    fn capability(&self) -> &'static str {
        "echo text back (a test tool)"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["run"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        (action == "run").then_some(Tier::Act)
    }

    fn label(&self, args: &Value) -> String {
        echo_label(args)
    }

    fn promotion(&self, _action: &str, _args: &Value) -> Promotion {
        Promotion::Always
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(echo(args, ctx))
    }
}

/// Read-tier tool that returns its `text` as a web page (bulk outside text from `web:test`).
#[derive(Debug, Clone, Copy)]
pub struct EchoPage;

impl Tool for EchoPage {
    fn name(&self) -> &'static str {
        "echo_page"
    }

    fn description(&self) -> &'static str {
        "Test tool: returns text as a web page."
    }

    fn capability(&self) -> &'static str {
        "read a test page (a test tool)"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["run"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        (action == "run").then_some(Tier::Read)
    }

    fn label(&self, _args: &Value) -> String {
        "Reading the test page".into()
    }

    fn call<'a>(&'a self, args: Value, _ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move { Ok(ToolOutput::bulk_from("web:test", parse(args)?)) })
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ScreenAction {
    Describe,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ScreenArgs {
    /// Always `describe`.
    action: ScreenAction,
}

/// 1x1 PNG handed on as the screenshot.
const PIXEL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

/// Read-tier stand-in for `screen.describe`: what the real tool returns (bulk text from
/// `screen` plus an image for the next request) without running `grim`.
#[derive(Debug, Clone, Copy)]
pub struct EchoScreen;

impl Tool for EchoScreen {
    fn name(&self) -> &'static str {
        "echo_screen"
    }

    fn description(&self) -> &'static str {
        "Test tool: returns a screenshot."
    }

    fn capability(&self) -> &'static str {
        "look at a test screenshot (a test tool)"
    }

    fn schema(&self) -> Value {
        args_schema::<ScreenArgs>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["describe"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        (action == "describe").then_some(Tier::Read)
    }

    fn label(&self, _args: &Value) -> String {
        "Looking at the test screen".into()
    }

    fn call<'a>(&'a self, args: Value, _ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let a: ScreenArgs =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            let ScreenAction::Describe = a.action;
            Ok(ToolOutput {
                image: Some(PIXEL.into()),
                ..ToolOutput::bulk_from("screen", "Screenshot of DP-1 attached.")
            })
        })
    }
}

/// Records its name in `log` on [`Tool::shutdown`], failing after when `fail`.
#[cfg(test)]
pub(crate) struct ShutdownProbe {
    pub log: std::rc::Rc<std::cell::RefCell<Vec<&'static str>>>,
    pub name: &'static str,
    pub fail: bool,
    /// Never finishes shutting down.
    pub hang: bool,
}

#[cfg(test)]
impl Tool for ShutdownProbe {
    fn name(&self) -> &'static str {
        self.name
    }
    fn description(&self) -> &'static str {
        "Test tool."
    }
    fn capability(&self) -> &'static str {
        "test shutdown"
    }
    fn schema(&self) -> Value {
        serde_json::json!({"type": "object"})
    }
    fn actions(&self) -> &'static [&'static str] {
        &[]
    }
    fn tier(&self, _: &str) -> Option<Tier> {
        None
    }
    fn label(&self, _: &Value) -> String {
        String::new()
    }
    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async { Ok(ToolOutput::default()) })
    }
    fn end_conversation(&self) {
        self.log.borrow_mut().push("end");
    }
    fn shutdown<'a>(&'a self, _: &'a ToolCtx) -> ToolFuture<'a> {
        self.log.borrow_mut().push(self.name);
        let (fail, hang) = (self.fail, self.hang);
        Box::pin(async move {
            if hang {
                std::future::pending::<()>().await;
            }
            if fail {
                Err(ToolError::Failed("probe".into()))
            } else {
                Ok(ToolOutput::default())
            }
        })
    }
}
