//! Test-only tools; monod registers them only when `MONO_TEST_TOOLS=1`.

use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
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
        let text = args.get("text").and_then(Value::as_str).unwrap_or("");
        format!("Echo {}", single_line(text, 60))
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let args: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            let Action::Run = args.action;
            let out = ctx
                .run
                .run(&["echo".into(), args.text], Duration::from_secs(2))
                .await?;
            let text = out.stdout.trim();
            Ok(ToolOutput {
                text: if text.is_empty() { "done" } else { text }.into(),
                ..ToolOutput::default()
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
