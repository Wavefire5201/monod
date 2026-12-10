//! `timer` tool: timers and reminders as transient systemd user timers.

use std::path::PathBuf;
use std::time::Duration;

use jiff::Zoned;
use jiff::civil::{Date, Time};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::apps::clean;
use super::{CmdOutput, Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};

/// Wall-clock limit per spawned command.
const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SECONDS: u32 = 86_400;
const LABEL_MAX: usize = 60;
const DEFAULT_LABEL: &str = "Timer";
/// Unit-name prefix; also the `list-timers` glob stem.
const PREFIX: &str = "mono-timer-";
/// Timers listed at most (one `systemctl show` each).
const LIST_MAX: usize = 10;

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    // Start a timer or reminder; needs `seconds` or `at`.
    Set,
    // Say which timers are pending.
    List,
    // Stop a pending timer.
    Cancel,
}

/// Flat arguments as the model sends them.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    /// set: start one; list: pending timers; cancel: stop one.
    action: Action,
    /// For set: countdown in seconds. Give this or `at`, not both.
    #[schemars(range(min = 1, max = 86400))]
    seconds: Option<u32>,
    /// For set: clock time today or tomorrow, 24-hour "HH:MM". Give this or `seconds`.
    at: Option<String>,
    // One line: a doc comment's line break would reach the schema.
    #[schemars(
        description = "For set: what the timer is for; omit when no purpose was given; never the \
                       duration or the word timer. At most 60 characters."
    )]
    label: Option<String>,
    /// For cancel: the timer's label or unit name; optional when only one exists.
    id: Option<String>,
    /// For cancel: true cancels every pending timer.
    all: Option<bool>,
}

/// When a new timer fires.
#[derive(Debug, Clone, PartialEq, Eq)]
enum When {
    After(u32),
    At(Time),
}

/// Validated call: only meaningful combinations exist.
#[derive(Debug, PartialEq, Eq)]
enum Call {
    Set { when: When, label: String },
    List,
    Cancel(Option<String>),
    CancelAll,
}

fn bad(msg: &str) -> ToolError {
    ToolError::BadArgs(msg.into())
}

/// Labels that only name the timer itself; they mean no label.
const NO_LABEL: &[&str] = &[
    "timer",
    "a timer",
    "the timer",
    "my timer",
    "reminder",
    "a reminder",
    "the reminder",
    "my reminder",
];

/// Model text reduced to letters, digits, spaces and `-'.,`; capped; never empty.
fn sanitize(raw: &str) -> String {
    let kept: String = clean(raw)
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '\'' | '.' | ','))
        .collect();
    let label: String = kept
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(LABEL_MAX)
        .collect();
    let label = label.trim().to_string();
    if label.is_empty() || NO_LABEL.contains(&label.to_lowercase().as_str()) {
        DEFAULT_LABEL.into()
    } else {
        label
    }
}

/// Parses 24-hour "H:MM" or "HH:MM".
fn parse_at(s: &str) -> Result<Time, ToolError> {
    let err = || bad("`at` must be 24-hour HH:MM, 00:00 to 23:59");
    let (h, m) = s.trim().split_once(':').ok_or_else(err)?;
    let digits = |p: &str, n: std::ops::RangeInclusive<usize>| {
        n.contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit())
    };
    if !digits(h, 1..=2) || !digits(m, 2..=2) {
        return Err(err());
    }
    let (h, m): (i8, i8) = (h.parse().map_err(|_| err())?, m.parse().map_err(|_| err())?);
    Time::new(h, m, 0, 0).map_err(|_| err())
}

impl Args {
    fn validate(self) -> Result<Call, ToolError> {
        let Self {
            action,
            seconds,
            at,
            label,
            id,
            all,
        } = self;
        let all = all == Some(true);
        if all && action != Action::Cancel {
            return Err(bad("`all` is only for action=cancel"));
        }
        match action {
            Action::Set => {
                if id.is_some() {
                    return Err(bad("`id` is only for action=cancel"));
                }
                let when = match (seconds, at) {
                    (Some(_), Some(_)) => return Err(bad("give `seconds` or `at`, not both")),
                    (None, None) => return Err(bad("set needs `seconds` or `at`")),
                    (Some(s @ 1..=MAX_SECONDS), None) => When::After(s),
                    (Some(_), None) => return Err(bad("`seconds` must be 1 to 86400")),
                    (None, Some(a)) => When::At(parse_at(&a)?),
                };
                let label = sanitize(label.as_deref().unwrap_or_default());
                Ok(Call::Set { when, label })
            }
            Action::List | Action::Cancel => {
                if seconds.is_some() || at.is_some() || label.is_some() {
                    return Err(bad("only action=set takes `seconds`, `at` or `label`"));
                }
                if action == Action::List {
                    if id.is_some() {
                        return Err(bad("`id` is only for action=cancel"));
                    }
                    return Ok(Call::List);
                }
                let id = id.map(|i| clean(&i)).filter(|i| !i.is_empty());
                match (all, id) {
                    (true, Some(_)) => Err(bad("give `id` or `all`, not both")),
                    (true, None) => Ok(Call::CancelAll),
                    (false, id) => Ok(Call::Cancel(id)),
                }
            }
        }
    }
}

/// The timer tool.
#[derive(Debug, Clone)]
pub struct Timer {
    /// Absolute path of `monoctl`, run when a timer fires.
    monoctl: PathBuf,
}

impl Timer {
    /// Timer whose fired units run `monoctl`.
    #[must_use]
    pub fn new(monoctl: PathBuf) -> Self {
        Self { monoctl }
    }

    /// `monoctl` next to the running binary.
    #[must_use]
    pub fn from_env() -> Self {
        let dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(PathBuf::from))
            .unwrap_or_default();
        Self::new(dir.join("monoctl"))
    }
}

/// One `list-timers` JSON row.
#[derive(Deserialize)]
struct Row {
    unit: String,
    /// Next elapse, unix microseconds; absent or 0 when none.
    next: Option<i64>,
}

/// A pending timer as `systemctl` reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Pending {
    /// Unit name without `.timer`.
    name: String,
    label: String,
    /// Next elapse, unix seconds.
    next: i64,
}

/// "10 minutes", "1 hour and 30 minutes" (as hermes-wake's `spoken_time`).
fn spoken_duration(secs: u32) -> String {
    let parts = [
        (secs / 3600, "hour"),
        (secs % 3600 / 60, "minute"),
        (secs % 60, "second"),
    ];
    let words: Vec<String> = parts
        .iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, u)| format!("{n} {u}{}", if *n == 1 { "" } else { "s" }))
        .collect();
    if words.is_empty() {
        "0 seconds".into()
    } else {
        words.join(" and ")
    }
}

/// "3 PM", "3:30 PM", "12:05 AM".
fn spoken_clock(t: Time) -> String {
    let h = match t.hour() % 12 {
        0 => 12,
        h => h,
    };
    let ampm = if t.hour() < 12 { "AM" } else { "PM" };
    match t.minute() {
        0 => format!("{h} {ampm}"),
        m => format!("{h}:{m:02} {ampm}"),
    }
}

/// Next local occurrence of `t` strictly after `now`; DST gaps resolve compatibly.
fn next_occurrence(now: &Zoned, t: Time) -> Result<Zoned, ToolError> {
    let on = |d: Date| {
        d.to_datetime(t)
            .to_zoned(now.time_zone().clone())
            .map_err(|e| ToolError::Failed(format!("time: {e}")))
    };
    let today = on(now.date())?;
    if today.timestamp() > now.timestamp() {
        return Ok(today);
    }
    let tomorrow = now
        .date()
        .tomorrow()
        .map_err(|e| ToolError::Failed(format!("time: {e}")))?;
    on(tomorrow)
}

/// Runs a command; a non-zero exit is a failure whose stderr goes to the log payload.
async fn run(ctx: &ToolCtx, argv: &[String]) -> Result<CmdOutput, ToolError> {
    let out = ctx.run.run(argv, TIMEOUT).await?;
    if out.status == 0 {
        Ok(out)
    } else {
        let prog = argv.first().map_or("command", String::as_str);
        Err(ToolError::Failed(format!(
            "{prog} exited {}: {}",
            out.status,
            out.stderr.trim()
        )))
    }
}

fn argv(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| (*s).to_string()).collect()
}

fn upper_first(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
}

/// Spoken `when` for a pending timer: "in 4 minutes", "at 3 PM", "tomorrow at 3 PM".
fn spoken_when(now: &Zoned, next: i64) -> String {
    let left = next - now.timestamp().as_second();
    if left < 3600 {
        return match u32::try_from(left.max(0)) {
            Ok(0) | Err(_) => "any moment now".into(),
            Ok(l) if l < 60 => format!("in {}", spoken_duration(l)),
            Ok(l) => format!("in {}", spoken_duration(l.div_ceil(60) * 60)),
        };
    }
    let Ok(ts) = jiff::Timestamp::from_second(next) else {
        return "later".into();
    };
    let z = ts.to_zoned(now.time_zone().clone());
    let clock = spoken_clock(z.time());
    if z.date() == now.date() {
        format!("at {clock}")
    } else {
        format!("tomorrow at {clock}")
    }
}

impl Timer {
    async fn set(&self, when: &When, label: &str, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let ctl = self.monoctl.to_string_lossy().into_owned();
        // Specifiers and `$VAR` are expanded in unit command lines; refuse paths that would trip them.
        if !ctx.run.exists(&ctl) || ctl.contains(['%', '$']) {
            return Err(ToolError::Unavailable("monoctl".into()));
        }
        let now = (ctx.clock)();
        let (trigger, said) = match when {
            When::After(s) => (
                format!("--on-active={s}s"),
                format!("set for {}", spoken_duration(*s)),
            ),
            When::At(t) => {
                let at = next_occurrence(&now, *t)?;
                let dt = at.datetime();
                (
                    format!(
                        "--on-calendar={:04}-{:02}-{:02} {:02}:{:02}:00",
                        dt.year(),
                        dt.month(),
                        dt.day(),
                        dt.hour(),
                        dt.minute()
                    ),
                    format!("set for {}", spoken_clock(at.time())),
                )
            }
        };
        let unit = format!("{PREFIX}{}", now.timestamp().as_millisecond());
        // monoctl notifies and announces itself: systemd-run runs one command and there is no shell.
        let cmd = vec![
            "systemd-run".to_string(),
            "--user".into(),
            format!("--unit={unit}"),
            format!("--description=mono:{label}"),
            trigger,
            "--timer-property=AccuracySec=1s".into(),
            "--expand-environment=no".into(),
            "--".into(),
            ctl,
            "announce".into(),
            "--notify".into(),
            label.into(),
            upper_first(&format!("{label} is done.")),
        ];
        run(ctx, &cmd).await?;
        let template = match (when, label) {
            (When::At(_), _) => format!("Reminder {said}."),
            (_, DEFAULT_LABEL) => format!("Timer {said}."),
            _ => format!("Timer for {label} {said}."),
        };
        Ok(ToolOutput {
            text: template.clone(),
            template: Some(template),
            ..ToolOutput::default()
        })
    }

    /// Every pending timer's unit name (no `.timer`) and next elapse, soonest first.
    async fn pending_units(&self, ctx: &ToolCtx) -> Result<Vec<(String, i64)>, ToolError> {
        let glob = format!("{PREFIX}*");
        let out = run(
            ctx,
            &argv(&[
                "systemctl",
                "--user",
                "list-timers",
                &glob,
                "--all",
                "--output=json",
            ]),
        )
        .await?;
        let rows: Vec<Row> = serde_json::from_str(out.stdout.trim())
            .map_err(|e| ToolError::Failed(format!("list-timers json: {e}")))?;
        let mut found: Vec<(String, i64)> = rows
            .into_iter()
            .filter_map(|r| {
                let name = r.unit.strip_suffix(".timer")?.to_string();
                let next = r.next.filter(|n| *n > 0)? / 1_000_000;
                name.starts_with(PREFIX).then_some((name, next))
            })
            .collect();
        found.sort_by_key(|(_, n)| *n);
        Ok(found)
    }

    /// Pending timers with labels, soonest first, at most [`LIST_MAX`].
    async fn pending(&self, ctx: &ToolCtx) -> Result<Vec<Pending>, ToolError> {
        let mut found = self.pending_units(ctx).await?;
        found.truncate(LIST_MAX);
        if found.is_empty() {
            return Ok(Vec::new());
        }
        let mut cmd = argv(&[
            "systemctl",
            "--user",
            "show",
            "-p",
            "Id",
            "-p",
            "Description",
        ]);
        cmd.extend(found.iter().map(|(n, _)| format!("{n}.timer")));
        let shown = run(ctx, &cmd).await?.stdout;
        let label_of = |name: &str| {
            let id = format!("Id={name}.timer");
            shown
                .split("\n\n")
                .find(|b| b.lines().any(|l| l == id))
                .and_then(|b| b.lines().find_map(|l| l.strip_prefix("Description=mono:")))
                .map_or_else(|| DEFAULT_LABEL.to_string(), sanitize)
        };
        Ok(found
            .into_iter()
            .map(|(name, next)| Pending {
                label: label_of(&name),
                name,
                next,
            })
            .collect())
    }

    async fn list(&self, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let pending = self.pending(ctx).await?;
        let now = (ctx.clock)();
        let text = match pending.as_slice() {
            [] => "You have no timers.".to_string(),
            all => {
                let items: Vec<String> = all
                    .iter()
                    .map(|p| format!("{} {}", p.label, spoken_when(&now, p.next)))
                    .collect();
                let n = all.len();
                format!(
                    "You have {n} timer{}: {}.",
                    if n == 1 { "" } else { "s" },
                    items.join(", ")
                )
            }
        };
        Ok(ToolOutput {
            template: Some(text.clone()),
            text,
            ..ToolOutput::default()
        })
    }

    async fn cancel(&self, id: Option<&str>, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let pending = self.pending(ctx).await?;
        let mut several = false;
        let target = match id {
            None => match pending.as_slice() {
                [] => return Err(ToolError::NotFound("any timers".into())),
                [one] => one,
                _ => return Err(bad("several timers are pending; ask which one to cancel")),
            },
            Some(id) => {
                let want = id.to_lowercase();
                let want = want.strip_suffix(".timer").unwrap_or(&want);
                let mut hits = pending
                    .iter()
                    .filter(|p| p.name == want || p.label.to_lowercase() == want);
                let Some(first) = hits.next() else {
                    return Err(ToolError::NotFound(format!("a timer called {id}")));
                };
                // Same label several times: the soonest (the list is sorted), and say which.
                several = hits.next().is_some();
                first
            }
        };
        run(
            ctx,
            &argv(&[
                "systemctl",
                "--user",
                "stop",
                &format!("{}.timer", target.name),
            ]),
        )
        .await?;
        let what = if target.label == DEFAULT_LABEL {
            "the timer".to_string()
        } else {
            format!("the {} timer", target.label)
        };
        let said = if several {
            let due = spoken_when(&(ctx.clock)(), target.next);
            let due = due
                .strip_prefix("any")
                .map_or(due.clone(), |r| format!("due any{r}"));
            let due = if due.starts_with("due") {
                due
            } else {
                format!("due {due}")
            };
            format!("Cancelled {what} {due}.")
        } else {
            format!("Cancelled {what}.")
        };
        Ok(ToolOutput {
            template: Some(said.clone()),
            text: said,
            ..ToolOutput::default()
        })
    }

    async fn cancel_all(&self, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let units = self.pending_units(ctx).await?;
        if units.is_empty() {
            return Err(ToolError::NotFound("any timers".into()));
        }
        let mut cmd = argv(&["systemctl", "--user", "stop"]);
        cmd.extend(units.iter().map(|(n, _)| format!("{n}.timer")));
        run(ctx, &cmd).await?;
        let said = match units.len() {
            1 => "Cancelled 1 timer.".to_string(),
            n => format!("Cancelled {n} timers."),
        };
        Ok(ToolOutput {
            template: Some(said.clone()),
            text: said,
            ..ToolOutput::default()
        })
    }
}

impl Tool for Timer {
    fn name(&self) -> &'static str {
        "timer"
    }

    fn description(&self) -> &'static str {
        "Set, list or cancel timers and reminders; a timer speaks up when it is done."
    }

    fn capability(&self) -> &'static str {
        "set, list and cancel timers and reminders"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["set", "list", "cancel"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        match action {
            "list" => Some(Tier::Read),
            "set" | "cancel" => Some(Tier::Act),
            _ => None,
        }
    }

    fn label(&self, args: &Value) -> String {
        match args.get("action").and_then(Value::as_str) {
            Some("list") => "Checking timers",
            Some("cancel") => "Cancelling a timer",
            _ => "Setting a timer",
        }
        .into()
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let args: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            match args.validate()? {
                Call::Set { when, label } => self.set(&when, &label, ctx).await,
                Call::List => self.list(ctx).await,
                Call::Cancel(id) => self.cancel(id.as_deref(), ctx).await,
                Call::CancelAll => self.cancel_all(ctx).await,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Paths};
    use crate::tools::FakeRunner;
    use serde_json::json;
    use std::rc::Rc;

    const CTL: &str = "/opt/mono/monoctl";

    fn ctx_at(fake: &Rc<FakeRunner>, now: &Zoned) -> ToolCtx {
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k".into(),
            runtime: "/r".into(),
        };
        ToolCtx::new(fake.clone(), Rc::new(Config::default()), Rc::new(paths))
            .unwrap()
            .with_fixed_clock(now.clone())
    }

    fn at(h: i8, m: i8) -> Zoned {
        jiff::civil::date(2026, 12, 10)
            .at(h, m, 0, 0)
            .in_tz("UTC")
            .unwrap()
    }

    fn out(stdout: &str) -> CmdOutput {
        CmdOutput {
            status: 0,
            stdout: stdout.into(),
            stderr: String::new(),
        }
    }

    fn fake() -> Rc<FakeRunner> {
        let f = Rc::new(FakeRunner::new());
        f.set_exists(CTL);
        f.script("systemd-run", out(""));
        f.script("systemctl", out(""));
        f
    }

    async fn go(f: &Rc<FakeRunner>, now: &Zoned, args: Value) -> Result<ToolOutput, ToolError> {
        Timer::new(CTL.into()).call(args, &ctx_at(f, now)).await
    }

    fn run_args(f: &FakeRunner) -> Vec<String> {
        f.calls()
            .into_iter()
            .find(|c| c[0] == "systemd-run")
            .expect("systemd-run was called")
    }

    #[tokio::test]
    async fn seconds_timer_argv_and_template() {
        let f = fake();
        let o = go(
            &f,
            &at(14, 0),
            json!({"action":"set","seconds":600,"label":"tea"}),
        )
        .await
        .unwrap();
        assert_eq!(
            o.template.as_deref(),
            Some("Timer for tea set for 10 minutes.")
        );
        let a = run_args(&f);
        let ms = at(14, 0).timestamp().as_millisecond();
        assert_eq!(
            a,
            [
                "systemd-run",
                "--user",
                &format!("--unit=mono-timer-{ms}"),
                "--description=mono:tea",
                "--on-active=600s",
                "--timer-property=AccuracySec=1s",
                "--expand-environment=no",
                "--",
                CTL,
                "announce",
                "--notify",
                "tea",
                "Tea is done.",
            ]
        );
    }

    #[tokio::test]
    async fn label_naming_the_timer_itself_is_no_label() {
        for label in [
            "timer",
            "Timer",
            "TIMER",
            "a timer",
            "reminder",
            " the timer ",
        ] {
            let f = fake();
            let o = go(
                &f,
                &at(14, 0),
                json!({"action":"set","seconds":180,"label":label}),
            )
            .await
            .unwrap();
            assert_eq!(
                o.template.as_deref(),
                Some("Timer set for 3 minutes."),
                "{label}"
            );
            let a = run_args(&f);
            assert_eq!(a[a.len() - 1], "Timer is done.", "{label}");
            assert!(a.contains(&"--description=mono:Timer".to_string()), "{a:?}");
        }
    }

    #[tokio::test]
    async fn default_label_is_timer() {
        let f = fake();
        let o = go(&f, &at(14, 0), json!({"action":"set","seconds":90}))
            .await
            .unwrap();
        assert_eq!(
            o.template.as_deref(),
            Some("Timer set for 1 minute and 30 seconds.")
        );
        let a = run_args(&f);
        assert_eq!(a[a.len() - 1], "Timer is done.");
        assert!(a.contains(&"--description=mono:Timer".to_string()));
    }

    #[tokio::test]
    async fn at_picks_next_occurrence() {
        let f = fake();
        let o = go(&f, &at(14, 0), json!({"action":"set","at":"15:00"}))
            .await
            .unwrap();
        assert_eq!(o.template.as_deref(), Some("Reminder set for 3 PM."));
        assert!(run_args(&f).contains(&"--on-calendar=2026-12-10 15:00:00".to_string()));

        let f = fake();
        go(&f, &at(16, 0), json!({"action":"set","at":"15:00"}))
            .await
            .unwrap();
        assert!(run_args(&f).contains(&"--on-calendar=2026-12-11 15:00:00".to_string()));

        // Equal to now means tomorrow.
        let f = fake();
        let o = go(&f, &at(15, 30), json!({"action":"set","at":"15:30"}))
            .await
            .unwrap();
        assert_eq!(o.template.as_deref(), Some("Reminder set for 3:30 PM."));
        assert!(run_args(&f).contains(&"--on-calendar=2026-12-11 15:30:00".to_string()));
    }

    #[tokio::test]
    async fn at_edges_and_spoken_clock() {
        let f = fake();
        let o = go(&f, &at(1, 0), json!({"action":"set","at":"00:05"}))
            .await
            .unwrap();
        assert_eq!(o.template.as_deref(), Some("Reminder set for 12:05 AM."));
        let o = go(&f, &at(1, 0), json!({"action":"set","at":"12:00"}))
            .await
            .unwrap();
        assert_eq!(o.template.as_deref(), Some("Reminder set for 12 PM."));
        for bad_at in ["24:00", "7", "12:60", "ab:cd", "12:5", "", "1:2:3", "+1:00"] {
            let r = go(&f, &at(1, 0), json!({"action":"set","at":bad_at})).await;
            assert!(matches!(r, Err(ToolError::BadArgs(_))), "{bad_at}");
        }
    }

    #[tokio::test]
    async fn dst_gap_uses_compatible_time() {
        let now = jiff::civil::date(2026, 3, 8)
            .at(0, 30, 0, 0)
            .in_tz("America/Chicago")
            .unwrap();
        let f = fake();
        let o = go(&f, &now, json!({"action":"set","at":"02:30"}))
            .await
            .unwrap();
        assert!(run_args(&f).contains(&"--on-calendar=2026-03-08 03:30:00".to_string()));
        assert_eq!(o.template.as_deref(), Some("Reminder set for 3:30 AM."));
    }

    #[tokio::test]
    async fn bad_args() {
        let f = fake();
        let now = at(14, 0);
        for args in [
            json!({"action":"set","seconds":60,"at":"15:00"}),
            json!({"action":"set"}),
            json!({"action":"set","seconds":0}),
            json!({"action":"set","seconds":86401}),
            json!({"action":"set","seconds":5,"id":"x"}),
            json!({"action":"list","seconds":5}),
            json!({"action":"list","id":"x"}),
            json!({"action":"cancel","label":"x"}),
            json!({"action":"set","seconds":5,"bogus":1}),
            json!({"action":"nap"}),
        ] {
            let r = go(&f, &now, args.clone()).await;
            assert!(matches!(r, Err(ToolError::BadArgs(_))), "{args}");
        }
        assert!(f.calls().is_empty());
    }

    #[tokio::test]
    async fn label_stays_one_element_and_is_sanitized() {
        let f = fake();
        go(
            &f,
            &at(14, 0),
            json!({"action":"set","seconds":5,"label":"a;b"}),
        )
        .await
        .unwrap();
        let a = run_args(&f);
        assert!(a.contains(&"--description=mono:ab".to_string()), "{a:?}");
        assert_eq!(
            a.iter().filter(|s| s.to_lowercase().contains("ab")).count(),
            3
        );

        let f = fake();
        go(
            &f,
            &at(14, 0),
            json!({"action":"set","seconds":5,"label":"50% $HOME `x`"}),
        )
        .await
        .unwrap();
        let a = run_args(&f);
        assert!(
            a.iter().all(|s| !s.contains('%') && !s.contains('$')),
            "{a:?}"
        );
        assert!(
            a.contains(&"--description=mono:50 HOME x".to_string()),
            "{a:?}"
        );

        let f = fake();
        let long = "x".repeat(200);
        go(
            &f,
            &at(14, 0),
            json!({"action":"set","seconds":5,"label":long}),
        )
        .await
        .unwrap();
        let d = run_args(&f)
            .into_iter()
            .find(|s| s.starts_with("--description="))
            .unwrap();
        assert_eq!(d.len(), "--description=mono:".len() + 60);

        let f = fake();
        go(
            &f,
            &at(14, 0),
            json!({"action":"set","seconds":5,"label":";;;"}),
        )
        .await
        .unwrap();
        assert!(run_args(&f).contains(&"--description=mono:Timer".to_string()));
    }

    #[tokio::test]
    async fn missing_monoctl_is_unavailable() {
        let f = Rc::new(FakeRunner::new());
        f.script("systemd-run", out(""));
        let r = go(&f, &at(14, 0), json!({"action":"set","seconds":5})).await;
        assert_eq!(r, Err(ToolError::Unavailable("monoctl".into())));
        assert!(f.calls().is_empty());
    }

    #[tokio::test]
    async fn systemd_run_failure_is_failed() {
        let f = fake();
        f.script(
            "systemd-run",
            CmdOutput {
                status: 1,
                stdout: String::new(),
                stderr: "boom".into(),
            },
        );
        let r = go(&f, &at(14, 0), json!({"action":"set","seconds":5})).await;
        assert!(matches!(r, Err(ToolError::Failed(_))));
    }

    fn timers_json(now: &Zoned) -> String {
        let t = now.timestamp().as_second();
        let us = |s: i64| (t + s) * 1_000_000;
        json!([
            {"next": us(7200), "unit": "mono-timer-222.timer", "activates": "mono-timer-222.service"},
            {"next": us(240), "unit": "mono-timer-111.timer", "activates": "mono-timer-111.service"},
            {"next": 0, "unit": "mono-timer-333.timer", "activates": "mono-timer-333.service"},
            {"next": us(60), "unit": "other.timer", "activates": "other.service"},
        ])
        .to_string()
    }

    const SHOWN: &str = "Id=mono-timer-111.timer\nDescription=mono:tea\n\n\
                         Id=mono-timer-222.timer\nDescription=mono:laundry\n";

    fn listing(now: &Zoned) -> Rc<FakeRunner> {
        let f = fake();
        f.script_when("systemctl", "list-timers", out(&timers_json(now)));
        f.script_when("systemctl", "show", out(SHOWN));
        f
    }

    #[tokio::test]
    async fn list_speaks_timers() {
        let now = at(13, 0);
        let f = listing(&now);
        let o = go(&f, &now, json!({"action":"list"})).await.unwrap();
        assert_eq!(
            o.template.as_deref(),
            Some("You have 2 timers: tea in 4 minutes, laundry at 3 PM.")
        );
        let calls = f.calls();
        assert_eq!(
            calls[0],
            [
                "systemctl",
                "--user",
                "list-timers",
                "mono-timer-*",
                "--all",
                "--output=json"
            ]
        );
        assert!(calls[1].contains(&"mono-timer-111.timer".to_string()));
        assert!(
            !calls[1]
                .iter()
                .any(|a| a.contains("333") || a == "other.timer")
        );
    }

    #[tokio::test]
    async fn list_tomorrow_and_empty() {
        let now = at(23, 0);
        let f = listing(&now);
        let o = go(&f, &now, json!({"action":"list"})).await.unwrap();
        assert!(o.text.contains("laundry tomorrow at 1 AM"), "{}", o.text);

        let f = fake();
        f.script("systemctl", out("[]"));
        let o = go(&f, &now, json!({"action":"list"})).await.unwrap();
        assert_eq!(o.template.as_deref(), Some("You have no timers."));

        let f = fake();
        f.script(
            "systemctl",
            out("[{\"next\": 1800000000000000, \"unit\": \"mono-timer-9.timer\"}]"),
        );
        let now = jiff::Timestamp::from_second(1_800_000_000 - 30)
            .unwrap()
            .to_zoned(jiff::tz::TimeZone::UTC);
        let o = go(&f, &now, json!({"action":"list"})).await.unwrap();
        assert_eq!(o.text, "You have 1 timer: Timer in 30 seconds.");
    }

    #[tokio::test]
    async fn cancel_by_label_unit_or_only_one() {
        let now = at(13, 0);
        for id in ["tea", "TEA", "mono-timer-111", "mono-timer-111.timer"] {
            let f = listing(&now);
            let o = go(&f, &now, json!({"action":"cancel","id":id}))
                .await
                .unwrap();
            assert_eq!(
                o.template.as_deref(),
                Some("Cancelled the tea timer."),
                "{id}"
            );
            assert_eq!(
                f.calls().last().unwrap(),
                &["systemctl", "--user", "stop", "mono-timer-111.timer"]
            );
        }
        let f = listing(&now);
        let r = go(&f, &now, json!({"action":"cancel","id":"nap"})).await;
        assert_eq!(r, Err(ToolError::NotFound("a timer called nap".into())));
        let r = go(&f, &now, json!({"action":"cancel"})).await;
        assert!(matches!(r, Err(ToolError::BadArgs(_))));
        assert!(!f.calls().iter().any(|c| c.contains(&"stop".to_string())));

        // Only one pending: id is optional.
        let f = fake();
        f.script_when(
            "systemctl",
            "list-timers",
            out(&timers_json(&now).replace("mono-timer-222", "x-222")),
        );
        f.script_when("systemctl", "show", out(SHOWN));
        let o = go(&f, &now, json!({"action":"cancel"})).await.unwrap();
        assert_eq!(o.text, "Cancelled the tea timer.");

        let f = fake();
        f.script("systemctl", out("[]"));
        let r = go(&f, &now, json!({"action":"cancel"})).await;
        assert_eq!(r, Err(ToolError::NotFound("any timers".into())));
    }

    #[tokio::test]
    async fn cancel_all() {
        let now = at(13, 0);
        let f = listing(&now);
        let o = go(&f, &now, json!({"action":"cancel","all":true}))
            .await
            .unwrap();
        assert_eq!(o.template.as_deref(), Some("Cancelled 2 timers."));
        assert_eq!(
            f.calls().last().unwrap(),
            &[
                "systemctl",
                "--user",
                "stop",
                "mono-timer-111.timer",
                "mono-timer-222.timer"
            ]
        );
        let f = fake();
        f.script("systemctl", out("[]"));
        let r = go(&f, &now, json!({"action":"cancel","all":true})).await;
        assert_eq!(r, Err(ToolError::NotFound("any timers".into())));
        for args in [
            json!({"action":"cancel","all":true,"id":"tea"}),
            json!({"action":"set","seconds":5,"all":true}),
            json!({"action":"list","all":true}),
        ] {
            let r = go(&f, &now, args.clone()).await;
            assert!(matches!(r, Err(ToolError::BadArgs(_))), "{args}");
        }
    }

    #[tokio::test]
    async fn duplicate_labels_cancel_the_soonest() {
        let now = at(13, 0);
        let f = fake();
        f.script_when("systemctl", "list-timers", out(&timers_json(&now)));
        f.script_when("systemctl", "show", out(&SHOWN.replace("laundry", "tea")));
        let o = go(&f, &now, json!({"action":"cancel","id":"tea"}))
            .await
            .unwrap();
        assert_eq!(
            o.template.as_deref(),
            Some("Cancelled the tea timer due in 4 minutes.")
        );
        assert_eq!(
            f.calls().last().unwrap(),
            &["systemctl", "--user", "stop", "mono-timer-111.timer"]
        );
    }

    #[tokio::test]
    #[ignore = "sets a real 5 s timer through systemd; run by hand"]
    async fn live_timer() {
        let dir = std::env::current_exe().unwrap();
        let monoctl = dir
            .parent()
            .and_then(std::path::Path::parent)
            .unwrap()
            .join("monoctl");
        let ctx = ToolCtx::new(
            Rc::new(crate::tools::RealRunner),
            Rc::new(Config::default()),
            Rc::new(Paths {
                config: "/c".into(),
                state: "/s".into(),
                cache: "/k".into(),
                runtime: "/r".into(),
            }),
        )
        .unwrap();
        let t = Timer::new(monoctl);
        let o = t
            .call(
                json!({"action":"set","seconds":5,"label":"live test"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(o.template.is_some());
    }

    #[test]
    fn registered_with_tiers() {
        let r = crate::tools::Registry::default_v1();
        let t = r.get("timer").unwrap();
        assert_eq!(t.tier("set"), Some(Tier::Act));
        assert_eq!(t.tier("cancel"), Some(Tier::Act));
        assert_eq!(t.tier("list"), Some(Tier::Read));
        assert_eq!(t.tier("nope"), None);
        assert!(t.schema().get("properties").is_some());
        assert_eq!(
            t.schema()["properties"]["label"]["description"],
            "For set: what the timer is for; omit when no purpose was given; never the duration \
             or the word timer. At most 60 characters."
        );
    }
}
