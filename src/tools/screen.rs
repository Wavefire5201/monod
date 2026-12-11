//! `screen` tool: a `grim` screenshot of the focused monitor, handed to the model as an image.
//!
//! Registered only when the local model takes images (ruling #37). Before `grim` runs, the
//! focused monitor must be on (DPMS), no `hyprlock` may be running and monoline must say the
//! session is unlocked: `grim` hangs while locked, and a locked screen is not to be read.

use std::cell::Cell;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::hypr::HMonitor;

/// Limit for `grim`.
const GRIM_TIMEOUT: Duration = Duration::from_secs(5);
/// Limit for `monoline ipc lock isLocked`.
const LOCK_TIMEOUT: Duration = Duration::from_secs(1);
/// Widest screenshot sent, in pixels.
const MAX_WIDTH: f64 = 1280.0;
/// Most characters of `question`.
const QUESTION_MAX: usize = 200;
/// Largest screenshot file read.
const MAX_BYTES: u64 = 4 << 20;
/// Untrusted source of the screenshot.
const SOURCE: &str = "screen";
/// Screenshot files in the runtime dir: `screen-<n>.jpg`.
const PREFIX: &str = "screen-";
const SUFFIX: &str = ".jpg";
/// Where earlier builds put the screenshot, under the cache dir.
const OLD_FILE: &str = "screen.jpg";
const OFF: &str = "The screen is off.";
const LOCKED: &str = "The screen is locked.";

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Describe,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    action: Action,
    /// What to look for, up to 200 characters.
    question: Option<String>,
}

/// The `screen` tool; the root is where `/proc` is looked for.
pub struct Screen {
    root: PathBuf,
    /// Last screenshot number, so concurrent calls never share a file.
    shots: Cell<u64>,
}

impl Default for Screen {
    fn default() -> Self {
        Self {
            root: "/".into(),
            shots: Cell::new(0),
        }
    }
}

impl Screen {
    async fn describe(&self, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let monitors = ctx.hypr.monitors().await?;
        self.shoot(ctx, &monitors).await
    }

    /// Checks the focused monitor in `monitors` is on and unlocked, then captures it.
    async fn shoot(&self, ctx: &ToolCtx, monitors: &[HMonitor]) -> Result<ToolOutput, ToolError> {
        let m = monitors
            .iter()
            .find(|m| m.focused)
            .ok_or_else(|| ToolError::Unavailable("a focused monitor".into()))?;
        if !m.dpms_status {
            return Err(ToolError::Refused(OFF.into()));
        }
        // Both: hyprlock can run while monoline still says unlocked (Task 2).
        if self.hyprlock_running()? || monoline_locked(ctx).await? {
            return Err(ToolError::Refused(LOCKED.into()));
        }
        let n = self.shots.get() + 1;
        self.shots.set(n);
        capture(ctx, m, n).await
    }

    /// Whether any process under the root's `/proc` is `hyprlock`.
    fn hyprlock_running(&self) -> Result<bool, ToolError> {
        let dir = std::fs::read_dir(self.root.join("proc"))
            .map_err(|e| ToolError::Unavailable(format!("/proc: {e}")))?;
        Ok(dir.flatten().any(|e| {
            let name = e.file_name();
            let pid = name
                .to_str()
                .is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()));
            pid && std::fs::read_to_string(e.path().join("comm"))
                .is_ok_and(|c| c.trim_end_matches('\n') == "hyprlock")
        }))
    }
}

/// monoline's `lock isLocked`. Its exit status means nothing (ruling #28), so only stdout
/// `true` or `false` is an answer; anything else, or no answer within [`LOCK_TIMEOUT`], is
/// `Unavailable`.
async fn monoline_locked(ctx: &ToolCtx) -> Result<bool, ToolError> {
    let argv = ["monoline", "ipc", "lock", "isLocked"].map(String::from);
    let out = match ctx.run.run(&argv, LOCK_TIMEOUT).await {
        Ok(o) => o,
        Err(ToolError::Timeout | ToolError::Unavailable(_)) => {
            return Err(ToolError::Unavailable("monoline".into()));
        }
        Err(e) => return Err(e),
    };
    match out.stdout.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(ToolError::Unavailable("monoline".into())),
    }
}

/// Runs `grim` on `m` into `screen-<n>.jpg` in the runtime dir (tmpfs, 0700) and returns the
/// JPEG as a data URL. The file is deleted on every path out, a timeout included.
async fn capture(ctx: &ToolCtx, m: &HMonitor, n: u64) -> Result<ToolOutput, ToolError> {
    let failed = |what: &str, e: std::io::Error| ToolError::Failed(format!("{what}: {e}"));
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&ctx.paths.runtime)
        .map_err(|e| failed("runtime dir", e))?;
    let path = ctx.paths.runtime.join(format!("{PREFIX}{n}{SUFFIX}"));
    // A file left by a crash must never pass for this screenshot.
    let file = Removed::new(path);
    let argv = [
        "grim",
        "-o",
        &m.name,
        "-s",
        &scale_arg(m),
        "-t",
        "jpeg",
        "-q",
        "70",
    ]
    .map(String::from)
    .into_iter()
    .chain([file.0.to_string_lossy().into_owned()])
    .collect::<Vec<_>>();
    let out = ctx.run.run(&argv, GRIM_TIMEOUT).await?;
    if out.status != 0 {
        return Err(ToolError::Failed(format!("grim exited {}", out.status)));
    }
    let len = std::fs::metadata(&file.0)
        .map_err(|e| failed("screenshot", e))?
        .len();
    if len > MAX_BYTES {
        return Err(ToolError::Failed(format!("screenshot is {len} bytes")));
    }
    let jpeg = std::fs::read(&file.0).map_err(|e| failed("screenshot", e))?;
    drop(file);
    let url = format!("data:image/jpeg;base64,{}", BASE64_STANDARD.encode(jpeg));
    Ok(ToolOutput {
        image: Some(url),
        ..ToolOutput::bulk_from(SOURCE, format!("Screenshot of {} attached.", m.name))
    })
}

/// Removes screenshots a crashed run left: `screen-*.jpg` in the runtime dir and the old
/// fixed-name file in the cache dir. Run once at startup.
pub fn sweep_screenshots(paths: &crate::config::Paths) {
    let _ = std::fs::remove_file(paths.cache.join(OLD_FILE));
    let Ok(dir) = std::fs::read_dir(&paths.runtime) else {
        return;
    };
    for e in dir.flatten() {
        let name = e.file_name();
        let ours = name
            .to_str()
            .is_some_and(|n| n.starts_with(PREFIX) && n.ends_with(SUFFIX));
        if ours {
            remove(&e.path());
        }
    }
}

fn remove(p: &Path) {
    let _ = std::fs::remove_file(p);
}

/// A path that is removed now and again when dropped.
struct Removed(PathBuf);

impl Removed {
    fn new(path: PathBuf) -> Self {
        remove(&path);
        Self(path)
    }
}

impl Drop for Removed {
    fn drop(&mut self) {
        remove(&self.0);
    }
}

/// `grim -s` for `m`: at most [`MAX_WIDTH`] logical pixels wide, never upscaled; floored to
/// three decimals so rounding never widens the image.
fn scale_arg(m: &HMonitor) -> String {
    let scale = if m.scale > 0.0 { m.scale } else { 1.0 };
    let logical = f64::from(m.width) / scale;
    let s = if logical > 0.0 {
        (MAX_WIDTH / logical).min(1.0)
    } else {
        1.0
    };
    format!("{}", (s * 1000.0).floor() / 1000.0)
}

impl Tool for Screen {
    fn name(&self) -> &'static str {
        "screen"
    }

    fn description(&self) -> &'static str {
        "Look at the focused screen."
    }

    fn capability(&self) -> &'static str {
        "look at the screen"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["describe"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        self.actions().contains(&action).then_some(Tier::Read)
    }

    fn label(&self, _: &Value) -> String {
        "Looking at the screen".into()
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let a: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            let Action::Describe = a.action;
            if a.question.is_some_and(|q| q.chars().count() > QUESTION_MAX) {
                return Err(ToolError::BadArgs(
                    "`question` is over 200 characters".into(),
                ));
            }
            self.describe(ctx).await
        })
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::time::Duration;

    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;

    use serde_json::json;

    use super::*;
    use crate::config::{Config, Paths};
    use crate::hypr::Hypr;
    use crate::hypr_fake::FakeHypr;
    use crate::tools::{CmdOutput, CommandRunner, FakeRunner, RunFuture, tool_tokens};

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_owned()).collect()
    }

    fn ok(stdout: &str) -> CmdOutput {
        CmdOutput {
            stdout: stdout.into(),
            ..CmdOutput::default()
        }
    }

    fn monitor(name: &str, width: u32, scale: f64, focused: bool, on: bool) -> HMonitor {
        HMonitor {
            name: name.into(),
            width,
            height: width * 9 / 16,
            scale,
            focused,
            dpms_status: on,
        }
    }

    fn desk() -> Vec<HMonitor> {
        vec![
            monitor("HDMI-A-1", 1920, 1.0, false, true),
            monitor("DP-1", 2560, 1.0, true, true),
        ]
    }

    fn ctx_in(run: Rc<dyn CommandRunner>, runtime: &Path) -> ToolCtx {
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k".into(),
            runtime: runtime.into(),
        };
        ToolCtx::new(run, Rc::new(Config::default()), Rc::new(paths)).unwrap()
    }

    /// A fake `/proc` with these `(pid, comm)` entries, plus a non-process entry.
    fn proc_root(procs: &[(&str, &str)]) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        for (pid, comm) in procs {
            let p = d.path().join("proc").join(pid);
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join("comm"), format!("{comm}\n")).unwrap();
        }
        std::fs::create_dir_all(d.path().join("proc/sys")).unwrap();
        std::fs::write(d.path().join("proc/meminfo"), "MemTotal: 1 kB\n").unwrap();
        d
    }

    fn screen_at(root: &Path) -> Screen {
        Screen {
            root: root.to_path_buf(),
            ..Screen::default()
        }
    }

    /// Screenshot files left in `dir`.
    fn leftovers(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .map(|d| {
                d.flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.starts_with("screen"))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Delegates to a [`FakeRunner`]; a `grim` call also writes `jpeg` to its output path, as
    /// the real one would, then yields a few times so concurrent calls interleave. An empty
    /// `jpeg` writes the output path itself.
    struct Grim {
        inner: FakeRunner,
        jpeg: Vec<u8>,
    }

    impl CommandRunner for Grim {
        fn run_capped<'a>(
            &'a self,
            argv: &'a [String],
            timeout: Duration,
            cap: usize,
        ) -> RunFuture<'a> {
            Box::pin(async move {
                if argv[0] == "grim" {
                    let out = argv.last().unwrap();
                    let body = if self.jpeg.is_empty() {
                        out.as_bytes()
                    } else {
                        &self.jpeg
                    };
                    std::fs::write(out, body).unwrap();
                    for _ in 0..4 {
                        tokio::task::yield_now().await;
                    }
                }
                self.inner.run_capped(argv, timeout, cap).await
            })
        }
        fn exists(&self, program: &str) -> bool {
            self.inner.exists(program)
        }
    }

    fn unlocked() -> FakeRunner {
        let f = FakeRunner::new();
        f.script_when("monoline", "isLocked", ok("false\n"));
        f.script("grim", CmdOutput::default());
        f
    }

    fn grim_calls(calls: &[Vec<String>]) -> usize {
        calls.iter().filter(|c| c[0] == "grim").count()
    }

    #[tokio::test]
    async fn dpms_off_refuses_fast_and_never_runs_grim() {
        let dir = tempfile::tempdir().unwrap();
        let hypr = FakeHypr::start(dir.path());
        let mut mons = desk();
        mons[1].dpms_status = false;
        let body = serde_json::to_string(
            &mons
                .iter()
                .map(|m| {
                    json!({"name": m.name, "width": m.width, "height": m.height,
                        "scale": m.scale, "focused": m.focused, "dpmsStatus": m.dpms_status,
                        "id": 1, "refreshRate": 165.0})
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        hypr.reply("j/monitors", &body);
        let f = Rc::new(unlocked());
        let cache = tempfile::tempdir().unwrap();
        let ctx = ctx_in(f.clone(), cache.path()).with_hypr(Hypr::at(hypr.path()));
        let root = proc_root(&[]);
        let t0 = std::time::Instant::now();
        let e = screen_at(root.path())
            .call(json!({"action": "describe"}), &ctx)
            .await
            .unwrap_err();
        assert!(
            t0.elapsed() < Duration::from_millis(100),
            "{:?}",
            t0.elapsed()
        );
        assert_eq!(e, ToolError::Refused("The screen is off.".into()));
        assert_eq!(e.to_string(), "The screen is off.");
        assert!(f.calls().is_empty(), "{:?}", f.calls());
        assert_eq!(hypr.requests(), ["j/monitors"]);
    }

    #[tokio::test]
    async fn no_hyprland_is_unavailable() {
        let f = Rc::new(unlocked());
        let cache = tempfile::tempdir().unwrap();
        let ctx = ctx_in(f.clone(), cache.path());
        let root = proc_root(&[]);
        let e = screen_at(root.path())
            .call(json!({"action": "describe"}), &ctx)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Unavailable("Hyprland".into()));
        assert!(f.calls().is_empty());
    }

    #[tokio::test]
    async fn no_focused_or_powered_monitor_never_runs_grim() {
        let root = proc_root(&[]);
        let cache = tempfile::tempdir().unwrap();
        let f = Rc::new(unlocked());
        let ctx = ctx_in(f.clone(), cache.path());
        let s = screen_at(root.path());
        let mut none_focused = desk();
        none_focused[1].focused = false;
        assert!(matches!(
            s.shoot(&ctx, &none_focused).await,
            Err(ToolError::Unavailable(_))
        ));
        assert!(matches!(
            s.shoot(&ctx, &[]).await,
            Err(ToolError::Unavailable(_))
        ));
        assert!(f.calls().is_empty());
    }

    #[tokio::test]
    async fn hyprlock_in_proc_is_locked() {
        let root = proc_root(&[("1", "systemd"), ("4242", "hyprlock"), ("77", "kitty")]);
        let cache = tempfile::tempdir().unwrap();
        let f = Rc::new(unlocked());
        let ctx = ctx_in(f.clone(), cache.path());
        let t0 = std::time::Instant::now();
        let e = screen_at(root.path())
            .shoot(&ctx, &desk())
            .await
            .unwrap_err();
        assert!(t0.elapsed() < Duration::from_secs(1));
        assert_eq!(e, ToolError::Refused("The screen is locked.".into()));
        assert_eq!(grim_calls(&f.calls()), 0, "{:?}", f.calls());
        // A comm that only contains the name is another program.
        let root = proc_root(&[("9", "hyprlock-x"), ("10", "xhyprlock")]);
        assert!(!screen_at(root.path()).hyprlock_running().unwrap());
        // No /proc to scan: the check failed, so nothing is captured.
        let empty = tempfile::tempdir().unwrap();
        let f = Rc::new(unlocked());
        let ctx = ctx_in(f.clone(), cache.path());
        assert!(screen_at(empty.path()).shoot(&ctx, &desk()).await.is_err());
        assert!(f.calls().is_empty());
    }

    #[tokio::test]
    async fn monoline_lock_state_gates_grim() {
        let root = proc_root(&[("1", "systemd")]);
        let cache = tempfile::tempdir().unwrap();
        // Only stdout `true` is locked; the exit status means nothing (ruling #28).
        let f = Rc::new(FakeRunner::new());
        f.script_when("monoline", "isLocked", ok("true\n"));
        f.script("grim", CmdOutput::default());
        let ctx = ctx_in(f.clone(), cache.path());
        let e = screen_at(root.path())
            .shoot(&ctx, &desk())
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Refused("The screen is locked.".into()));
        assert_eq!(f.calls(), [argv(&["monoline", "ipc", "lock", "isLocked"])]);
        // Anything but true or false means monoline can't vouch for the lock.
        for (out, status) in [("Target not found.\n", 0), ("", 0), ("false\n", 1)] {
            let f = Rc::new(FakeRunner::new());
            f.script_when(
                "monoline",
                "isLocked",
                CmdOutput {
                    stdout: out.into(),
                    status,
                    ..CmdOutput::default()
                },
            );
            f.script("grim", CmdOutput::default());
            let ctx = ctx_in(f.clone(), cache.path());
            let r = screen_at(root.path()).shoot(&ctx, &desk()).await;
            if status == 1 {
                // `false` on stdout is the answer whatever the exit status.
                assert_eq!(grim_calls(&f.calls()), 1, "{out:?}");
            } else {
                assert_eq!(r, Err(ToolError::Unavailable("monoline".into())), "{out:?}");
                assert_eq!(grim_calls(&f.calls()), 0, "{out:?}");
            }
        }
        // monoline missing.
        let f = Rc::new(FakeRunner::new());
        f.script("grim", CmdOutput::default());
        let ctx = ctx_in(f.clone(), cache.path());
        assert_eq!(
            screen_at(root.path()).shoot(&ctx, &desk()).await,
            Err(ToolError::Unavailable("monoline".into()))
        );
        assert_eq!(grim_calls(&f.calls()), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn hanging_monoline_is_unavailable_within_a_second() {
        let root = proc_root(&[]);
        let cache = tempfile::tempdir().unwrap();
        let f = Rc::new(FakeRunner::new());
        f.script_hang("monoline", "isLocked");
        f.script("grim", CmdOutput::default());
        let ctx = ctx_in(f.clone(), cache.path());
        let t0 = tokio::time::Instant::now();
        let r = screen_at(root.path()).shoot(&ctx, &desk()).await;
        assert_eq!(r, Err(ToolError::Unavailable("monoline".into())));
        assert_eq!(t0.elapsed(), Duration::from_secs(1));
        assert_eq!(grim_calls(&f.calls()), 0);
    }

    #[test]
    fn scale_keeps_1280_logical_pixels() {
        for (w, s, want) in [
            (2560, 1.0, "0.5"),
            (2560, 2.0, "1"),
            (1920, 1.5, "1"),
            (1920, 1.0, "0.666"),
            (3840, 1.0, "0.333"),
            (1280, 1.0, "1"),
            (1024, 1.0, "1"),
            (3840, 0.0, "0.333"),
            (2880, 1.0, "0.444"),
        ] {
            assert_eq!(
                scale_arg(&monitor("DP-1", w, s, true, true)),
                want,
                "{w}@{s}"
            );
        }
        // Floored, so the image is never wider than 1280.
        for w in (1281..=7680).step_by(7) {
            for s in [1.0, 1.25, 1.5, 2.0] {
                let m = monitor("DP-1", w, s, true, true);
                let k: f64 = scale_arg(&m).parse().unwrap();
                assert!(f64::from(w) / s * k <= 1280.0, "{w}@{s}: {k}");
            }
        }
    }

    #[tokio::test]
    async fn captures_the_focused_monitor_and_deletes_the_file() {
        let root = proc_root(&[("1", "systemd")]);
        let tmp = tempfile::tempdir().unwrap();
        // The runtime dir is created on demand, private.
        let cache = tmp.path().join("run/mono");
        let jpeg = b"\xff\xd8\xff\xe0fake jpeg".to_vec();
        let g = Rc::new(Grim {
            inner: unlocked(),
            jpeg: jpeg.clone(),
        });
        let ctx = ctx_in(g.clone(), &cache);
        let o = screen_at(root.path()).shoot(&ctx, &desk()).await.unwrap();
        assert_eq!(o.text, "Screenshot of DP-1 attached.");
        assert_eq!(
            o.image.as_deref(),
            Some(format!("data:image/jpeg;base64,{}", BASE64_STANDARD.encode(&jpeg)).as_str())
        );
        assert!(o.bulk && o.template.is_none());
        assert_eq!(o.untrusted.as_deref(), Some("screen"));
        let file = cache.join("screen-1.jpg");
        let calls = g.inner.calls();
        assert_eq!(
            calls,
            [
                argv(&["monoline", "ipc", "lock", "isLocked"]),
                argv(&[
                    "grim",
                    "-o",
                    "DP-1",
                    "-s",
                    "0.5",
                    "-t",
                    "jpeg",
                    "-q",
                    "70",
                    file.to_str().unwrap()
                ]),
            ]
        );
        assert!(!file.exists(), "the screenshot is deleted after reading");
        let mode = std::fs::metadata(&cache).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
    }

    #[tokio::test]
    async fn concurrent_calls_use_their_own_files() {
        let root = proc_root(&[]);
        let run = tempfile::tempdir().unwrap();
        let g = Rc::new(Grim {
            inner: unlocked(),
            jpeg: Vec::new(),
        });
        let ctx = ctx_in(g.clone(), run.path());
        let tool = screen_at(root.path());
        let mons = desk();
        let (a, b) = tokio::join!(tool.shoot(&ctx, &mons), tool.shoot(&ctx, &mons));
        let body = |o: ToolOutput| {
            let url = o.image.unwrap();
            let b64 = url.strip_prefix("data:image/jpeg;base64,").unwrap();
            String::from_utf8(BASE64_STANDARD.decode(b64).unwrap()).unwrap()
        };
        let (first, second) = (body(a.unwrap()), body(b.unwrap()));
        assert_ne!(first, second);
        for got in [&first, &second] {
            let name = Path::new(got).file_name().unwrap().to_str().unwrap();
            let n = name
                .strip_prefix("screen-")
                .and_then(|r| r.strip_suffix(".jpg"));
            assert!(n.is_some_and(|n| n.parse::<u64>().is_ok()), "{got}");
            assert_eq!(Path::new(got).parent(), Some(run.path()));
        }
        assert!(
            leftovers(run.path()).is_empty(),
            "{:?}",
            leftovers(run.path())
        );
    }

    #[tokio::test]
    async fn oversized_screenshot_fails() {
        let root = proc_root(&[]);
        let run = tempfile::tempdir().unwrap();
        let g = Rc::new(Grim {
            inner: unlocked(),
            jpeg: vec![0xff; 4 * 1024 * 1024 + 1],
        });
        let ctx = ctx_in(g.clone(), run.path());
        let r = screen_at(root.path()).shoot(&ctx, &desk()).await;
        assert!(matches!(r, Err(ToolError::Failed(_))), "{r:?}");
        assert!(leftovers(run.path()).is_empty());
        let g = Rc::new(Grim {
            inner: unlocked(),
            jpeg: vec![0xff; 4 * 1024 * 1024],
        });
        let ctx = ctx_in(g.clone(), run.path());
        assert!(screen_at(root.path()).shoot(&ctx, &desk()).await.is_ok());
        assert!(leftovers(run.path()).is_empty());
    }

    #[test]
    fn sweep_removes_leftover_screenshots() {
        let d = tempfile::tempdir().unwrap();
        let paths = Paths {
            config: d.path().join("c"),
            state: d.path().join("s"),
            cache: d.path().join("k"),
            runtime: d.path().join("r"),
        };
        // Nothing there yet: no error, nothing created.
        sweep_screenshots(&paths);
        assert!(!paths.runtime.exists() && !paths.cache.exists());
        for dir in [&paths.runtime, &paths.cache] {
            std::fs::create_dir_all(dir).unwrap();
        }
        for f in ["screen-1.jpg", "screen-77.jpg", "mono.sock", "screen.txt"] {
            std::fs::write(paths.runtime.join(f), "x").unwrap();
        }
        for f in ["screen.jpg", "screen-2.jpg"] {
            std::fs::write(paths.cache.join(f), "x").unwrap();
        }
        sweep_screenshots(&paths);
        let mut left = leftovers(&paths.runtime);
        left.sort();
        assert_eq!(left, ["screen.txt"]);
        assert!(paths.runtime.join("mono.sock").exists());
        // Only the old fixed name goes from the cache.
        assert_eq!(leftovers(&paths.cache), ["screen-2.jpg"]);
    }

    #[tokio::test]
    async fn a_stale_file_is_never_sent() {
        let root = proc_root(&[]);
        let cache = tempfile::tempdir().unwrap();
        let file = cache.path().join("screen-1.jpg");
        std::fs::write(&file, b"old screenshot").unwrap();
        // grim "succeeds" but writes nothing.
        let f = Rc::new(unlocked());
        let ctx = ctx_in(f.clone(), cache.path());
        let r = screen_at(root.path()).shoot(&ctx, &desk()).await;
        assert!(matches!(r, Err(ToolError::Failed(_))), "{r:?}");
        assert!(!file.exists());
    }

    #[tokio::test]
    async fn grim_failure_deletes_the_file() {
        let root = proc_root(&[]);
        let cache = tempfile::tempdir().unwrap();
        let inner = FakeRunner::new();
        inner.script_when("monoline", "isLocked", ok("false\n"));
        inner.script(
            "grim",
            CmdOutput {
                status: 1,
                stderr: "compositor doesn't support wlr-screencopy".into(),
                ..CmdOutput::default()
            },
        );
        let g = Rc::new(Grim {
            inner,
            jpeg: b"partial".to_vec(),
        });
        let ctx = ctx_in(g.clone(), cache.path());
        let r = screen_at(root.path()).shoot(&ctx, &desk()).await;
        assert!(matches!(r, Err(ToolError::Failed(_))), "{r:?}");
        assert!(leftovers(cache.path()).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn grim_hang_times_out_at_five_seconds() {
        let root = proc_root(&[]);
        let cache = tempfile::tempdir().unwrap();
        let f = Rc::new(FakeRunner::new());
        f.script_when("monoline", "isLocked", ok("false\n"));
        f.script_hang("grim", "-o");
        let ctx = ctx_in(f.clone(), cache.path());
        let t0 = tokio::time::Instant::now();
        let r = screen_at(root.path()).shoot(&ctx, &desk()).await;
        assert_eq!(r, Err(ToolError::Timeout));
        assert_eq!(t0.elapsed(), Duration::from_secs(5));
        assert_eq!(grim_calls(&f.calls()), 1);
        assert!(leftovers(cache.path()).is_empty());
    }

    #[tokio::test]
    async fn bad_args() {
        let root = proc_root(&[]);
        let cache = tempfile::tempdir().unwrap();
        let f = Rc::new(unlocked());
        let ctx = ctx_in(f.clone(), cache.path());
        let s = screen_at(root.path());
        for bad in [
            json!({"action": "describe", "question": "é".repeat(201)}),
            json!({"action": "zoom"}),
            json!({"action": "describe", "monitor": "DP-2"}),
            json!({}),
        ] {
            assert!(
                matches!(s.call(bad.clone(), &ctx).await, Err(ToolError::BadArgs(_))),
                "{bad}"
            );
        }
        assert!(f.calls().is_empty());
        // 200 characters fit; with no Hyprland the call gets past the arguments.
        let fits = json!({"action": "describe", "question": "é".repeat(200)});
        assert_eq!(
            s.call(fits, &ctx).await,
            Err(ToolError::Unavailable("Hyprland".into()))
        );
    }

    #[test]
    fn tier_label_and_capability() {
        let s = Screen::default();
        assert_eq!(s.actions(), ["describe"]);
        assert_eq!(s.tier("describe"), Some(Tier::Read));
        assert_eq!(s.tier("capture"), None);
        let a = json!({"action": "describe"});
        assert_eq!(s.promotion("describe", &a), crate::safety::Promotion::No);
        assert_eq!(s.label(&a), "Looking at the screen");
        assert_eq!(s.capability(), "look at the screen");
        assert_eq!(s.root, Path::new("/"));
    }

    #[test]
    fn budget() {
        let n = tool_tokens("screen");
        eprintln!("screen schema tokens: {n} (max 95)");
        assert!(n <= 95, "{n}");
    }
}
