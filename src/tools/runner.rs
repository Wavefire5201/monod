//! Command execution behind a trait: real processes and a scripted fake.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::AsyncReadExt;
use tokio::process::Command;

use super::ToolError;

/// Per-stream capture cap of [`CommandRunner::run`]; the rest is discarded.
const CAP: usize = 64 * 1024;

/// Captured result of a finished command.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CmdOutput {
    /// Exit code, `-1` when killed by a signal.
    pub status: i32,
    /// Captured stdout (lossy UTF-8, capped).
    pub stdout: String,
    /// Captured stderr (lossy UTF-8, capped).
    pub stderr: String,
}

/// Boxed future returned by [`CommandRunner::run`].
pub type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<CmdOutput, ToolError>> + 'a>>;

/// Runs argv-only commands; never through a shell.
pub trait CommandRunner {
    /// Runs `argv` (program first) and waits at most `timeout`, keeping at most 64 KiB of
    /// each stream.
    fn run<'a>(&'a self, argv: &'a [String], timeout: Duration) -> RunFuture<'a> {
        self.run_capped(argv, timeout, CAP)
    }
    /// [`CommandRunner::run`] keeping at most `cap` bytes of each stream.
    fn run_capped<'a>(&'a self, argv: &'a [String], timeout: Duration, cap: usize)
    -> RunFuture<'a>;
    /// Whether `program` can be found.
    fn exists(&self, program: &str) -> bool;
}

/// Spawns real processes.
#[derive(Debug, Clone, Copy, Default)]
pub struct RealRunner;

/// Reads `r` to EOF into `buf`, keeping at most `cap` bytes.
async fn drain<R: tokio::io::AsyncRead + Unpin>(mut r: R, buf: &RefCell<Vec<u8>>, cap: usize) {
    let mut chunk = [0u8; 8192];
    loop {
        match r.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            // Keep draining past the cap so the child never blocks on a full pipe.
            Ok(n) => {
                let mut b = buf.borrow_mut();
                let room = cap.saturating_sub(b.len());
                b.extend_from_slice(&chunk[..n.min(room)]);
            }
        }
    }
}

/// How long to keep reading after the child exits; a background grandchild may hold the pipes.
const GRACE: Duration = Duration::from_millis(100);

impl CommandRunner for RealRunner {
    fn run_capped<'a>(
        &'a self,
        argv: &'a [String],
        timeout: Duration,
        cap: usize,
    ) -> RunFuture<'a> {
        Box::pin(async move {
            let (program, rest) = argv
                .split_first()
                .ok_or_else(|| ToolError::BadArgs("empty command".into()))?;
            let mut child = Command::new(program)
                .args(rest)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .map_err(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        ToolError::Unavailable(program.clone())
                    } else {
                        ToolError::Failed(format!("spawn {program}: {e}"))
                    }
                })?;
            let (Some(out), Some(err)) = (child.stdout.take(), child.stderr.take()) else {
                return Err(ToolError::Failed("no pipes".into()));
            };
            let (so, se) = (RefCell::new(Vec::new()), RefCell::new(Vec::new()));
            let done = Cell::new(false);
            let readers = async {
                tokio::join!(drain(out, &so, cap), drain(err, &se, cap));
                done.set(true);
            };
            tokio::pin!(readers);
            let exit = async {
                loop {
                    tokio::select! {
                        st = child.wait() => return st,
                        () = &mut readers, if !done.get() => {}
                    }
                }
            };
            let Ok(st) = tokio::time::timeout(timeout, exit).await else {
                let _ = child.kill().await;
                return Err(ToolError::Timeout);
            };
            let status = st
                .map_err(|e| ToolError::Failed(format!("wait {program}: {e}")))?
                .code()
                .unwrap_or(-1);
            // Exited: take what is buffered, waiting only briefly for stragglers.
            if !done.get() {
                let _ = tokio::time::timeout(GRACE, &mut readers).await;
            }
            let text = |b: &RefCell<Vec<u8>>| String::from_utf8_lossy(&b.borrow()).into_owned();
            Ok(CmdOutput {
                status,
                stdout: text(&so),
                stderr: text(&se),
            })
        })
    }

    fn exists(&self, program: &str) -> bool {
        if program.contains('/') {
            return Path::new(program).is_file();
        }
        std::env::var_os("PATH")
            .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(program).is_file()))
    }
}

/// A [`FakeRunner::on_call`] callback.
type HookFn = dyn Fn(&[String]);
struct Hook(Box<HookFn>);

impl std::fmt::Debug for Hook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Hook")
    }
}

/// Scripted runner for tests: records calls, replies per program name.
#[derive(Debug, Default)]
pub struct FakeRunner {
    scripts: RefCell<HashMap<String, CmdOutput>>,
    /// `(program, argv element)` replies; win over `scripts` when the element is present.
    when: RefCell<Vec<(String, String, CmdOutput)>>,
    /// `(program, argv element)` reply sequences, one per call; the last one repeats. Win
    /// over `when` and `scripts`.
    seq: RefCell<Vec<(String, String, VecDeque<CmdOutput>)>>,
    /// `(program, argv element)` calls that never finish: they wait out the timeout.
    hang: RefCell<Vec<(String, String)>>,
    calls: RefCell<Vec<Vec<String>>>,
    /// Run on every argv as it is called, before the reply.
    hooks: RefCell<Vec<Hook>>,
    /// Every call yields to the runtime once, as a real process would.
    yields: Cell<bool>,
    extra_exists: RefCell<Vec<String>>,
    /// Logging mode: argv lines appended here, unscripted programs succeed and exist.
    log: Option<PathBuf>,
}

impl FakeRunner {
    /// Empty runner: every program is unavailable.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Runner for daemon tests (`MONO_FAKE_RUNNER=1`): every argv is appended to `log` as a
    /// JSON array line; every program exists, and unscripted ones succeed with empty output.
    #[must_use]
    pub fn logging(log: PathBuf) -> Self {
        Self {
            log: Some(log),
            ..Self::default()
        }
    }

    /// Sets the reply for `program`; also makes it exist.
    pub fn script(&self, program: &str, out: CmdOutput) -> &Self {
        self.scripts.borrow_mut().insert(program.into(), out);
        self
    }

    /// Replies to `program` calls whose argv contains `needle`; also makes it exist. Scripting
    /// the same `program` and `needle` again replaces the reply.
    pub fn script_when(&self, program: &str, needle: &str, out: CmdOutput) -> &Self {
        let mut when = self.when.borrow_mut();
        when.retain(|(p, n, _)| !(p == program && n == needle));
        when.push((program.into(), needle.into(), out));
        drop(when);
        self
    }

    /// Replies to `program` calls whose argv contains `needle` with `outs` in order, the last
    /// one repeating; also makes it exist. Scripting the same `program` and `needle` again
    /// replaces the sequence.
    pub fn script_seq(&self, program: &str, needle: &str, outs: Vec<CmdOutput>) -> &Self {
        let mut seq = self.seq.borrow_mut();
        seq.retain(|(p, n, _)| !(p == program && n == needle));
        seq.push((program.into(), needle.into(), outs.into()));
        drop(seq);
        self
    }

    /// Makes `program` calls whose argv contains `needle` sleep for their timeout, then fail
    /// with [`ToolError::Timeout`]; works with a paused clock. Also makes it exist. Wins over
    /// every other script.
    pub fn script_hang(&self, program: &str, needle: &str) -> &Self {
        self.hang.borrow_mut().push((program.into(), needle.into()));
        self
    }

    /// Makes `program` exist without scripting a reply.
    pub fn set_exists(&self, program: &str) -> &Self {
        self.extra_exists.borrow_mut().push(program.into());
        self
    }

    /// Calls `f` with every argv as it runs, to see state that only exists during the call.
    pub fn on_call(&self, f: impl Fn(&[String]) + 'static) -> &Self {
        self.hooks.borrow_mut().push(Hook(Box::new(f)));
        self
    }

    /// Makes every call yield once before replying, so concurrent callers interleave.
    pub fn yield_each_call(&self) -> &Self {
        self.yields.set(true);
        self
    }

    /// Every argv run so far, in order (including unscripted ones).
    #[must_use]
    pub fn calls(&self) -> Vec<Vec<String>> {
        self.calls.borrow().clone()
    }
}

/// `s` cut to at most `cap` bytes, on a character boundary.
fn cap_str(mut s: String, cap: usize) -> String {
    if s.len() > cap {
        let mut end = cap;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
    s
}

impl CommandRunner for FakeRunner {
    fn run_capped<'a>(
        &'a self,
        argv: &'a [String],
        timeout: Duration,
        cap: usize,
    ) -> RunFuture<'a> {
        Box::pin(async move {
            let o = self.reply(argv, timeout).await?;
            Ok(CmdOutput {
                status: o.status,
                stdout: cap_str(o.stdout, cap),
                stderr: cap_str(o.stderr, cap),
            })
        })
    }

    fn exists(&self, program: &str) -> bool {
        self.log.is_some()
            || self.scripts.borrow().contains_key(program)
            || self.when.borrow().iter().any(|(p, _, _)| p == program)
            || self.seq.borrow().iter().any(|(p, _, _)| p == program)
            || self.hang.borrow().iter().any(|(p, _)| p == program)
            || self.extra_exists.borrow().iter().any(|p| p == program)
    }
}

impl FakeRunner {
    /// Records `argv` and returns its scripted reply, uncapped.
    async fn reply(&self, argv: &[String], timeout: Duration) -> Result<CmdOutput, ToolError> {
        let prog = argv
            .first()
            .ok_or_else(|| ToolError::BadArgs("empty command".into()))?;
        self.calls.borrow_mut().push(argv.to_vec());
        for h in self.hooks.borrow().iter() {
            (h.0)(argv);
        }
        if self.yields.get() {
            tokio::task::yield_now().await;
        }
        if let Some(path) = &self.log {
            // Test-only and tiny; a blocking append is fine here.
            let line = serde_json::to_string(argv).unwrap_or_default();
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut f| writeln!(f, "{line}"));
        }
        let hangs = self
            .hang
            .borrow()
            .iter()
            .any(|(p, n)| p == prog && argv.contains(n));
        if hangs {
            tokio::time::sleep(timeout).await;
            return Err(ToolError::Timeout);
        }
        let next = self
            .seq
            .borrow_mut()
            .iter_mut()
            .find(|(p, n, _)| p == prog && argv.contains(n))
            .and_then(|(_, _, q)| {
                if q.len() > 1 {
                    q.pop_front()
                } else {
                    q.front().cloned()
                }
            });
        if let Some(o) = next {
            return Ok(o);
        }
        let special = self
            .when
            .borrow()
            .iter()
            .find(|(p, n, _)| p == prog && argv.contains(n))
            .map(|(_, _, o)| o.clone());
        if let Some(o) = special {
            return Ok(o);
        }
        let scripted = self.scripts.borrow().get(prog).cloned();
        match scripted {
            Some(o) => Ok(o),
            None if self.log.is_some() => Ok(CmdOutput::default()),
            None => Err(ToolError::Unavailable(prog.clone())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_string()).collect()
    }

    #[tokio::test]
    async fn fake_runner_records() {
        let f = FakeRunner::new();
        f.script(
            "wpctl",
            CmdOutput {
                status: 0,
                stdout: "Volume: 0.40\n".into(),
                stderr: String::new(),
            },
        );
        let a = argv(&["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"]);
        let out = f.run(&a, Duration::from_secs(1)).await.unwrap();
        assert_eq!(out.stdout, "Volume: 0.40\n");
        assert_eq!(f.calls(), vec![a]);
        assert!(f.exists("wpctl") && !f.exists("nope"));
        let r = f.run(&argv(&["nope"]), Duration::from_secs(1)).await;
        assert!(matches!(r, Err(ToolError::Unavailable(_))));
    }

    #[tokio::test]
    async fn logging_runner_appends_and_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("runner.log");
        let f = FakeRunner::logging(log.clone());
        f.script_when(
            "wpctl",
            "get-volume",
            CmdOutput {
                stdout: "Volume: 0.30\n".into(),
                ..CmdOutput::default()
            },
        );
        assert!(f.exists("anything"));
        let out = f
            .run(&argv(&["echo", "hi"]), Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(out, CmdOutput::default());
        let out = f
            .run(&argv(&["wpctl", "get-volume"]), Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(out.stdout, "Volume: 0.30\n");
        // Scripting the same needle again replaces the reply.
        f.script_when(
            "wpctl",
            "get-volume",
            CmdOutput {
                stdout: "Volume: 0.50\n".into(),
                ..CmdOutput::default()
            },
        );
        let again = f
            .run(&argv(&["wpctl", "get-volume"]), Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(again.stdout, "Volume: 0.50\n");
        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "[\"echo\",\"hi\"]\n[\"wpctl\",\"get-volume\"]\n[\"wpctl\",\"get-volume\"]\n"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn script_hang_times_out() {
        let f = FakeRunner::new();
        f.script_hang("grim", "-o");
        assert!(f.exists("grim"));
        let t0 = tokio::time::Instant::now();
        let r = f
            .run(&argv(&["grim", "-o", "DP-1"]), Duration::from_secs(5))
            .await;
        assert_eq!(r, Err(ToolError::Timeout));
        assert_eq!(t0.elapsed(), Duration::from_secs(5));
        assert_eq!(f.calls().len(), 1);
        f.script("grim", CmdOutput::default());
        let r = f.run(&argv(&["grim", "-"]), Duration::from_secs(5)).await;
        assert_eq!(r, Ok(CmdOutput::default()));
    }

    #[tokio::test]
    async fn run_capped_cap() {
        const BIG: usize = 200 * 1024;
        const MIB: usize = 1024 * 1024;
        let a = argv(&["sh", "-c", "head -c 204800 /dev/zero | tr '\\0' a"]);
        let t = Duration::from_secs(5);
        assert_eq!(
            RealRunner
                .run_capped(&a, t, MIB)
                .await
                .unwrap()
                .stdout
                .len(),
            BIG
        );
        assert_eq!(RealRunner.run(&a, t).await.unwrap().stdout.len(), CAP);
        let f = FakeRunner::new();
        f.script(
            "x",
            CmdOutput {
                stdout: "é".repeat(BIG / 2),
                ..CmdOutput::default()
            },
        );
        let x = argv(&["x"]);
        assert_eq!(f.run_capped(&x, t, MIB).await.unwrap().stdout.len(), BIG);
        assert_eq!(f.run(&x, t).await.unwrap().stdout.len(), CAP);
        // A cut never splits a character.
        assert_eq!(f.run_capped(&x, t, 5).await.unwrap().stdout, "éé");
    }

    #[tokio::test]
    async fn real_runner_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pid");
        let a = argv(&[
            "sh",
            "-c",
            &format!("echo $$ > {}; exec sleep 5", pidfile.display()),
        ]);
        let t = Instant::now();
        let r = RealRunner.run(&a, Duration::from_millis(100)).await;
        assert!(matches!(r, Err(ToolError::Timeout)));
        assert!(
            t.elapsed() < Duration::from_millis(300),
            "{:?}",
            t.elapsed()
        );
        let mut pid = String::new();
        for _ in 0..50 {
            pid = std::fs::read_to_string(&pidfile).unwrap_or_default();
            if !pid.trim().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!pid.trim().is_empty(), "pidfile never written");
        let proc = format!("/proc/{}", pid.trim());
        // Reaped, so the entry vanishes rather than lingering as a zombie.
        let deadline = Instant::now() + Duration::from_millis(300);
        while Path::new(&proc).exists() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!Path::new(&proc).exists(), "child still present");
    }

    #[tokio::test]
    async fn real_runner_background_holder() {
        let t = Instant::now();
        let out = RealRunner
            .run(
                &argv(&["sh", "-c", "sleep 5 & echo hi"]),
                Duration::from_secs(2),
            )
            .await
            .unwrap();
        assert_eq!((out.status, out.stdout.as_str()), (0, "hi\n"));
        assert!(
            t.elapsed() < Duration::from_millis(500),
            "{:?}",
            t.elapsed()
        );
    }

    #[tokio::test]
    async fn real_runner_no_shell() {
        let out = RealRunner
            .run(&argv(&["echo", "$HOME;ls"]), Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(out.stdout, "$HOME;ls\n");
        assert_eq!(out.status, 0);
    }

    #[tokio::test]
    async fn real_runner_edges() {
        assert!(matches!(
            RealRunner.run(&[], Duration::from_secs(1)).await,
            Err(ToolError::BadArgs(_))
        ));
        assert!(matches!(
            RealRunner
                .run(&argv(&["definitely-not-a-program"]), Duration::from_secs(1))
                .await,
            Err(ToolError::Unavailable(_))
        ));
        assert!(RealRunner.exists("sh") && !RealRunner.exists("definitely-not-a-program"));
        let big = RealRunner
            .run(
                &argv(&["sh", "-c", "head -c 300000 /dev/zero | tr '\\0' a; exit 3"]),
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert_eq!(big.status, 3);
        assert_eq!(big.stdout.len(), CAP);
    }
}
