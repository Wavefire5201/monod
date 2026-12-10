//! Command execution behind a trait: real processes and a scripted fake.

use std::cell::RefCell;
use std::collections::HashMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::AsyncReadExt;
use tokio::process::Command;

use super::ToolError;

/// Per-stream capture cap; the rest is discarded.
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
    /// Runs `argv` (program first) and waits at most `timeout`.
    fn run<'a>(&'a self, argv: &'a [String], timeout: Duration) -> RunFuture<'a>;
    /// Whether `program` can be found.
    fn exists(&self, program: &str) -> bool;
}

/// Spawns real processes.
#[derive(Debug, Clone, Copy, Default)]
pub struct RealRunner;

async fn read_capped<R: tokio::io::AsyncRead + Unpin>(mut r: R) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match r.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            // Keep draining past the cap so the child never blocks on a full pipe.
            Ok(n) => {
                let room = CAP.saturating_sub(buf.len());
                buf.extend_from_slice(&chunk[..n.min(room)]);
            }
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

impl CommandRunner for RealRunner {
    fn run<'a>(&'a self, argv: &'a [String], timeout: Duration) -> RunFuture<'a> {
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
            let work = async {
                let (so, se, st) = tokio::join!(read_capped(out), read_capped(err), child.wait());
                (so, se, st)
            };
            if let Ok((stdout, stderr, st)) = Box::pin(tokio::time::timeout(timeout, work)).await {
                let status = st
                    .map_err(|e| ToolError::Failed(format!("wait {program}: {e}")))?
                    .code()
                    .unwrap_or(-1);
                Ok(CmdOutput {
                    status,
                    stdout,
                    stderr,
                })
            } else {
                // `work` was dropped, releasing the borrow; kill and reap.
                let _ = child.kill().await;
                Err(ToolError::Timeout)
            }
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

/// Scripted runner for tests: records calls, replies per program name.
#[derive(Debug, Default)]
pub struct FakeRunner {
    scripts: RefCell<HashMap<String, CmdOutput>>,
    calls: RefCell<Vec<Vec<String>>>,
    extra_exists: RefCell<Vec<String>>,
}

impl FakeRunner {
    /// Empty runner: every program is unavailable.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the reply for `program`; also makes it exist.
    pub fn script(&self, program: &str, out: CmdOutput) -> &Self {
        self.scripts.borrow_mut().insert(program.into(), out);
        self
    }

    /// Makes `program` exist without scripting a reply.
    pub fn set_exists(&self, program: &str) -> &Self {
        self.extra_exists.borrow_mut().push(program.into());
        self
    }

    /// Every argv run so far, in order (including unscripted ones).
    #[must_use]
    pub fn calls(&self) -> Vec<Vec<String>> {
        self.calls.borrow().clone()
    }
}

impl CommandRunner for FakeRunner {
    fn run<'a>(&'a self, argv: &'a [String], _timeout: Duration) -> RunFuture<'a> {
        Box::pin(async move {
            let prog = argv
                .first()
                .ok_or_else(|| ToolError::BadArgs("empty command".into()))?;
            self.calls.borrow_mut().push(argv.to_vec());
            self.scripts
                .borrow()
                .get(prog)
                .cloned()
                .ok_or_else(|| ToolError::Unavailable(prog.clone()))
        })
    }

    fn exists(&self, program: &str) -> bool {
        self.scripts.borrow().contains_key(program)
            || self.extra_exists.borrow().iter().any(|p| p == program)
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
        let pid = std::fs::read_to_string(&pidfile).unwrap();
        let proc = format!("/proc/{}", pid.trim());
        // Reaped, so the entry vanishes rather than lingering as a zombie.
        let deadline = Instant::now() + Duration::from_millis(300);
        while Path::new(&proc).exists() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!Path::new(&proc).exists(), "child still present");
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
