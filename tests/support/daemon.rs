//! A real `monod` in a temp XDG tree against the fake model, with the logging fake command
//! runner and test tools, and a socket client. Needs `mod fake_llm` at the crate root.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use mono::protocol::{ClientMsg, ServerMsg, Source, decode_server, encode_client};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};

use crate::fake_llm::Fake;

pub const CONFIRM_TIMEOUT: f64 = 0.3;
/// What monod runs first: a `mono-browser` unit a crashed run left behind is stopped.
pub const STARTUP_STOP: [&str; 4] = ["systemctl", "--user", "stop", "mono-browser"];
/// Appended to every `[test]` table: no background memory writer, so tests see exact model
/// request counts.
pub const DEFAULT_EXTRA: &str = "memory_writer = false\n";

pub struct Daemon {
    pub child: Child,
    pub dir: TempDir,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Daemon {
    pub fn sock(&self) -> PathBuf {
        self.dir.path().join("run/mono/mono.sock")
    }

    /// `$XDG_STATE_HOME/mono` of this daemon.
    pub fn state_dir(&self) -> PathBuf {
        self.dir.path().join("state/mono")
    }

    /// Every argv the fake runner saw, startup's included.
    pub fn raw_runner_log(&self) -> Vec<Vec<String>> {
        std::fs::read_to_string(self.dir.path().join("runner.log"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// Every argv the fake runner saw after startup's leftover-browser stop.
    pub fn runner_log(&self) -> Vec<Vec<String>> {
        let mut log = self.raw_runner_log();
        if log.first().is_some_and(|a| *a == STARTUP_STOP) {
            log.remove(0);
        }
        log
    }

    pub fn ran(&self, program: &str) -> bool {
        self.runner_log().iter().any(|a| a[0] == program)
    }
}

/// Starts monod with a config whose only model is `fake`.
pub fn spawn(fake: &Fake, turn_timeout: f64) -> Daemon {
    spawn_with(
        fake,
        turn_timeout,
        &json!([["wpctl", "get-volume", "Volume: 0.30\n"]]),
    )
}

/// [`spawn`] with the fake runner's scripted replies.
pub fn spawn_with(fake: &Fake, turn_timeout: f64, replies: &Value) -> Daemon {
    spawn_full(fake, turn_timeout, replies, None)
}

/// [`spawn_with`] with `[test] hypr_socket` set.
pub fn spawn_full(fake: &Fake, turn_timeout: f64, replies: &Value, hypr: Option<&Path>) -> Daemon {
    spawn_screen(fake, turn_timeout, replies, hypr, "false")
}

/// [`spawn_full`] with `[screen] enabled` set to `screen`. The other spawns turn it off: an
/// `auto` probe of the fake's `/v1/models` would wait out its 1 s timeout, since this thread
/// blocks until the socket is up.
pub fn spawn_screen(
    fake: &Fake,
    turn_timeout: f64,
    replies: &Value,
    hypr: Option<&Path>,
    screen: &str,
) -> Daemon {
    spawn_in(
        TempDir::new().unwrap(),
        fake,
        turn_timeout,
        replies,
        hypr,
        screen,
        "",
    )
}

/// Starts monod in `dir`, which may already hold state (a seeded `memory.db`). `extra_config`
/// is appended after [`DEFAULT_EXTRA`] inside `[test]`; it may open further tables. When it
/// sets `memory_writer`, [`DEFAULT_EXTRA`] is left out.
pub fn spawn_in(
    dir: TempDir,
    fake: &Fake,
    turn_timeout: f64,
    replies: &Value,
    hypr: Option<&Path>,
    screen: &str,
    extra_config: &str,
) -> Daemon {
    let llm = format!(
        "[llm]\norder = [\"local\"]\n\n[llm.local]\nurl = \"{}\"\nmodel = \"qwen4\"\n",
        fake.base_url()
    );
    spawn_llm(
        dir,
        &llm,
        &fake.root_url(),
        turn_timeout,
        replies,
        hypr,
        screen,
        extra_config,
    )
}

/// [`spawn_in`] with its own `[llm]` tables (`llm`); `root` is the fake for the tool
/// endpoints.
#[allow(clippy::too_many_arguments)]
pub fn spawn_llm(
    dir: TempDir,
    llm: &str,
    root: &str,
    turn_timeout: f64,
    replies: &Value,
    hypr: Option<&Path>,
    screen: &str,
    extra_config: &str,
) -> Daemon {
    let run = dir.path().join("run");
    std::fs::create_dir_all(&run).unwrap();
    std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o700)).unwrap();
    let cfg_dir = dir.path().join("config/mono");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::write(
        cfg_dir.join("config.toml"),
        format!(
            r#"
{llm}
[location]
name = "Lisbon"
lat = 38.72
lon = -9.14

[screen]
enabled = {screen}

[test]
confirm_timeout = {CONFIRM_TIMEOUT}
turn_timeout = {turn_timeout}
open_meteo = "{root}"
geocoding = "{root}"
ddg = "{root}"
commons = "{root}"
{hypr}
{default}{extra_config}
"#,
            default = if extra_config.contains("memory_writer") {
                ""
            } else {
                DEFAULT_EXTRA
            },
            hypr = hypr.map_or_else(String::new, |p| format!(
                "hypr_socket = {:?}",
                p.display().to_string()
            )),
        ),
    )
    .unwrap();
    let p = dir.path();
    let child = Command::new(env!("CARGO_BIN_EXE_monod"))
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", p.join("home"))
        .env("XDG_RUNTIME_DIR", p.join("run"))
        .env("XDG_CONFIG_HOME", p.join("config"))
        .env("XDG_STATE_HOME", p.join("state"))
        .env("XDG_CACHE_HOME", p.join("cache"))
        .env("XDG_DATA_HOME", p.join("data"))
        .env("XDG_DATA_DIRS", p.join("data-dirs"))
        .env("MONO_FAKE_RUNNER", "1")
        .env("MONO_FAKE_RUNNER_LOG", p.join("runner.log"))
        .env("MONO_FAKE_RUNNER_REPLIES", replies.to_string())
        .env("MONO_TEST_TOOLS", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let d = Daemon { child, dir };
    let end = Instant::now() + Duration::from_secs(5);
    while std::os::unix::net::UnixStream::connect(d.sock()).is_err() {
        assert!(Instant::now() < end, "socket never came up");
        std::thread::sleep(Duration::from_millis(10));
    }
    d
}

pub struct Client {
    r: BufReader<OwnedReadHalf>,
    w: OwnedWriteHalf,
}

impl Client {
    pub async fn connect(path: &Path) -> Self {
        let (r, w) = UnixStream::connect(path).await.unwrap().into_split();
        Self {
            r: BufReader::new(r),
            w,
        }
    }

    pub async fn send(&mut self, msg: &ClientMsg) {
        let mut line = encode_client(msg);
        line.push('\n');
        self.w.write_all(line.as_bytes()).await.unwrap();
    }

    pub async fn ask(&mut self, conv: &str, text: &str) {
        self.send(&ClientMsg::Ask {
            conv: conv.into(),
            text: text.into(),
            source: Source::Typed,
        })
        .await;
    }

    /// Next message within `wait`, or `None`.
    pub async fn try_recv(&mut self, wait: Duration) -> Option<ServerMsg> {
        let mut line = String::new();
        match tokio::time::timeout(wait, self.r.read_line(&mut line)).await {
            Ok(Ok(n)) if n > 0 => Some(decode_server(line.trim_end()).unwrap()),
            _ => None,
        }
    }

    pub async fn recv(&mut self) -> ServerMsg {
        self.try_recv(Duration::from_secs(5))
            .await
            .expect("no message within 5 s")
    }

    /// Messages up to and including the turn's `done` or `error`.
    pub async fn turn(&mut self) -> Vec<ServerMsg> {
        let mut out = Vec::new();
        loop {
            let m = self.recv().await;
            let end = matches!(m, ServerMsg::Done { .. } | ServerMsg::Error { .. });
            out.push(m);
            if end {
                return out;
            }
        }
    }
}
