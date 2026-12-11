//! Integration tests: spawn the real `monod` and talk to it over its socket.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use mono::protocol::{ClientMsg, ServerMsg, decode_server, encode_client};
use tempfile::TempDir;

struct Daemon {
    child: Child,
    dir: TempDir,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn env_cmd(bin: &str, dir: &Path) -> Command {
    let mut c = Command::new(bin);
    c.env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir.join("home"))
        .env("XDG_RUNTIME_DIR", dir.join("run"))
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .env("XDG_STATE_HOME", dir.join("state"))
        .env("XDG_CACHE_HOME", dir.join("cache"));
    c
}

fn sock(dir: &Path) -> PathBuf {
    dir.join("run/mono/mono.sock")
}

fn wait_for_socket(path: &Path) {
    let end = Instant::now() + Duration::from_secs(5);
    while Instant::now() < end {
        if UnixStream::connect(path).is_ok() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("socket never came up: {}", path.display());
}

/// Models and outbound endpoints on a closed port, so no test can reach a real server.
const CONFIG: &str = r#"
[llm.local]
url = "http://127.0.0.1:9/v1"

[llm.cpa]
url = "http://127.0.0.1:9/v1"

[test]
open_meteo = "http://127.0.0.1:9"
geocoding = "http://127.0.0.1:9"
ddg = "http://127.0.0.1:9"
commons = "http://127.0.0.1:9"
memory_writer = false
"#;

fn prepare() -> TempDir {
    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("run")).unwrap();
    std::fs::create_dir_all(dir.path().join("config/mono")).unwrap();
    std::fs::write(dir.path().join("config/mono/config.toml"), CONFIG).unwrap();
    std::fs::set_permissions(
        dir.path().join("run"),
        std::fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    dir
}

fn spawn_in(dir: TempDir) -> Daemon {
    let child = env_cmd(env!("CARGO_BIN_EXE_monod"), dir.path())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_for_socket(&sock(dir.path()));
    Daemon { child, dir }
}

fn spawn() -> Daemon {
    spawn_in(prepare())
}

struct Client {
    w: UnixStream,
    r: BufReader<UnixStream>,
}

impl Client {
    fn connect(path: &Path) -> Self {
        let w = UnixStream::connect(path).unwrap();
        w.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let r = BufReader::new(w.try_clone().unwrap());
        Self { w, r }
    }
    fn send_raw(&mut self, line: &str) {
        self.w.write_all(line.as_bytes()).unwrap();
        self.w.write_all(b"\n").unwrap();
    }
    fn send(&mut self, msg: &ClientMsg) {
        self.send_raw(&encode_client(msg));
    }
    fn recv(&mut self) -> ServerMsg {
        let mut line = String::new();
        self.r.read_line(&mut line).unwrap();
        decode_server(line.trim_end()).unwrap()
    }
}

fn hello() -> ClientMsg {
    ClientMsg::Hello {
        client: "test".into(),
    }
}

#[test]
fn status_round_trip() {
    let d = spawn();
    let mut c = Client::connect(&sock(d.dir.path()));
    c.send(&hello());
    c.send(&ClientMsg::Status);
    match c.recv() {
        ServerMsg::Status(s) => {
            assert_eq!(s.model, "qwen4");
            assert!(!s.slot_free);
        }
        other => panic!("expected status, got {other:?}"),
    }
}

#[test]
fn permissions() {
    let d = spawn();
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&d.dir.path().join("run/mono")), 0o700);
    assert_eq!(mode(&sock(d.dir.path())), 0o600);
}

#[test]
fn stale_socket_replaced() {
    let dir = prepare();
    std::fs::create_dir_all(dir.path().join("run/mono")).unwrap();
    std::fs::write(sock(dir.path()), b"stale").unwrap();
    let d = spawn_in(dir);
    let mut c = Client::connect(&sock(d.dir.path()));
    c.send(&ClientMsg::Status);
    assert!(matches!(c.recv(), ServerMsg::Status(_)));
}

#[test]
fn second_instance_refused() {
    let d = spawn();
    let out = env_cmd(env!("CARGO_BIN_EXE_monod"), d.dir.path())
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("monod is already running"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut c = Client::connect(&sock(d.dir.path()));
    c.send(&ClientMsg::Status);
    assert!(matches!(c.recv(), ServerMsg::Status(_)));
}

#[test]
fn bad_version() {
    let d = spawn();
    let mut c = Client::connect(&sock(d.dir.path()));
    // Speakable, with the detail only in the log.
    let said = ServerMsg::Error {
        conv: None,
        message: "I didn't understand that request.".into(),
    };
    c.send_raw(r#"{"v":2,"type":"status"}"#);
    assert_eq!(c.recv(), said);
    c.send_raw("not json");
    assert_eq!(c.recv(), said);
    c.send(&ClientMsg::Status);
    assert!(matches!(c.recv(), ServerMsg::Status(_)));
}

#[test]
fn oversized_line_closes_connection() {
    let d = spawn();
    let mut c = Client::connect(&sock(d.dir.path()));
    // The server may reset mid-write once it has seen enough; that is the point.
    let _ = c.w.write_all("x".repeat(70 * 1024).as_bytes());
    let _ = c.w.write_all(b"\n");
    // Closed (EOF or reset), not a read timeout.
    let mut rest = Vec::new();
    match c.r.read_to_end(&mut rest) {
        Ok(_) => {
            let text = String::from_utf8_lossy(&rest);
            assert!(
                text.is_empty() || text.contains("\"type\":\"error\""),
                "{text}"
            );
        }
        Err(e) => assert_ne!(e.kind(), std::io::ErrorKind::WouldBlock, "timed out"),
    }
}

#[test]
fn ask_without_model() {
    let d = spawn();
    let mut c = Client::connect(&sock(d.dir.path()));
    c.send(&ClientMsg::Ask {
        conv: "c1".into(),
        text: "hi".into(),
        source: mono::protocol::Source::Typed,
    });
    match c.recv() {
        ServerMsg::Error { conv, message } => {
            assert_eq!(conv.as_deref(), Some("c1"));
            assert_eq!(message, "I can't reach my brain right now.");
        }
        other => panic!("expected error, got {other:?}"),
    }
}

#[test]
fn announce_broadcast() {
    let d = spawn();
    let p = sock(d.dir.path());
    let mut a = Client::connect(&p);
    let mut b = Client::connect(&p);
    // Make sure both are registered before announcing.
    a.send(&ClientMsg::Status);
    b.send(&ClientMsg::Status);
    assert!(matches!(a.recv(), ServerMsg::Status(_)));
    assert!(matches!(b.recv(), ServerMsg::Status(_)));
    a.send(&ClientMsg::Announce {
        text: "timer done".into(),
    });
    for c in [&mut a, &mut b] {
        assert_eq!(
            c.recv(),
            ServerMsg::Announce {
                text: "timer done".into()
            }
        );
    }
}

#[test]
fn client_disconnect_is_survivable() {
    let d = spawn();
    let p = sock(d.dir.path());
    drop(Client::connect(&p));
    let mut a = Client::connect(&p);
    a.send(&ClientMsg::Announce { text: "x".into() });
    assert!(matches!(a.recv(), ServerMsg::Announce { .. }));
}

#[test]
fn monoctl_status() {
    let d = spawn();
    let out = env_cmd(env!("CARGO_BIN_EXE_monoctl"), d.dir.path())
        .arg("status")
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.lines().any(|l| l.starts_with("uptime_s:")),
        "{stdout}"
    );
    assert!(stdout.lines().any(|l| l == "memory: on"), "{stdout}");
}

#[test]
fn monoctl_announce_reaches_clients() {
    let d = spawn();
    let mut c = Client::connect(&sock(d.dir.path()));
    c.send(&ClientMsg::Status);
    assert!(matches!(c.recv(), ServerMsg::Status(_)));
    let out = env_cmd(env!("CARGO_BIN_EXE_monoctl"), d.dir.path())
        .args(["announce", "hi"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(c.recv(), ServerMsg::Announce { text: "hi".into() });
}

#[test]
fn monoctl_announce_without_daemon() {
    let dir = prepare();
    let out = env_cmd(env!("CARGO_BIN_EXE_monoctl"), dir.path())
        .args(["announce", "hi"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("monod isn't running"));
}

#[test]
fn monoctl_status_without_daemon() {
    let dir = prepare();
    let out = env_cmd(env!("CARGO_BIN_EXE_monoctl"), dir.path())
        .arg("status")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("monod isn't running"));
}

#[test]
fn sigterm_removes_socket() {
    let mut d = spawn();
    let pid = d.child.id().to_string();
    assert!(
        Command::new("kill")
            .args(["-TERM", &pid])
            .status()
            .unwrap()
            .success()
    );
    let status = d.child.wait().unwrap();
    assert!(status.success(), "{status:?}");
    assert!(!sock(d.dir.path()).exists());
}

#[test]
fn concurrent_start_one_wins() {
    let dir = prepare();
    let mut kids: Vec<Daemon> = (0..2)
        .map(|_| Daemon {
            child: env_cmd(env!("CARGO_BIN_EXE_monod"), dir.path())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
            dir: TempDir::new().unwrap(),
        })
        .collect();
    let end = Instant::now() + Duration::from_secs(5);
    let loser = loop {
        if let Some(i) = kids
            .iter_mut()
            .position(|k| k.child.try_wait().unwrap().is_some())
        {
            break i;
        }
        assert!(Instant::now() < end, "neither instance exited");
        std::thread::sleep(Duration::from_millis(10));
    };
    let status = kids[loser].child.wait().unwrap();
    assert!(!status.success());
    let mut err = String::new();
    kids[loser]
        .child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut err)
        .unwrap();
    assert!(err.contains("monod is already running"), "{err}");
    wait_for_socket(&sock(dir.path()));
    let mut c = Client::connect(&sock(dir.path()));
    c.send(&ClientMsg::Status);
    assert!(matches!(c.recv(), ServerMsg::Status(_)));
}

const FAKE_KEY: &str = "sk-test-not-a-real-key";

/// Runs `monoctl` in `dir`'s environment, with `MONO_CPA_CONFIG` pointing at a fixture.
fn setup_run(dir: &Path, cpa_yaml: &str, args: &[&str]) -> std::process::Output {
    let fixture = dir.join("cpa-config.yaml");
    std::fs::write(&fixture, cpa_yaml).unwrap();
    env_cmd(env!("CARGO_BIN_EXE_monoctl"), dir)
        .env("MONO_CPA_CONFIG", &fixture)
        .args(args)
        .output()
        .unwrap()
}

fn cpa_yaml(key: &str) -> String {
    format!("port: 8317\naccess:\n  api-keys:\n    - \"{key}\"\n    - \"sk-second\"\nother: 1\n")
}

fn key_path(dir: &Path) -> PathBuf {
    dir.join("config/mono/cpa.key")
}

#[test]
fn doctor_prints_a_config_line() {
    let d = spawn();
    // An empty PATH: doctor must not find, let alone run, a real `monoline`.
    let out = env_cmd(env!("CARGO_BIN_EXE_monoctl"), d.dir.path())
        .env("PATH", d.dir.path().join("nobin"))
        .arg("doctor")
        .output()
        .unwrap();
    let so = String::from_utf8_lossy(&out.stdout);
    assert!(so.lines().any(|l| l.starts_with("config: ok")), "{so}");
    assert!(so.lines().any(|l| l.starts_with("socket: ok")), "{so}");
}

#[test]
fn doctor_setup_writes_the_key_privately() {
    let dir = prepare();
    let out = setup_run(dir.path(), &cpa_yaml(FAKE_KEY), &["doctor", "--setup"]);
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "{all}");
    assert!(!all.contains(FAKE_KEY), "{all}");
    assert!(all.starts_with("wrote the CPA key to "), "{all}");
    let p = key_path(dir.path());
    assert_eq!(std::fs::read_to_string(&p).unwrap().trim(), FAKE_KEY);
    assert_eq!(
        std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn doctor_setup_creates_a_private_parent() {
    let dir = prepare();
    std::fs::remove_dir_all(dir.path().join("config")).unwrap();
    std::fs::create_dir_all(dir.path().join("config")).unwrap();
    let out = setup_run(dir.path(), &cpa_yaml(FAKE_KEY), &["doctor", "--setup"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir.path().join("config/mono")), 0o700);
}

#[test]
fn doctor_setup_keeps_a_different_key_without_force() {
    let dir = prepare();
    let p = key_path(dir.path());
    std::fs::write(&p, "sk-old\n").unwrap();
    let out = setup_run(dir.path(), &cpa_yaml(FAKE_KEY), &["doctor", "--setup"]);
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.status.code(), Some(1), "{all}");
    assert!(all.contains("key file exists; use --force"), "{all}");
    assert!(!all.contains(FAKE_KEY) && !all.contains("sk-old"), "{all}");
    assert_eq!(std::fs::read_to_string(&p).unwrap(), "sk-old\n");

    let out = setup_run(
        dir.path(),
        &cpa_yaml(FAKE_KEY),
        &["doctor", "--setup", "--force"],
    );
    assert!(out.status.success());
    assert_eq!(std::fs::read_to_string(&p).unwrap().trim(), FAKE_KEY);
    assert_eq!(
        std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn doctor_setup_without_a_key_fails_cleanly() {
    let dir = prepare();
    let out = setup_run(dir.path(), "port: 8317\n", &["doctor", "--setup"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(!key_path(dir.path()).exists());
}

#[test]
fn ask_reports_a_daemon_that_goes_away() {
    let dir = prepare();
    let sock_dir = dir.path().join("run/mono");
    std::fs::create_dir_all(&sock_dir).unwrap();
    let listener = std::os::unix::net::UnixListener::bind(sock_dir.join("mono.sock")).unwrap();
    let t = std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let mut line = String::new();
        // Read hello and the ask, then hang up without a done.
        let mut r = BufReader::new(s);
        r.read_line(&mut line).unwrap();
        r.read_line(&mut line).unwrap();
    });
    let out = env_cmd(env!("CARGO_BIN_EXE_monoctl"), dir.path())
        .args(["ask", "hello"])
        .output()
        .unwrap();
    t.join().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("monod went away"));
    assert!(out.stdout.is_empty());
}

#[test]
fn ask_without_a_daemon_says_so() {
    let dir = prepare();
    let out = env_cmd(env!("CARGO_BIN_EXE_monoctl"), dir.path())
        .args(["ask", "hello"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("monod isn't running"));
}

#[test]
fn doctor_setup_refuses_a_symlinked_key_file() {
    let dir = prepare();
    let p = key_path(dir.path());
    let target = dir.path().join("elsewhere.key");
    std::fs::write(&target, format!("{FAKE_KEY}\n")).unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o644)).unwrap();
    std::os::unix::fs::symlink(&target, &p).unwrap();
    let out = setup_run(dir.path(), &cpa_yaml(FAKE_KEY), &["doctor", "--setup"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("symlink"));
    let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o644);
}

/// Runs `bin` with `args` in `dir`'s environment; kills it after 5 s (a daemon that started).
fn run_briefly(bin: &str, dir: &Path, args: &[&str], path: Option<&str>) -> std::process::Output {
    let mut cmd = env_cmd(bin, dir);
    if let Some(p) = path {
        cmd.env("PATH", p);
    }
    let child = cmd
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = child.id().to_string();
    let watchdog = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(5));
        let _ = Command::new("kill").args(["-KILL", &pid]).status();
    });
    let out = child.wait_with_output().unwrap();
    drop(watchdog);
    out
}

#[test]
fn monod_help_and_unknown_args() {
    let dir = prepare();
    let out = run_briefly(env!("CARGO_BIN_EXE_monod"), dir.path(), &["--help"], None);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("usage: monod"));
    let out = run_briefly(env!("CARGO_BIN_EXE_monod"), dir.path(), &["--bogus"], None);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("usage: monod"));
    assert!(!sock(dir.path()).exists(), "monod started");
}

/// A `notify-send` that sleeps `delay` seconds, then records its argv in `dir/notified`.
fn fake_notify(dir: &Path, delay: u32) -> String {
    let bin = dir.join("fakebin");
    std::fs::create_dir_all(&bin).unwrap();
    let script = bin.join("notify-send");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\nsleep {delay}\necho \"$@\" >> '{}'\n",
            dir.join("notified").display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    format!(
        "{}:{}",
        bin.display(),
        std::env::var("PATH").unwrap_or_default()
    )
}

#[test]
fn monoctl_announce_notify_announces_first() {
    let d = spawn();
    let path = fake_notify(d.dir.path(), 2);
    let mut c = Client::connect(&sock(d.dir.path()));
    c.send(&ClientMsg::Status);
    assert!(matches!(c.recv(), ServerMsg::Status(_)));
    let t = Instant::now();
    let child = env_cmd(env!("CARGO_BIN_EXE_monoctl"), d.dir.path())
        .env("PATH", &path)
        .args(["announce", "--notify", "tea", "Tea is done."])
        .spawn()
        .unwrap();
    assert_eq!(
        c.recv(),
        ServerMsg::Announce {
            text: "Tea is done.".into()
        }
    );
    // A slow notification daemon does not hold up the spoken announce.
    assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{out:?}");
    let notified = std::fs::read_to_string(d.dir.path().join("notified")).unwrap();
    assert!(notified.contains("tea Tea is done."), "{notified}");
}

#[test]
fn monoctl_announce_notify_without_daemon_still_notifies() {
    let dir = prepare();
    let path = fake_notify(dir.path(), 0);
    let out = run_briefly(
        env!("CARGO_BIN_EXE_monoctl"),
        dir.path(),
        &["announce", "--notify", "tea", "Tea is done."],
        Some(&path),
    );
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("monod isn't running"));
    let notified = std::fs::read_to_string(dir.path().join("notified")).unwrap();
    assert!(notified.contains("Tea is done."), "{notified}");
}
