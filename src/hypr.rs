//! Hyprland request-socket client: one request per connection, JSON out, Lua in.
//!
//! Only addresses taken from `j/clients` ([`lua_address`]) and integers go into dispatch
//! strings; model text never does (Review Focus 1).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

use crate::tools::ToolError;

/// Whole-request limit.
pub const TIMEOUT: Duration = Duration::from_millis(500);
/// Largest reply read.
pub const MAX_REPLY: usize = 1 << 20;

/// What went wrong talking to Hyprland.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HyprError {
    /// No socket path: Hyprland isn't running or its environment is unset.
    #[error("no Hyprland socket")]
    NoSocket,
    /// Connecting, writing or reading failed.
    #[error("Hyprland I/O: {0}")]
    Io(String),
    /// No complete reply within [`TIMEOUT`].
    #[error("Hyprland timed out")]
    Timeout,
    /// The reply was too large or not the expected JSON.
    #[error("bad Hyprland reply: {0}")]
    Bad(String),
    /// A dispatch answered something other than `ok`.
    #[error("Hyprland rejected the command: {0}")]
    Rejected(String),
}

impl From<HyprError> for ToolError {
    fn from(e: HyprError) -> Self {
        match e {
            HyprError::NoSocket | HyprError::Io(_) | HyprError::Timeout => {
                Self::Unavailable("Hyprland".into())
            }
            HyprError::Bad(m) | HyprError::Rejected(m) => Self::Failed(m),
        }
    }
}

/// A workspace as a window reports it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Workspace {
    /// Number (negative for special workspaces).
    pub id: i64,
    /// Name.
    pub name: String,
}

/// One window from `j/clients` or `j/activewindow`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HClient {
    /// `0x…` address.
    pub address: String,
    /// Window class.
    pub class: String,
    /// Class when mapped.
    pub initial_class: String,
    /// Title (third-party text).
    pub title: String,
    /// Where it sits.
    pub workspace: Workspace,
    /// Floating.
    pub floating: bool,
    /// Fullscreen mode (0 none).
    pub fullscreen: u8,
    /// 0 is the focused window.
    #[serde(rename = "focusHistoryID")]
    pub focus_history_id: i64,
    /// Has a surface.
    pub mapped: bool,
    /// Hidden.
    pub hidden: bool,
    /// Process id.
    pub pid: i64,
}

/// One monitor from `j/monitors`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HMonitor {
    /// Connector name.
    pub name: String,
    /// Pixels.
    pub width: u32,
    /// Pixels.
    pub height: u32,
    /// Scale factor (an integer when whole).
    pub scale: f64,
    /// Has focus.
    pub focused: bool,
    /// Powered on.
    pub dpms_status: bool,
}

/// `Some("address:0x…")` for a window address Hyprland could have issued, else `None`.
#[must_use]
pub fn lua_address(a: &str) -> Option<String> {
    let hex = a.strip_prefix("0x")?;
    let ok = (1..=16).contains(&hex.len())
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    ok.then(|| format!("address:{a}"))
}

/// The Hyprland socket, or none.
#[derive(Debug, Clone, Default)]
pub struct Hypr {
    path: Option<PathBuf>,
}

impl Hypr {
    /// `$XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE/.socket.sock`; none when either
    /// variable is unset.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_vars(
            std::env::var_os("XDG_RUNTIME_DIR"),
            std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE"),
        )
    }

    /// [`Self::from_env`] over explicit values; empty counts as unset.
    #[must_use]
    pub fn from_vars(runtime: Option<OsString>, signature: Option<OsString>) -> Self {
        let set = |v: Option<OsString>| v.filter(|v| !v.is_empty());
        let path = set(runtime).zip(set(signature)).map(|(run, sig)| {
            [Path::new(&run), Path::new("hypr"), Path::new(&sig)]
                .iter()
                .collect::<PathBuf>()
                .join(".socket.sock")
        });
        Self { path }
    }

    /// A socket at `path`.
    #[must_use]
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self {
            path: Some(path.into()),
        }
    }

    /// No socket; every request is [`HyprError::NoSocket`].
    #[must_use]
    pub fn none() -> Self {
        Self { path: None }
    }

    /// Sends `cmd` and reads the reply to EOF, within [`TIMEOUT`] and [`MAX_REPLY`].
    ///
    /// # Errors
    /// See [`HyprError`].
    pub async fn request(&self, cmd: &str) -> Result<String, HyprError> {
        let path = self.path.as_deref().ok_or(HyprError::NoSocket)?;
        tokio::time::timeout(TIMEOUT, exchange(path, cmd))
            .await
            .map_err(|_| HyprError::Timeout)?
    }

    /// All windows.
    ///
    /// # Errors
    /// Request or JSON failure.
    pub async fn clients(&self) -> Result<Vec<HClient>, HyprError> {
        self.json("j/clients").await
    }

    /// The focused window, or `None` when nothing has focus.
    ///
    /// # Errors
    /// Request or JSON failure.
    pub async fn active_window(&self) -> Result<Option<HClient>, HyprError> {
        let reply = self.request("j/activewindow").await?;
        if reply.trim().is_empty() || reply.trim() == "{}" {
            return Ok(None);
        }
        serde_json::from_str(&reply)
            .map(Some)
            .map_err(|e| HyprError::Bad(e.to_string()))
    }

    /// All monitors.
    ///
    /// # Errors
    /// Request or JSON failure.
    pub async fn monitors(&self) -> Result<Vec<HMonitor>, HyprError> {
        self.json("j/monitors").await
    }

    /// Runs Lua through `/dispatch`.
    ///
    /// # Errors
    /// [`HyprError::Rejected`] unless Hyprland answers `ok`.
    pub async fn dispatch(&self, lua: &str) -> Result<(), HyprError> {
        match self.request(&format!("/dispatch {lua}")).await?.trim() {
            "ok" => Ok(()),
            other => Err(HyprError::Rejected(other.to_owned())),
        }
    }

    async fn json<T: serde::de::DeserializeOwned>(&self, cmd: &str) -> Result<T, HyprError> {
        serde_json::from_str(&self.request(cmd).await?).map_err(|e| HyprError::Bad(e.to_string()))
    }
}

async fn exchange(path: &Path, cmd: &str) -> Result<String, HyprError> {
    let io = |e: std::io::Error| HyprError::Io(e.to_string());
    let mut s = UnixStream::connect(path).await.map_err(io)?;
    s.write_all(cmd.as_bytes()).await.map_err(io)?;
    let mut buf = Vec::new();
    let cap = u64::try_from(MAX_REPLY).unwrap_or(u64::MAX);
    s.take(cap + 1).read_to_end(&mut buf).await.map_err(io)?;
    if buf.len() > MAX_REPLY {
        return Err(HyprError::Bad("reply too large".into()));
    }
    String::from_utf8(buf).map_err(|e| HyprError::Bad(e.to_string()))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    use crate::hypr_fake::FakeHypr;

    fn fixture(name: &str) -> String {
        std::fs::read_to_string(format!(
            "{}/tests/data/hypr/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    }

    fn fake() -> (tempfile::TempDir, FakeHypr, Hypr) {
        let dir = tempfile::tempdir().unwrap();
        let f = FakeHypr::start(dir.path());
        let h = Hypr::at(f.path());
        (dir, f, h)
    }

    #[tokio::test]
    async fn clients_parse() {
        let (_d, f, h) = fake();
        f.reply("j/clients", &fixture("clients.json"));
        let c = h.clients().await.unwrap();
        assert_eq!(c.len(), 3);
        assert_eq!(c[0].class, "kitty");
        assert_eq!(
            c[0].workspace,
            Workspace {
                id: 1,
                name: "1".into()
            }
        );
        assert_eq!(c[0].focus_history_id, 0);
        assert!(c[1].floating && c[1].fullscreen == 2);
        assert_eq!(c[1].initial_class, "brave-browser");
        assert!(!c[2].mapped && c[2].hidden && c[2].workspace.id == -1);
        assert_eq!(f.requests(), ["j/clients"]);
    }

    #[tokio::test]
    async fn monitors_parse_integer_scale() {
        let (_d, f, h) = fake();
        f.reply("j/monitors", &fixture("monitors.json"));
        let m = h.monitors().await.unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].width, m[0].height), (2560, 1440));
        assert!((m[0].scale - 1.0).abs() < f64::EPSILON);
        assert!(m[0].focused && m[0].dpms_status);
    }

    #[tokio::test]
    async fn active_window_empty_is_none() {
        let (_d, f, h) = fake();
        f.reply("j/activewindow", "{}");
        assert_eq!(h.active_window().await.unwrap(), None);
        let one: serde_json::Value = serde_json::from_str(&fixture("clients.json")).unwrap();
        let (_d2, f2, h2) = fake();
        f2.reply("j/activewindow", &one[0].to_string());
        assert_eq!(h2.active_window().await.unwrap().unwrap().class, "kitty");
    }

    #[tokio::test]
    async fn bad_json_is_bad() {
        let (_d, f, h) = fake();
        f.reply("j/clients", "not json");
        assert!(matches!(h.clients().await, Err(HyprError::Bad(_))));
    }

    #[tokio::test]
    async fn dispatch_ok() {
        let (_d, f, h) = fake();
        f.reply("/dispatch", "ok");
        h.dispatch("hl.dsp.no_op()").await.unwrap();
        assert_eq!(f.requests(), ["/dispatch hl.dsp.no_op()"]);
    }

    #[tokio::test]
    async fn dispatch_rejected() {
        let (_d, f, h) = fake();
        f.reply("/dispatch", "Invalid dispatcher");
        assert_eq!(
            h.dispatch("nope()").await,
            Err(HyprError::Rejected("Invalid dispatcher".into()))
        );
    }

    #[tokio::test]
    async fn no_socket() {
        let start = Instant::now();
        assert_eq!(
            Hypr::none().request("j/clients").await,
            Err(HyprError::NoSocket)
        );
        assert_eq!(Hypr::none().dispatch("x").await, Err(HyprError::NoSocket));
        assert!(start.elapsed() < Duration::from_millis(50));
    }

    #[tokio::test]
    async fn missing_socket_file_is_io() {
        let h = Hypr::at("/nonexistent/.socket.sock");
        assert!(matches!(
            h.request("j/clients").await,
            Err(HyprError::Io(_))
        ));
    }

    #[tokio::test]
    async fn slow_socket() {
        let (_d, f, h) = fake();
        f.hang("j/clients");
        let start = Instant::now();
        assert_eq!(h.request("j/clients").await, Err(HyprError::Timeout));
        let took = start.elapsed();
        assert!(
            took >= Duration::from_millis(450) && took < Duration::from_millis(1500),
            "{took:?}"
        );
    }

    #[tokio::test]
    async fn oversize_reply_is_bad() {
        let (_d, f, h) = fake();
        f.reply("j/clients", &"x".repeat(MAX_REPLY + 10));
        assert!(matches!(
            h.request("j/clients").await,
            Err(HyprError::Bad(_))
        ));
    }

    #[test]
    fn from_vars_builds_the_socket_path() {
        let os = |s: &str| Some(OsString::from(s));
        assert_eq!(
            Hypr::from_vars(os("/run/u"), os("sig")).path.as_deref(),
            Some(Path::new("/run/u/hypr/sig/.socket.sock"))
        );
        assert_eq!(Hypr::from_vars(None, os("sig")).path, None);
        assert_eq!(Hypr::from_vars(os("/run/u"), None).path, None);
        assert_eq!(Hypr::from_vars(os("/run/u"), os("")).path, None);
    }

    #[test]
    fn lua_address_validates() {
        assert_eq!(lua_address("0x5a1b"), Some("address:0x5a1b".into()));
        assert_eq!(
            lua_address("0xffffffffffffffff").as_deref(),
            Some("address:0xffffffffffffffff")
        );
        for bad in [
            "0xZZ",
            "0x1\"}",
            "",
            "0x",
            "5a1b",
            "0X1",
            "0xABC",
            "0x12345678901234567",
            "0x1 ",
        ] {
            assert_eq!(lua_address(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn errors_map_to_tool_errors() {
        assert_eq!(
            ToolError::from(HyprError::NoSocket),
            ToolError::Unavailable("Hyprland".into())
        );
        assert_eq!(
            ToolError::from(HyprError::Timeout),
            ToolError::Unavailable("Hyprland".into())
        );
        assert!(matches!(
            ToolError::from(HyprError::Rejected("x".into())),
            ToolError::Failed(_)
        ));
    }
}
