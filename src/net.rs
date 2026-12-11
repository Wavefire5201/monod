//! Outbound HTTP for tools: public addresses only, pinned DNS, capped bodies.
//!
//! Every web guard (`web_fetch`, the display download, `play_video`, the agent browser) uses
//! [`check_url`]'s rule: each hop's host resolves through [`NetPolicy::resolve`], and any
//! non-public answer is refused unless the policy exempts it (Review Focus 2).

use std::io::Write as _;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

use reqwest::header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE, LOCATION};
use url::{Host, Url};

use crate::tools::{NetPolicy, ToolCtx, ToolError};

/// Refusal for a private, local or otherwise non-public address (ruling #20).
pub const PRIVATE: &str = "I can't open local or private addresses.";
/// Refusal for a compressed or otherwise encoded body (ruling #18).
pub const ENCODED: &str = "I can't read that page.";
/// Refusal for a redirect to something other than `http`/`https` (`file:`, `ftp:`).
pub const NOT_WEB: &str = "I can't open that address.";
/// Redirects followed before giving up.
pub const MAX_REDIRECTS: usize = 5;

/// A fetched body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fetched {
    /// The final response's status code (a success: 200, 202…).
    pub status: u16,
    /// Where the redirects ended.
    pub final_url: Url,
    /// The `Content-Type` header, or empty.
    pub content_type: String,
    /// The body, at most the cap.
    pub body: Vec<u8>,
}

/// Whether `ip` is a public unicast address. False for loopback, private, link-local, CGNAT,
/// ULA, unspecified, broadcast, documentation, multicast, reserved and `0.0.0.0/8`, and for
/// IPv4-mapped, IPv4-translated, NAT64 and 6to4 forms of those; Teredo and local-use NAT64
/// are never public.
#[must_use]
pub fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4_public(v4),
        IpAddr::V6(v6) => v6_public(v6),
    }
}

fn v4_public(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    let local = a == 0
        || a == 10
        || a == 127
        || a >= 224 // multicast, reserved, broadcast
        || (a == 100 && (64..128).contains(&b))
        || (a == 169 && b == 254)
        || (a == 172 && (16..32).contains(&b))
        || (a == 192 && b == 168)
        || (a == 192 && b == 0 && (c == 0 || c == 2))
        || (a == 198 && (b == 18 || b == 19))
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113);
    !local
}

fn v6_public(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return v4_public(v4);
    }
    let s = ip.segments();
    let embedded =
        |hi: u16, lo: u16| v4_public(Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo)));
    // NAT64 64:ff9b::/96 and IPv4-translated ::ffff:0:0/96.
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] || s[..6] == [0, 0, 0, 0, 0xffff, 0] {
        return embedded(s[6], s[7]);
    }
    if s[0] == 0x2002 {
        return embedded(s[1], s[2]);
    }
    let local = s[..6] == [0; 6] // ::, ::1 and IPv4-compatible
        || ip.is_multicast()
        || (s[0] & 0xfe00) == 0xfc00 // ULA
        || (s[0] & 0xffc0) == 0xfe80 // link-local
        || (s[0] & 0xffc0) == 0xfec0 // site-local
        || (s[0] == 0x2001 && s[1] == 0x0db8) // documentation
        || (s[0] == 0x3fff && s[1] < 0x1000) // documentation 3fff::/20
        || s[..4] == [0x100, 0, 0, 0] // discard
        || (s[0] == 0x2001 && s[1] == 0) // Teredo 2001::/32
        || s[..3] == [0x64, 0xff9b, 1]; // local-use NAT64 64:ff9b:1::/48
    !local
}

/// Resolves `url`'s host through the policy and returns every checked address, to pin to.
/// An exempt host (`allow_private`, or its `host:port` in `allow_hosts`) may be private.
///
/// # Errors
/// `Refused(PRIVATE)` when any answer is non-public and not exempt; `Failed` when the name
/// doesn't resolve; `BadArgs` without a host or port.
pub async fn check_url(net: &NetPolicy, url: &Url) -> Result<Vec<SocketAddr>, ToolError> {
    let bad = || ToolError::BadArgs("not a web address".into());
    let port = url.port_or_known_default().ok_or_else(bad)?;
    let ips = match url.host().ok_or_else(bad)? {
        Host::Ipv4(ip) => vec![IpAddr::V4(ip)],
        Host::Ipv6(ip) => vec![IpAddr::V6(ip)],
        Host::Domain(d) => (net.resolve)(d)
            .await
            .map_err(|e| ToolError::Failed(format!("resolving {d}: {e}")))?,
    };
    if ips.is_empty() {
        return Err(ToolError::Failed("no address".into()));
    }
    let host_port = format!("{}:{port}", url.host_str().unwrap_or_default());
    let exempt = net.allow_private
        || net
            .allow_hosts
            .iter()
            .any(|h| h.eq_ignore_ascii_case(&host_port));
    if !exempt && !ips.iter().copied().all(is_public) {
        return Err(ToolError::Refused(PRIVATE.into()));
    }
    Ok(ips
        .into_iter()
        .map(|ip| SocketAddr::new(ip, port))
        .collect())
}

/// GETs `url`, following up to [`MAX_REDIRECTS`] checked redirects, and reads at most
/// `max_bytes` of body within `timeout`.
///
/// # Errors
/// `Refused(PRIVATE)` for a private address at any hop, `Refused(ENCODED)` for an encoded
/// body, `Failed("too large")` past the cap, `Timeout`, and `Failed` for transport errors and
/// non-success statuses.
pub async fn get_capped(
    ctx: &ToolCtx,
    url: &Url,
    max_bytes: usize,
    timeout: Duration,
) -> Result<Fetched, ToolError> {
    fetch(ctx, url, max_bytes, timeout, Over::Fail, |_, _| {
        Ok(max_bytes)
    })
    .await
}

/// Like [`get_capped`], but `check` sees the final URL and the `Content-Type` (or empty)
/// before any body byte is read and returns how many bytes to read (at most `max_bytes`); a
/// longer body is cut to that many bytes instead of failing, and the rest is not read.
///
/// # Errors
/// As [`get_capped`] without `too large`, plus whatever `check` returns.
pub async fn get_prefix(
    ctx: &ToolCtx,
    url: &Url,
    max_bytes: usize,
    timeout: Duration,
    check: impl FnOnce(&Url, &str) -> Result<usize, ToolError>,
) -> Result<Fetched, ToolError> {
    fetch(ctx, url, max_bytes, timeout, Over::Cut, check).await
}

/// What a body past the cap does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Over {
    /// `Failed("too large")`.
    Fail,
    /// Stops reading; the body is its first `max` bytes.
    Cut,
}

async fn fetch(
    ctx: &ToolCtx,
    url: &Url,
    max_bytes: usize,
    timeout: Duration,
    over: Over,
    check: impl FnOnce(&Url, &str) -> Result<usize, ToolError>,
) -> Result<Fetched, ToolError> {
    let fetch = async {
        let (final_url, mut resp) = open(ctx, url).await?;
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        let status = resp.status().as_u16();
        let max_bytes = check(&final_url, &content_type)?.min(max_bytes);
        let mut body = Vec::new();
        read_capped(&mut resp, max_bytes as u64, over, |c| {
            body.extend_from_slice(c);
            Ok(())
        })
        .await?;
        Ok(Fetched {
            status,
            final_url,
            content_type,
            body,
        })
    };
    tokio::time::timeout(timeout, fetch)
        .await
        .unwrap_or(Err(ToolError::Timeout))
}

/// Like [`get_capped`], but streams the body to `path` through `path.part` and returns the
/// byte count. The part file is removed on any error, and when the future is dropped.
///
/// # Errors
/// As [`get_capped`], plus `Failed` when the file can't be written.
pub async fn download_to(
    ctx: &ToolCtx,
    url: &Url,
    path: &Path,
    max_bytes: u64,
    timeout: Duration,
) -> Result<u64, ToolError> {
    let place = |_: &Url, _: &str| Ok(path.to_path_buf());
    let (_, n) = download_checked(ctx, url, max_bytes, timeout, place).await?;
    Ok(n)
}

/// Like [`download_to`], but `place` sees the final URL and the `Content-Type` (or empty)
/// before any body byte is read, and returns where the body goes or refuses.
///
/// # Errors
/// As [`download_to`], plus whatever `place` returns.
pub async fn download_checked(
    ctx: &ToolCtx,
    url: &Url,
    max_bytes: u64,
    timeout: Duration,
    place: impl FnOnce(&Url, &str) -> Result<PathBuf, ToolError>,
) -> Result<(PathBuf, u64), ToolError> {
    let fetch = async {
        let (final_url, mut resp) = open(ctx, url).await?;
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        let path = place(&final_url, content_type)?;
        let mut part = PartFile::create(part_path(&path))?;
        let file = &mut part.file;
        let n = read_capped(&mut resp, max_bytes, Over::Fail, |c| {
            file.write_all(c).map_err(io_failed)
        })
        .await?;
        part.finish(&path)?;
        Ok((path, n))
    };
    tokio::time::timeout(timeout, fetch)
        .await
        .unwrap_or(Err(ToolError::Timeout))
}

/// The HTTP status of a non-success response, from the `Failed` that [`get_capped`] and
/// friends return for it.
#[must_use]
pub fn http_status(e: &ToolError) -> Option<u16> {
    let ToolError::Failed(m) = e else {
        return None;
    };
    m.strip_prefix("http ")?.get(..3)?.parse().ok()
}

/// A `.part` file that removes itself unless [`PartFile::finish`] renamed it into place.
struct PartFile {
    path: PathBuf,
    file: std::fs::File,
    done: bool,
}

impl PartFile {
    /// Replaces any stale part (a symlink there is removed, never followed) and creates the
    /// file exclusively.
    fn create(path: PathBuf) -> Result<Self, ToolError> {
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(io_failed(e)),
            _ => {}
        }
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(io_failed)?;
        Ok(Self {
            path,
            file,
            done: false,
        })
    }

    fn finish(mut self, to: &Path) -> Result<(), ToolError> {
        self.file.flush().map_err(io_failed)?;
        std::fs::rename(&self.path, to).map_err(io_failed)?;
        self.done = true;
        Ok(())
    }
}

impl Drop for PartFile {
    fn drop(&mut self) {
        if !self.done {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn part_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

/// `User-Agent` for every request; no personal contact (ruling #33).
fn user_agent() -> String {
    format!("mono/{} (local desktop assistant)", crate::VERSION)
}

/// Follows redirects by hand, checking and pinning every hop, up to a success response with
/// an identity body.
async fn open(ctx: &ToolCtx, start: &Url) -> Result<(Url, reqwest::Response), ToolError> {
    let mut url = start.clone();
    for hop in 0..=MAX_REDIRECTS {
        let web = matches!(url.scheme(), "http" | "https")
            && url.username().is_empty()
            && url.password().is_none();
        if !web {
            return Err(if hop == 0 {
                ToolError::BadArgs("not a web address".into())
            } else {
                ToolError::Refused(NOT_WEB.into())
            });
        }
        let addrs = check_url(&ctx.net, &url).await?;
        let resp = pinned_client(&url, &addrs)?
            .get(url.clone())
            .header(ACCEPT_ENCODING, "identity")
            .send()
            .await
            .map_err(transport)?;
        let status = resp.status();
        if status.is_redirection()
            && let Some(loc) = resp.headers().get(LOCATION)
        {
            let next = loc
                .to_str()
                .ok()
                .and_then(|l| url.join(l).ok())
                .ok_or_else(|| ToolError::Failed("bad redirect".into()))?;
            url = next;
            continue;
        }
        if !status.is_success() {
            return Err(ToolError::Failed(format!("http {status}")));
        }
        let identity = resp.headers().get(CONTENT_ENCODING).is_none_or(|v| {
            v.to_str()
                .is_ok_and(|e| e.trim().eq_ignore_ascii_case("identity"))
        });
        if !identity {
            return Err(ToolError::Refused(ENCODED.into()));
        }
        return Ok((url, resp));
    }
    Err(ToolError::Failed("too many redirects".into()))
}

/// A one-hop client that connects only to the checked `addrs`: no proxy (ruling #19), no
/// redirects, and no DNS of its own, so a second answer can't differ from the checked ones.
fn pinned_client(url: &Url, addrs: &[SocketAddr]) -> Result<reqwest::Client, ToolError> {
    crate::llm::install_crypto();
    let mut b = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(NoDns)
        .connect_timeout(Duration::from_secs(5))
        .user_agent(user_agent());
    if let Some(Host::Domain(d)) = url.host() {
        b = b.resolve_to_addrs(d, addrs);
    }
    b.build().map_err(transport)
}

/// Refuses every lookup; only the pinned override answers.
struct NoDns;

impl reqwest::dns::Resolve for NoDns {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let msg = format!("{} is not pinned", name.as_str());
        Box::pin(async move { Err(msg.into()) })
    }
}

/// Reads the body chunk by chunk up to `max` wire bytes; past them it fails or, with
/// [`Over::Cut`], hands on the part that fits and stops.
async fn read_capped(
    resp: &mut reqwest::Response,
    max: u64,
    over: Over,
    mut sink: impl FnMut(&[u8]) -> Result<(), ToolError>,
) -> Result<u64, ToolError> {
    let too_large = || ToolError::Failed("too large".into());
    if over == Over::Fail && resp.content_length().is_some_and(|n| n > max) {
        return Err(too_large());
    }
    let mut total = 0_u64;
    while let Some(chunk) = resp.chunk().await.map_err(transport)? {
        let room = max - total;
        if chunk.len() as u64 > room {
            if over == Over::Fail {
                return Err(too_large());
            }
            // `room` is below this chunk's length, so it fits in usize.
            sink(
                chunk
                    .get(..usize::try_from(room).unwrap_or(0))
                    .unwrap_or_default(),
            )?;
            return Ok(max);
        }
        total += chunk.len() as u64;
        sink(&chunk)?;
        // Full: a cut body stops here rather than wait for a byte it would drop.
        if over == Over::Cut && total == max {
            break;
        }
    }
    Ok(total)
}

#[allow(clippy::needless_pass_by_value)]
fn transport(e: reqwest::Error) -> ToolError {
    ToolError::Failed(format!("http: {e}"))
}

#[allow(clippy::needless_pass_by_value)]
fn io_failed(e: std::io::Error) -> ToolError {
    ToolError::Failed(format!("writing: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{FakeRunner, NetPolicy, ToolCtx, ToolError, test_ctx};
    use axum::Router;
    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode, header};
    use axum::response::{IntoResponse, Response};
    use axum::routing::get;
    use std::net::{IpAddr, Ipv4Addr};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    use tokio::io::AsyncWriteExt;
    use url::Url;

    const T: Duration = Duration::from_secs(5);

    fn refused_private() -> ToolError {
        ToolError::Refused("I can't open local or private addresses.".into())
    }

    #[test]
    fn is_public_table() {
        for s in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.1.1",
            "100.64.0.1",
            "::1",
            "fd00::1",
            "::ffff:127.0.0.1",
            "0.0.0.0",
            "0.1.2.3",
            "255.255.255.255",
            "224.0.0.1",
            "192.0.2.1",
            "198.51.100.1",
            "203.0.113.1",
            "::",
            "fe80::1",
            "ff02::1",
            "2001:db8::1",
            "::ffff:10.0.0.1",
            "64:ff9b::7f00:1",
            "2002:7f00:1::1",
            // Boundaries.
            "198.18.0.0",
            "198.19.255.255",
            "240.0.0.1",
            "239.255.255.255",
            "100.127.255.255",
            "172.31.255.255",
            // Teredo, local-use NAT64, IPv4-translated.
            "2001::1",
            "2001:0:4136:e378:8000:63bf:3fff:fdd2",
            "64:ff9b:1::1",
            "64:ff9b:1:ffff::808:808",
            "::ffff:0:127.0.0.1",
            "::ffff:0:10.0.0.1",
        ] {
            assert!(!is_public(s.parse().unwrap()), "{s}");
        }
        for s in [
            "93.184.215.14",
            "2606:4700::1",
            "1.1.1.1",
            "::ffff:1.1.1.1",
            "198.17.255.255",
            "198.20.0.0",
            "223.255.255.254",
            "100.128.0.0",
            "100.63.255.255",
            "172.32.0.0",
            "172.15.255.255",
            "2001:1::1",
            "2001:4860::8888",
            "64:ff9b::808:808",
            "::ffff:0:1.1.1.1",
        ] {
            assert!(is_public(s.parse().unwrap()), "{s}");
        }
    }

    #[derive(Default)]
    struct Fake {
        /// Path and `Accept-Encoding` of every request seen.
        seen: Mutex<Vec<(String, String)>>,
    }

    fn note(f: &Fake, path: &str, h: &HeaderMap) {
        let enc = h
            .get(header::ACCEPT_ENCODING)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        f.seen.lock().unwrap().push((path.into(), enc));
    }

    /// A route that notes the request and redirects to `to`.
    fn redirect(path: &'static str, to: &'static str) -> axum::routing::MethodRouter<Arc<Fake>> {
        get(move |State(f): State<Arc<Fake>>, h: HeaderMap| async move {
            note(&f, path, &h);
            (StatusCode::FOUND, [(header::LOCATION, to)])
        })
    }

    async fn serve() -> (Arc<Fake>, Url) {
        let fake = Arc::new(Fake::default());
        let app = Router::new()
            .route(
                "/",
                get(|State(f): State<Arc<Fake>>, h: HeaderMap| async move {
                    note(&f, "/", &h);
                    ([(header::CONTENT_TYPE, "text/plain")], "hello")
                }),
            )
            .route(
                "/hang",
                get(|| async { std::future::pending::<&'static str>().await }),
            )
            .route(
                "/gzip",
                get(|State(f): State<Arc<Fake>>, h: HeaderMap| async move {
                    note(&f, "/gzip", &h);
                    // One chunk, then nothing: reading the whole body would hang.
                    let body = futures_util::stream::once(async {
                        Ok::<_, std::io::Error>(vec![0x1f_u8, 0x8b, 8, 0])
                    })
                    .chain(futures_util::stream::pending());
                    Response::builder()
                        .header(header::CONTENT_ENCODING, "gzip")
                        .body(Body::from_stream(body))
                        .unwrap()
                }),
            )
            .route(
                "/slow",
                get(|| async {
                    // One chunk, then the body never ends.
                    let body = futures_util::stream::once(async {
                        Ok::<_, std::io::Error>(vec![1_u8; 10])
                    })
                    .chain(futures_util::stream::pending());
                    Body::from_stream(body).into_response()
                }),
            )
            .route(
                "/file",
                get(|| async { ([(header::CONTENT_TYPE, "image/png")], vec![7_u8; 100_000]) }),
            )
            .route(
                "/sized",
                get(|| async { vec![0_u8; 3 << 20].into_response() }),
            )
            .route(
                "/stream",
                get(|| async {
                    let chunks = futures_util::stream::iter(
                        (0..48).map(|_| Ok::<_, std::io::Error>(vec![0_u8; 64 << 10])),
                    );
                    Body::from_stream(chunks).into_response()
                }),
            )
            .route("/hop", redirect("/hop", "/"))
            .route("/private", redirect("/private", "http://10.0.0.1/"))
            .route(
                "/to-intranet",
                redirect("/to-intranet", "http://intranet.test/"),
            )
            .route("/to-file", redirect("/to-file", "file:///etc/passwd"))
            .route("/to-ftp", redirect("/to-ftp", "ftp://x.org/"))
            .route("/loop", redirect("/loop", "/loop"))
            .route(
                "/limited",
                get(|| async { (StatusCode::TOO_MANY_REQUESTS, "slow down") }),
            )
            .with_state(fake.clone());
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = Url::parse(&format!("http://{}", l.local_addr().unwrap())).unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        (fake, url)
    }

    use futures_util::StreamExt as _;

    fn ctx(net: NetPolicy) -> ToolCtx {
        let mut c = test_ctx(Rc::new(FakeRunner::new()));
        c.net = net;
        c
    }

    /// Policy exempting the fake's `host:port`.
    fn exempt(base: &Url) -> NetPolicy {
        NetPolicy {
            allow_hosts: vec![format!(
                "{}:{}",
                base.host_str().unwrap(),
                base.port().unwrap()
            )],
            ..NetPolicy::default()
        }
    }

    fn at(base: &Url, path: &str) -> Url {
        base.join(path).unwrap()
    }

    #[tokio::test]
    async fn refuses_loopback_without_override() {
        let (f, base) = serve().await;
        let c = ctx(NetPolicy::default());
        assert_eq!(
            get_capped(&c, &base, 1000, T).await.unwrap_err(),
            refused_private()
        );
        assert!(f.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn exempt_host_fetches_with_identity_encoding() {
        let (f, base) = serve().await;
        let c = ctx(exempt(&base));
        let got = get_capped(&c, &at(&base, "/hop"), 1000, T).await.unwrap();
        assert_eq!(got.body, b"hello");
        assert_eq!(got.content_type, "text/plain");
        assert_eq!(got.final_url, at(&base, "/"));
        let seen = f.seen.lock().unwrap().clone();
        assert_eq!(
            seen,
            [
                ("/hop".into(), "identity".into()),
                ("/".into(), "identity".into())
            ]
        );
    }

    #[tokio::test]
    async fn allow_private_fetches() {
        let (_f, base) = serve().await;
        let c = ctx(NetPolicy {
            allow_private: true,
            ..NetPolicy::default()
        });
        assert_eq!(get_capped(&c, &base, 1000, T).await.unwrap().body, b"hello");
    }

    #[tokio::test]
    async fn resolver_seam() {
        let (f, base) = serve().await;
        let port = base.port().unwrap();
        let lo = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let ten = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1));
        // A private answer is refused before anything connects.
        let c = ctx(NetPolicy::fixed(&[("intranet.test", ten)]));
        let u = Url::parse("http://intranet.test/").unwrap();
        assert_eq!(
            get_capped(&c, &u, 1000, T).await.unwrap_err(),
            refused_private()
        );
        assert_eq!(check_url(&c.net, &u).await.unwrap_err(), refused_private());
        // Unknown names fail; nothing falls back to real DNS.
        let u = Url::parse("http://unknown.test/").unwrap();
        assert!(matches!(
            get_capped(&c, &u, 1000, T).await.unwrap_err(),
            ToolError::Failed(_)
        ));
        // A name pinned to the fake's address, exempted by host:port, works.
        let mut net = NetPolicy::fixed(&[("fake.test", lo)]);
        net.allow_hosts = vec![format!("fake.test:{port}")];
        let c = ctx(net);
        let u = Url::parse(&format!("http://fake.test:{port}/")).unwrap();
        let got = get_capped(&c, &u, 1000, T).await.unwrap();
        assert_eq!(got.body, b"hello");
        assert_eq!(got.final_url.host_str(), Some("fake.test"));
        assert_eq!(f.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn pins_every_checked_answer() {
        let (f, base) = serve().await;
        let port = base.port().unwrap();
        // Nothing listens on 127.0.0.2 at the fake's port; the second answer must be tried.
        let dead = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
        let lo = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let mut net = NetPolicy::fixed(&[("fake.test", dead), ("fake.test", lo)]);
        net.allow_hosts = vec![format!("fake.test:{port}")];
        let c = ctx(net);
        let u = Url::parse(&format!("http://fake.test:{port}/")).unwrap();
        assert_eq!(get_capped(&c, &u, 1000, T).await.unwrap().body, b"hello");
        assert_eq!(
            check_url(&c.net, &u).await.unwrap(),
            [(dead, port).into(), (lo, port).into()]
        );
        assert_eq!(f.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn redirect_to_private_refused() {
        let (f, base) = serve().await;
        let c = ctx(exempt(&base));
        let start = Instant::now();
        let e = get_capped(&c, &at(&base, "/private"), 1000, T)
            .await
            .unwrap_err();
        assert_eq!(e, refused_private());
        // Refused at once: a connect to 10.0.0.1 would hang or fail as a transport error.
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(f.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn numeric_hosts_refused() {
        let (f, base) = serve().await;
        let port = base.port().unwrap();
        let c = ctx(NetPolicy::default());
        for host in [
            "2130706433",
            "0x7f.1",
            "[::ffff:7f00:1]",
            "127.1",
            "[::ffff:0:7f00:1]",
        ] {
            let u = Url::parse(&format!("http://{host}:{port}/")).unwrap();
            assert_eq!(
                get_capped(&c, &u, 1000, T).await.unwrap_err(),
                refused_private(),
                "{host}"
            );
        }
        assert!(f.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn redirect_to_private_name_refused() {
        let (f, base) = serve().await;
        let mut net = NetPolicy::fixed(&[("intranet.test", IpAddr::V4(Ipv4Addr::LOCALHOST))]);
        net.allow_hosts = exempt(&base).allow_hosts;
        let c = ctx(net);
        let e = get_capped(&c, &at(&base, "/to-intranet"), 1000, T)
            .await
            .unwrap_err();
        assert_eq!(e, refused_private());
        assert_eq!(f.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn redirect_to_non_web_refused() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        for path in ["/to-file", "/to-ftp"] {
            let e = get_capped(&c, &at(&base, path), 1000, T).await.unwrap_err();
            assert_eq!(e, ToolError::Refused(NOT_WEB.into()), "{path}");
        }
    }

    #[tokio::test]
    async fn too_many_redirects_fail() {
        let (f, base) = serve().await;
        let c = ctx(exempt(&base));
        let e = get_capped(&c, &at(&base, "/loop"), 1000, T)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Failed("too many redirects".into()));
        assert_eq!(f.seen.lock().unwrap().len(), 6);
    }

    #[tokio::test]
    async fn gzip_refused() {
        let (f, base) = serve().await;
        let c = ctx(exempt(&base));
        let e = get_capped(&c, &at(&base, "/gzip"), 1 << 20, T)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Refused("I can't read that page.".into()));
        assert_eq!(
            f.seen.lock().unwrap().clone(),
            [("/gzip".into(), "identity".into())]
        );
    }

    #[tokio::test]
    async fn cap() {
        // A raw server, so the test sees exactly when the client stops reading.
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = Url::parse(&format!("http://{}/", l.local_addr().unwrap())).unwrap();
        let sent = Arc::new(AtomicUsize::new(0));
        let server = {
            let sent = sent.clone();
            tokio::spawn(async move {
                let (mut s, _) = l.accept().await.unwrap();
                let mut req = [0_u8; 1024];
                let _ = tokio::io::AsyncReadExt::read(&mut s, &mut req).await;
                s.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
                let chunk = vec![b'x'; 64 << 10];
                for i in 0..48 {
                    // Past 2.5 MB, send the rest only if the client is still there: a capped
                    // client hangs up (read sees EOF or a reset), one that waits for more
                    // would block this read until the 5 s fallback.
                    if i == 40 {
                        let mut buf = [0_u8; 1024];
                        let gone = tokio::time::timeout(Duration::from_secs(5), async {
                            loop {
                                match tokio::io::AsyncReadExt::read(&mut s, &mut buf).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) => {}
                                }
                            }
                        });
                        if gone.await.is_ok() {
                            return false;
                        }
                    }
                    if s.write_all(&chunk).await.is_err() {
                        return false;
                    }
                    sent.fetch_add(chunk.len(), Ordering::SeqCst);
                }
                s.flush().await.is_ok()
            })
        };
        let c = ctx(exempt(&base));
        let e = get_capped(&c, &base, 2 << 20, T).await.unwrap_err();
        assert_eq!(e, ToolError::Failed("too large".into()));
        assert!(!server.await.unwrap(), "the whole 3 MB body was sent");
        assert!(sent.load(Ordering::SeqCst) < 3 << 20);
    }

    /// A raw server announcing a 5 MB PDF that sends the body only if the client stays past
    /// the headers; it returns the body bytes it sent.
    async fn pdf_server() -> (tokio::task::JoinHandle<usize>, Url) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = Url::parse(&format!("http://{}/", l.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut req = [0_u8; 1024];
            let _ = tokio::io::AsyncReadExt::read(&mut s, &mut req).await;
            s.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/pdf\r\n\
                  Content-Length: 5242880\r\n\r\n",
            )
            .await
            .unwrap();
            let mut buf = [0_u8; 64];
            let gone = tokio::time::timeout(Duration::from_secs(5), async {
                matches!(
                    tokio::io::AsyncReadExt::read(&mut s, &mut buf).await,
                    Ok(0) | Err(_)
                )
            });
            if gone.await.unwrap_or(false) {
                return 0;
            }
            let body = vec![b'%'; 5 << 20];
            if s.write_all(&body).await.is_ok() {
                body.len()
            } else {
                0
            }
        });
        (server, base)
    }

    #[tokio::test]
    async fn prefix_checks_the_type_before_the_body() {
        let (server, base) = pdf_server().await;
        let c = ctx(exempt(&base));
        let seen = std::cell::RefCell::new(None);
        let t0 = Instant::now();
        let e = get_prefix(&c, &base, 2 << 20, T, |u, ct| {
            *seen.borrow_mut() = Some((u.clone(), ct.to_owned()));
            Err(ToolError::Refused("not text".into()))
        })
        .await
        .unwrap_err();
        assert_eq!(e, ToolError::Refused("not text".into()));
        assert!(t0.elapsed() < Duration::from_secs(2));
        assert_eq!(server.await.unwrap(), 0, "body sent");
        assert_eq!(seen.into_inner(), Some((base, "application/pdf".into())));
    }

    #[tokio::test]
    async fn prefix_cuts_at_the_cap() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        let ok = |_: &Url, _: &str| Ok(usize::MAX);
        // By Content-Length and chunked: both 3 MiB, cut to 2 MiB.
        for path in ["/sized", "/stream"] {
            let got = get_prefix(&c, &at(&base, path), 2 << 20, T, ok)
                .await
                .unwrap();
            assert_eq!(got.body.len(), 2 << 20, "{path}");
        }
        let got = get_prefix(&c, &at(&base, "/hop"), 2, T, ok).await.unwrap();
        assert_eq!(
            (got.body.as_slice(), got.final_url),
            (&b"he"[..], at(&base, "/"))
        );
        let got = get_prefix(&c, &base, 1000, T, ok).await.unwrap();
        assert_eq!(got.body, b"hello");
        // The other guards still hold, and get_capped still fails past its cap.
        assert_eq!(
            get_prefix(&ctx(NetPolicy::default()), &base, 1000, T, ok)
                .await
                .unwrap_err(),
            refused_private()
        );
        assert_eq!(
            get_prefix(&c, &at(&base, "/gzip"), 1000, T, ok)
                .await
                .unwrap_err(),
            ToolError::Refused(ENCODED.into())
        );
        assert_eq!(
            get_capped(&c, &at(&base, "/stream"), 2 << 20, T)
                .await
                .unwrap_err(),
            ToolError::Failed("too large".into())
        );
    }

    #[tokio::test]
    async fn cap_by_content_length() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        let e = get_capped(&c, &at(&base, "/sized"), 2 << 20, T)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Failed("too large".into()));
    }

    #[tokio::test]
    async fn timeout_is_timeout() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        let e = get_capped(&c, &at(&base, "/hang"), 1 << 20, Duration::from_millis(100))
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Timeout);
    }

    /// Re-runs itself in a child with every proxy variable pointing at a recording listener
    /// (covering `net` and the shared `ToolCtx.http`/model client):
    /// reqwest reads proxy settings from the environment, and tests can't set it in-process.
    #[tokio::test]
    async fn proxy_ignored() {
        if std::env::var_os("MONO_PROXY_CHILD").is_some() {
            let (f, base) = serve().await;
            let c = ctx(exempt(&base));
            assert_eq!(get_capped(&c, &base, 1000, T).await.unwrap().body, b"hello");
            // The shared client (the model client's) goes direct too.
            let r = c.http.get(base.clone()).send().await.unwrap();
            assert_eq!(r.text().await.unwrap(), "hello");
            assert_eq!(f.seen.lock().unwrap().len(), 2);
            return;
        }
        let proxy = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_url = format!("http://{}", proxy.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        {
            let hits = hits.clone();
            tokio::spawn(async move {
                while proxy.accept().await.is_ok() {
                    hits.fetch_add(1, Ordering::SeqCst);
                }
            });
        }
        let mut cmd = tokio::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["net::tests::proxy_ignored", "--exact", "--nocapture"])
            .env("MONO_PROXY_CHILD", "1");
        for k in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"] {
            cmd.env(k, &proxy_url).env(k.to_lowercase(), &proxy_url);
        }
        cmd.env_remove("NO_PROXY").env_remove("no_proxy");
        let out = cmd.output().await.unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "child failed:\n{stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(stdout.contains("1 passed"), "child ran no test:\n{stdout}");
        assert_eq!(
            hits.load(Ordering::SeqCst),
            0,
            "a request went through the proxy"
        );
    }

    #[tokio::test]
    async fn download_streams() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.png");
        let part = dir.path().join("x.png.part");
        let n = download_to(&c, &at(&base, "/file"), &path, 1 << 20, T)
            .await
            .unwrap();
        assert_eq!(n, 100_000);
        assert_eq!(std::fs::read(&path).unwrap(), vec![7_u8; 100_000]);
        assert!(!part.exists());

        let big = dir.path().join("big.bin");
        let e = download_to(&c, &at(&base, "/stream"), &big, 1 << 20, T)
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Failed("too large".into()));
        assert!(!big.exists());
        assert!(!dir.path().join("big.bin.part").exists());

        let e = download_to(&ctx(NetPolicy::default()), &base, &big, 1 << 20, T)
            .await
            .unwrap_err();
        assert_eq!(e, refused_private());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[tokio::test]
    async fn dropped_download_leaves_no_part() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.bin");
        let part = dir.path().join("x.bin.part");
        let slow = at(&base, "/slow");
        {
            let fut = std::pin::pin!(download_to(&c, &slow, &path, 1 << 20, T));
            let appeared = async {
                while !part.exists() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            };
            tokio::select! {
                r = fut => panic!("download finished: {r:?}"),
                () = appeared => {}
            }
        }
        assert!(!part.exists());
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn part_symlink_not_followed() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        let dir = tempfile::tempdir().unwrap();
        let victim = dir.path().join("victim");
        std::fs::write(&victim, "keep").unwrap();
        let path = dir.path().join("x.png");
        std::os::unix::fs::symlink(&victim, dir.path().join("x.png.part")).unwrap();
        let r = download_to(&c, &at(&base, "/file"), &path, 1 << 20, T).await;
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "keep");
        assert_eq!(r, Ok(100_000));
        assert_eq!(std::fs::read(&path).unwrap(), vec![7_u8; 100_000]);
        assert!(!dir.path().join("x.png.part").exists());
    }

    #[tokio::test]
    async fn download_checked_places_by_type() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        let dir = tempfile::tempdir().unwrap();
        let seen = std::cell::RefCell::new(None);
        let (path, n) = download_checked(&c, &at(&base, "/file"), 1 << 20, T, |u, ct| {
            *seen.borrow_mut() = Some((u.path().to_owned(), ct.to_owned()));
            Ok(dir.path().join("x.png"))
        })
        .await
        .unwrap();
        assert_eq!((path, n), (dir.path().join("x.png"), 100_000));
        assert_eq!(
            seen.take(),
            Some(("/file".to_owned(), "image/png".to_owned()))
        );
        // A refusal reads no body and leaves no file.
        let e = download_checked(&c, &at(&base, "/"), 1 << 20, T, |_, _| {
            Err(ToolError::Refused("no".into()))
        })
        .await
        .unwrap_err();
        assert_eq!(e, ToolError::Refused("no".into()));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[tokio::test]
    async fn http_status_reads_the_failure() {
        let (_f, base) = serve().await;
        let c = ctx(exempt(&base));
        let e = get_capped(&c, &at(&base, "/limited"), 1000, T)
            .await
            .unwrap_err();
        assert_eq!(http_status(&e), Some(429), "{e:?}");
        assert_eq!(
            http_status(&ToolError::Failed("http: refused".into())),
            None
        );
        assert_eq!(http_status(&ToolError::Timeout), None);
        assert_eq!(http_status(&refused_private()), None);
    }
}
