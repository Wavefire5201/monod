//! Filtering forward proxy for the agent browser (ruling R15).
//!
//! Brave runs with `--proxy-server=http://127.0.0.1:<port> --proxy-bypass-list=<-loopback>`,
//! so every request it makes, loopback included, arrives here first. The proxy resolves each
//! target through [`NetPolicy::resolve`], refuses anything [`check_url`] rejects (loopback,
//! private, link-local, and public names that resolve there) with a 403, connects only to the
//! checked addresses, and pipes bytes. `CONNECT` covers https and web sockets; absolute-URI
//! requests cover plain http, one request per connection.

use std::cell::Cell;
use std::future::Future;
use std::io;
use std::net::{Ipv4Addr, SocketAddr};
use std::pin::Pin;
use std::rc::Rc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::{JoinHandle, JoinSet};
use url::Url;

use crate::net::check_url;
use crate::tools::{NetPolicy, ToolError};

/// Future returned by a [`Connect`].
pub type ConnectFuture = Pin<Box<dyn Future<Output = io::Result<TcpStream>>>>;

/// Opens the upstream connection to a checked address; a test seam.
pub type Connect = Rc<dyn Fn(SocketAddr) -> ConnectFuture>;

/// The real [`Connect`]: a TCP connection to the address.
#[must_use]
pub fn direct() -> Connect {
    Rc::new(|addr| Box::pin(TcpStream::connect(addr)))
}

/// Per-proxy bounds.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Connections served at once; more get a 503.
    pub max_conns: usize,
    /// Time to read a request head.
    pub head_timeout: Duration,
    /// Time to connect upstream.
    pub connect_timeout: Duration,
    /// A tunnel with no bytes either way for this long is closed.
    pub idle: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_conns: 64,
            head_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(10),
            idle: Duration::from_secs(60),
        }
    }
}

/// Largest request head read, in bytes.
const HEAD_MAX: usize = 16 * 1024;

const FORBIDDEN: &[u8] =
    b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const BAD: &[u8] = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const BAD_GATEWAY: &[u8] =
    b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const BUSY: &[u8] =
    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const ESTABLISHED: &[u8] = b"HTTP/1.1 200 Connection Established\r\n\r\n";

/// A running proxy; dropping it stops the listener and every connection.
pub struct Proxy {
    port: u16,
    refused: Rc<Cell<u64>>,
    task: JoinHandle<()>,
}

impl std::fmt::Debug for Proxy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Proxy")
            .field("port", &self.port)
            .finish_non_exhaustive()
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct Shared {
    net: NetPolicy,
    connect: Connect,
    limits: Limits,
    refused: Rc<Cell<u64>>,
}

impl Proxy {
    /// Listens on an ephemeral `127.0.0.1` port and serves on the current `LocalSet`.
    ///
    /// # Errors
    /// The listener can't be bound.
    pub async fn start(net: NetPolicy, connect: Connect, limits: Limits) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let port = listener.local_addr()?.port();
        let refused = Rc::new(Cell::new(0));
        let shared = Rc::new(Shared {
            net,
            connect,
            limits,
            refused: refused.clone(),
        });
        let task = tokio::task::spawn_local(accept_loop(listener, shared));
        Ok(Self {
            port,
            refused,
            task,
        })
    }

    /// The listening port.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.port
    }

    /// How many requests were refused for a non-public address so far.
    #[must_use]
    pub fn refused(&self) -> u64 {
        self.refused.get()
    }
}

/// Accepts until aborted; the connections live in a `JoinSet`, so aborting this ends them.
async fn accept_loop(listener: TcpListener, shared: Rc<Shared>) {
    let mut conns = JoinSet::new();
    loop {
        tokio::select! {
            a = listener.accept() => match a {
                Ok((s, _)) => {
                    while conns.try_join_next().is_some() {}
                    if conns.len() >= shared.limits.max_conns {
                        let _ = s.try_write(BUSY);
                        continue;
                    }
                    conns.spawn_local(serve(s, shared.clone()));
                }
                Err(e) => {
                    // Out of descriptors, most likely; don't spin.
                    tracing::warn!(error = %e, "browser proxy accept failed");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            },
            Some(_) = conns.join_next(), if !conns.is_empty() => {}
        }
    }
}

/// What a request head asks for.
#[derive(Debug, PartialEq, Eq)]
struct Request {
    /// The target, as a URL for [`check_url`] (`https://host:port/` for `CONNECT`).
    url: Url,
    /// The head to send upstream, or `None` for a `CONNECT` tunnel.
    forward: Option<Vec<u8>>,
}

/// Reads up to the end of the request head; returns the head and any bytes after it.
async fn read_head(s: &mut TcpStream) -> io::Result<Option<(Vec<u8>, Vec<u8>)>> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    loop {
        let n = s.read(&mut chunk).await?;
        if n == 0 {
            return Ok(None);
        }
        let from = buf.len().saturating_sub(3);
        buf.extend_from_slice(&chunk[..n]);
        if let Some(i) = buf[from..].windows(4).position(|w| w == b"\r\n\r\n") {
            let end = from + i + 4;
            let rest = buf.split_off(end);
            return Ok(Some((buf, rest)));
        }
        if buf.len() > HEAD_MAX {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "head too large"));
        }
    }
}

/// Hop-by-hop and proxy headers that never go upstream.
const DROPPED: [&str; 4] = [
    "proxy-connection",
    "proxy-authorization",
    "connection",
    "keep-alive",
];

/// Parses a request head: `CONNECT host:port` or an absolute `http://` URI.
fn parse(head: &[u8]) -> Option<Request> {
    let text = std::str::from_utf8(head).ok()?;
    let mut lines = text.split("\r\n");
    let first = lines.next()?;
    let mut parts = first.split(' ');
    let (method, target, version) = (parts.next()?, parts.next()?, parts.next()?);
    let token = !method.is_empty() && method.bytes().all(|b| b.is_ascii_uppercase());
    if parts.next().is_some() || !token || !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return None;
    }
    if method == "CONNECT" {
        let (_, port) = target.rsplit_once(':')?;
        let plain = !target.contains(['/', '@', '?', '#', '\\']);
        if !plain || port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let url = Url::parse(&format!("https://{target}/")).ok()?;
        return Some(Request { url, forward: None });
    }
    let url = Url::parse(target).ok()?;
    let ok = url.scheme() == "http"
        && url.has_host()
        && url.username().is_empty()
        && url.password().is_none()
        && target
            .get(..7)
            .is_some_and(|s| s.eq_ignore_ascii_case("http://"));
    if !ok {
        return None;
    }
    let path = match url.query() {
        Some(q) => format!("{}?{q}", url.path()),
        None => url.path().to_owned(),
    };
    let mut out = format!("{method} {path} {version}\r\n");
    for h in lines.take_while(|l| !l.is_empty()) {
        let name = h.split(':').next().unwrap_or_default().trim();
        if !DROPPED.iter().any(|d| name.eq_ignore_ascii_case(d)) {
            out.push_str(h);
            out.push_str("\r\n");
        }
    }
    // One request per connection: the next one may name another host.
    out.push_str("Connection: close\r\n\r\n");
    Some(Request {
        url,
        forward: Some(out.into_bytes()),
    })
}

/// Serves one client connection.
async fn serve(mut client: TcpStream, sh: Rc<Shared>) {
    let lim = sh.limits;
    let (head, rest) = match tokio::time::timeout(lim.head_timeout, read_head(&mut client)).await {
        Ok(Ok(Some(h))) => h,
        Ok(Err(e)) if e.kind() == io::ErrorKind::InvalidData => {
            let _ = client.write_all(BAD).await;
            return;
        }
        _ => return,
    };
    let Some(req) = parse(&head) else {
        let _ = client.write_all(BAD).await;
        return;
    };
    let addrs = match check_url(&sh.net, &req.url).await {
        Ok(a) => a,
        Err(ToolError::Refused(_)) => {
            sh.refused.set(sh.refused.get() + 1);
            tracing::debug!(
                host = req.url.host_str(),
                "browser proxy refused a local address"
            );
            let _ = client.write_all(FORBIDDEN).await;
            return;
        }
        Err(e) => {
            tracing::debug!(error = ?e, "browser proxy target failed");
            let _ = client.write_all(BAD_GATEWAY).await;
            return;
        }
    };
    let Some(mut up) = connect_any(&sh.connect, &addrs, lim.connect_timeout).await else {
        let _ = client.write_all(BAD_GATEWAY).await;
        return;
    };
    let sent = match &req.forward {
        None => client.write_all(ESTABLISHED).await,
        Some(h) => up.write_all(h).await,
    };
    if sent.is_err() || up.write_all(&rest).await.is_err() {
        return;
    }
    pipe(client, up, lim.idle).await;
}

/// The first checked address that connects in time.
async fn connect_any(connect: &Connect, addrs: &[SocketAddr], t: Duration) -> Option<TcpStream> {
    for a in addrs {
        if let Ok(Ok(s)) = tokio::time::timeout(t, connect(*a)).await {
            return Some(s);
        }
    }
    None
}

/// Copies both ways until both sides close, an error, or `idle` without a byte either way.
async fn pipe(mut client: TcpStream, mut upstream: TcpStream, idle: Duration) {
    let (mut client_r, mut client_w) = client.split();
    let (mut up_r, mut up_w) = upstream.split();
    // On the heap: two 16 KiB buffers would make every connection's future 32 KiB.
    let (mut sent, mut got) = (vec![0u8; 16 * 1024], vec![0u8; 16 * 1024]);
    let (mut client_open, mut up_open) = (true, true);
    while client_open || up_open {
        let step = tokio::time::timeout(idle, async {
            tokio::select! {
                r = client_r.read(&mut sent), if client_open => (true, r),
                r = up_r.read(&mut got), if up_open => (false, r),
            }
        })
        .await;
        let Ok((from_client, read)) = step else {
            return;
        };
        let (buf, to, open) = if from_client {
            (&sent, &mut up_w, &mut client_open)
        } else {
            (&got, &mut client_w, &mut up_open)
        };
        match read {
            Ok(0) => {
                *open = false;
                let _ = to.shutdown().await;
            }
            Ok(n) => {
                let wrote = tokio::time::timeout(idle, to.write_all(&buf[..n])).await;
                if !matches!(wrote, Ok(Ok(()))) {
                    return;
                }
            }
            Err(_) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::net::IpAddr;

    use tokio::task::LocalSet;

    use super::*;

    const PUBLIC: IpAddr = IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34));

    fn policy() -> NetPolicy {
        NetPolicy::fixed(&[
            ("public.test", PUBLIC),
            ("localtest.me", IpAddr::V4(Ipv4Addr::LOCALHOST)),
            ("localhost", IpAddr::V4(Ipv4Addr::LOCALHOST)),
            ("lan.test", IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5))),
            ("v6.test", "::1".parse().unwrap()),
            ("mixed.test", PUBLIC),
            ("mixed.test", IpAddr::V4(Ipv4Addr::new(192, 168, 1, 2))),
        ])
    }

    /// A connector that records every address and sends it to `to`.
    fn redirect(to: SocketAddr) -> (Connect, Rc<RefCell<Vec<SocketAddr>>>) {
        let seen = Rc::new(RefCell::new(Vec::new()));
        let s = seen.clone();
        let c: Connect = Rc::new(move |a| {
            s.borrow_mut().push(a);
            Box::pin(TcpStream::connect(to))
        });
        (c, seen)
    }

    /// A connector that must never run.
    fn never() -> (Connect, Rc<RefCell<Vec<SocketAddr>>>) {
        let seen = Rc::new(RefCell::new(Vec::new()));
        let s = seen.clone();
        let c: Connect = Rc::new(move |a| {
            s.borrow_mut().push(a);
            Box::pin(async { Err(io::Error::other("must not connect")) })
        });
        (c, seen)
    }

    /// Sends `req` through the proxy and reads the reply to EOF (at most 5 s).
    async fn ask(port: u16, req: &[u8]) -> String {
        let mut s = TcpStream::connect((Ipv4Addr::LOCALHOST, port))
            .await
            .unwrap();
        s.write_all(req).await.unwrap();
        let mut out = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(5), s.read_to_end(&mut out)).await;
        String::from_utf8_lossy(&out).into_owned()
    }

    #[tokio::test]
    async fn refuses_loopback_private_and_names_that_resolve_there() {
        LocalSet::new()
            .run_until(async {
                let (c, seen) = never();
                let p = Proxy::start(policy(), c, Limits::default()).await.unwrap();
                let reqs = [
                    "CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: 127.0.0.1:443\r\n\r\n",
                    "GET http://127.0.0.1:8095/v1/models HTTP/1.1\r\nHost: 127.0.0.1:8095\r\n\r\n",
                    "POST http://127.0.0.1:8317/v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}",
                    "CONNECT localtest.me:443 HTTP/1.1\r\n\r\n",
                    "GET http://localtest.me:8095/ HTTP/1.1\r\n\r\n",
                    "GET http://localhost:8095/ HTTP/1.1\r\n\r\n",
                    "CONNECT 10.1.2.3:443 HTTP/1.1\r\n\r\n",
                    "GET http://lan.test/ HTTP/1.1\r\n\r\n",
                    "CONNECT [::1]:443 HTTP/1.1\r\n\r\n",
                    "GET http://[::1]:8317/ HTTP/1.1\r\n\r\n",
                    "GET http://v6.test/ HTTP/1.1\r\n\r\n",
                    "GET http://2130706433:8095/ HTTP/1.1\r\n\r\n",
                    "CONNECT 0.0.0.0:8095 HTTP/1.1\r\n\r\n",
                    "CONNECT 169.254.169.254:80 HTTP/1.1\r\n\r\n",
                    "CONNECT mixed.test:443 HTTP/1.1\r\n\r\n",
                ];
                for r in reqs {
                    let got = ask(p.port(), r.as_bytes()).await;
                    assert!(got.starts_with("HTTP/1.1 403 "), "{r:?}: {got:?}");
                }
                assert!(seen.borrow().is_empty(), "{:?}", seen.borrow());
                assert_eq!(p.refused(), reqs.len() as u64);
            })
            .await;
    }

    #[tokio::test]
    async fn tunnels_connect_to_the_checked_public_address() {
        LocalSet::new()
            .run_until(async {
                let up = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
                let up_addr = up.local_addr().unwrap();
                tokio::task::spawn_local(async move {
                    let (mut s, _) = up.accept().await.unwrap();
                    let mut b = [0u8; 4];
                    s.read_exact(&mut b).await.unwrap();
                    s.write_all(&b).await.unwrap();
                    s.write_all(b"-ok").await.unwrap();
                });
                let (c, seen) = redirect(up_addr);
                let p = Proxy::start(policy(), c, Limits::default()).await.unwrap();
                let mut s = TcpStream::connect((Ipv4Addr::LOCALHOST, p.port()))
                    .await
                    .unwrap();
                // The ClientHello may follow the CONNECT head at once.
                s.write_all(
                    b"CONNECT public.test:443 HTTP/1.1\r\nHost: public.test:443\r\n\r\nping",
                )
                .await
                .unwrap();
                let mut out = Vec::new();
                s.read_to_end(&mut out).await.unwrap();
                assert_eq!(
                    String::from_utf8_lossy(&out),
                    "HTTP/1.1 200 Connection Established\r\n\r\nping-ok"
                );
                assert_eq!(*seen.borrow(), [SocketAddr::new(PUBLIC, 443)]);
                assert_eq!(p.refused(), 0);
            })
            .await;
    }

    #[tokio::test]
    async fn forwards_plain_http_in_origin_form_without_proxy_headers() {
        LocalSet::new()
            .run_until(async {
                let up = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
                let up_addr = up.local_addr().unwrap();
                let got = Rc::new(RefCell::new(String::new()));
                let g = got.clone();
                tokio::task::spawn_local(async move {
                    let (mut s, _) = up.accept().await.unwrap();
                    let mut buf = Vec::new();
                    let mut b = [0u8; 1024];
                    while !buf.ends_with(b"\r\n\r\nhi") {
                        let n = s.read(&mut b).await.unwrap();
                        assert!(n > 0);
                        buf.extend_from_slice(&b[..n]);
                    }
                    *g.borrow_mut() = String::from_utf8_lossy(&buf).into_owned();
                    s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                        .await
                        .unwrap();
                });
                let (c, seen) = redirect(up_addr);
                let p = Proxy::start(policy(), c, Limits::default()).await.unwrap();
                let reply = ask(
                    p.port(),
                    b"POST http://public.test/a/b?c=1 HTTP/1.1\r\nHost: public.test\r\n\
                      Proxy-Connection: keep-alive\r\nProxy-Authorization: Basic eA==\r\n\
                      Connection: keep-alive\r\nContent-Length: 2\r\n\r\nhi",
                )
                .await;
                assert_eq!(reply, "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
                assert_eq!(
                    *got.borrow(),
                    "POST /a/b?c=1 HTTP/1.1\r\nHost: public.test\r\nContent-Length: 2\r\n\
                     Connection: close\r\n\r\nhi"
                );
                assert_eq!(*seen.borrow(), [SocketAddr::new(PUBLIC, 80)]);
            })
            .await;
    }

    #[tokio::test]
    async fn malformed_and_unresolvable_requests() {
        LocalSet::new()
            .run_until(async {
                let (c, seen) = never();
                let p = Proxy::start(policy(), c, Limits::default()).await.unwrap();
                for (r, want) in [
                    ("garbage\r\n\r\n", "400"),
                    ("GET /relative HTTP/1.1\r\nHost: public.test\r\n\r\n", "400"),
                    ("GET https://public.test/ HTTP/1.1\r\n\r\n", "400"),
                    ("GET ftp://public.test/ HTTP/1.1\r\n\r\n", "400"),
                    ("GET http://u:p@public.test/ HTTP/1.1\r\n\r\n", "400"),
                    ("CONNECT u@public.test:443 HTTP/1.1\r\n\r\n", "400"),
                    ("CONNECT public.test HTTP/1.1\r\n\r\n", "400"),
                    ("CONNECT public.test:443/x HTTP/1.1\r\n\r\n", "400"),
                    ("CONNECT public.test:443 SPDY/3\r\n\r\n", "400"),
                    ("CONNECT nowhere.test:443 HTTP/1.1\r\n\r\n", "502"),
                ] {
                    let got = ask(p.port(), r.as_bytes()).await;
                    assert!(
                        got.starts_with(&format!("HTTP/1.1 {want} ")),
                        "{r:?}: {got:?}"
                    );
                }
                let mut big = b"GET http://public.test/ HTTP/1.1\r\nX: ".to_vec();
                big.extend(std::iter::repeat_n(b'a', HEAD_MAX));
                let got = ask(p.port(), &big).await;
                assert!(got.starts_with("HTTP/1.1 400 "), "{got:?}");
                assert!(seen.borrow().is_empty());
                assert_eq!(p.refused(), 0);
            })
            .await;
    }

    #[tokio::test]
    #[allow(clippy::many_single_char_names)]
    async fn connection_cap_and_timeouts() {
        LocalSet::new()
            .run_until(async {
                let up = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
                let up_addr = up.local_addr().unwrap();
                // An upstream that accepts and then says nothing.
                tokio::task::spawn_local(async move {
                    let mut held = Vec::new();
                    while let Ok((s, _)) = up.accept().await {
                        held.push(s);
                    }
                });
                let (c, _) = redirect(up_addr);
                let limits = Limits {
                    max_conns: 2,
                    head_timeout: Duration::from_millis(200),
                    connect_timeout: Duration::from_millis(200),
                    idle: Duration::from_millis(300),
                };
                let p = Proxy::start(policy(), c, limits).await.unwrap();
                let addr = (Ipv4Addr::LOCALHOST, p.port());
                // Two silent clients fill the proxy; a third is turned away.
                let a = TcpStream::connect(addr).await.unwrap();
                let b = TcpStream::connect(addr).await.unwrap();
                tokio::time::sleep(Duration::from_millis(50)).await;
                let got = ask(p.port(), b"CONNECT public.test:443 HTTP/1.1\r\n\r\n").await;
                assert!(got.starts_with("HTTP/1.1 503 "), "{got:?}");
                // A silent client is dropped once the head timeout passes.
                let t0 = tokio::time::Instant::now();
                let mut out = Vec::new();
                let mut a = a;
                a.read_to_end(&mut out).await.unwrap();
                assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
                drop(b);
                tokio::time::sleep(Duration::from_millis(250)).await;
                // An idle tunnel closes after `idle`.
                let mut s = TcpStream::connect(addr).await.unwrap();
                s.write_all(b"CONNECT public.test:443 HTTP/1.1\r\n\r\n")
                    .await
                    .unwrap();
                let t0 = tokio::time::Instant::now();
                let mut out = Vec::new();
                s.read_to_end(&mut out).await.unwrap();
                assert_eq!(out, ESTABLISHED);
                let e = t0.elapsed();
                assert!(
                    e >= Duration::from_millis(250) && e < Duration::from_secs(2),
                    "{e:?}"
                );
            })
            .await;
    }

    #[tokio::test]
    async fn dropping_the_proxy_closes_it() {
        LocalSet::new()
            .run_until(async {
                let (c, _) = never();
                let p = Proxy::start(policy(), c, Limits::default()).await.unwrap();
                let port = p.port();
                let mut held = TcpStream::connect((Ipv4Addr::LOCALHOST, port))
                    .await
                    .unwrap();
                tokio::time::sleep(Duration::from_millis(20)).await;
                drop(p);
                tokio::time::sleep(Duration::from_millis(20)).await;
                let mut out = Vec::new();
                held.read_to_end(&mut out).await.unwrap();
                assert!(out.is_empty());
                assert!(
                    TcpStream::connect((Ipv4Addr::LOCALHOST, port))
                        .await
                        .is_err()
                );
            })
            .await;
    }
}
