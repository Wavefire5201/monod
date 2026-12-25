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
            max_conns: 32,
            head_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(10),
            idle: Duration::from_secs(60),
        }
    }
}

/// Interim (1xx) replies passed on before the final one.
const INTERIM_MAX: usize = 8;
/// Largest request or response head read, in bytes.
const HEAD_MAX: usize = 16 * 1024;
/// `SO_RCVBUF` and `SO_SNDBUF` of both sockets of a connection: bounds the kernel memory a
/// connection can hold inside monod's `MemoryMax`.
const SOCK_BUF: usize = 256 * 1024;

const FORBIDDEN: &[u8] =
    b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const BAD: &[u8] = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const BAD_GATEWAY: &[u8] =
    b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const BUSY: &[u8] =
    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const LENGTH_REQUIRED: &[u8] =
    b"HTTP/1.1 411 Length Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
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
    /// A plain-http request to send on, or `None` for a `CONNECT` tunnel.
    forward: Option<Forward>,
}

/// One plain-http request, rewritten for the upstream.
#[derive(Debug, PartialEq, Eq)]
struct Forward {
    /// Origin-form head with `Host` set from the URI and `Connection: close`.
    head: Vec<u8>,
    /// Request body bytes (`Content-Length`) that follow the head.
    body: u64,
    /// A `HEAD` request: the reply has no body whatever its headers say.
    head_only: bool,
}

/// Reads up to the end of a head; returns the head and any bytes after it.
async fn read_head(s: &mut TcpStream) -> io::Result<Option<(Vec<u8>, Vec<u8>)>> {
    read_head_after(s, Vec::new()).await
}

/// [`read_head`] over `pending` bytes already read, then the socket.
async fn read_head_after(
    s: &mut TcpStream,
    mut buf: Vec<u8>,
) -> io::Result<Option<(Vec<u8>, Vec<u8>)>> {
    let mut chunk = [0u8; 4096];
    let mut from = 0;
    loop {
        if let Some(i) = buf[from..].windows(4).position(|w| w == b"\r\n\r\n") {
            let end = from + i + 4;
            let rest = buf.split_off(end);
            return Ok(Some((buf, rest)));
        }
        if buf.len() > HEAD_MAX {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "head too large"));
        }
        from = buf.len().saturating_sub(3);
        let n = s.read(&mut chunk).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

/// Hop-by-hop and proxy headers that never pass, either way. `Host` is rewritten.
const DROPPED: [&str; 5] = [
    "proxy-connection",
    "proxy-authorization",
    "connection",
    "keep-alive",
    "host",
];

/// The name of header line `h`.
fn header_name(h: &str) -> &str {
    h.split(':').next().unwrap_or_default().trim()
}

/// The single `Content-Length` among `lines`: `Ok(0)` when absent, `Err` when malformed or
/// when several disagree.
fn content_length<'a>(lines: impl Iterator<Item = &'a str>) -> Result<Option<u64>, ()> {
    let mut found = None;
    for h in lines {
        if header_name(h).eq_ignore_ascii_case("content-length") {
            let v = h.split_once(':').map_or("", |(_, v)| v.trim());
            if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err(());
            }
            let n: u64 = v.parse().map_err(|_| ())?;
            if found.is_some_and(|f| f != n) {
                return Err(());
            }
            found = Some(n);
        }
    }
    Ok(found)
}

/// Parses a request head: `CONNECT host:port` or an absolute `http://` URI. `Err` holds the
/// reply to send instead.
fn parse(head: &[u8]) -> Result<Request, &'static [u8]> {
    let text = std::str::from_utf8(head).map_err(|_| BAD)?;
    let mut lines = text.split("\r\n");
    let first = lines.next().ok_or(BAD)?;
    let mut parts = first.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(BAD);
    };
    let token = !method.is_empty() && method.bytes().all(|b| b.is_ascii_uppercase());
    if !token || !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return Err(BAD);
    }
    if method == "CONNECT" {
        let (_, port) = target.rsplit_once(':').ok_or(BAD)?;
        let plain = !target.contains(['/', '@', '?', '#', '\\']);
        if !plain || port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return Err(BAD);
        }
        let url = Url::parse(&format!("https://{target}/")).map_err(|_| BAD)?;
        return Ok(Request { url, forward: None });
    }
    let url = Url::parse(target).map_err(|_| BAD)?;
    let ok = url.scheme() == "http"
        && url.username().is_empty()
        && url.password().is_none()
        && target
            .get(..7)
            .is_some_and(|s| s.eq_ignore_ascii_case("http://"));
    let Some(host) = url.host_str().filter(|_| ok) else {
        return Err(BAD);
    };
    let headers: Vec<&str> = lines.take_while(|l| !l.is_empty()).collect();
    // A body only with a length, so a second request can never ride in as body bytes.
    if headers
        .iter()
        .any(|h| header_name(h).eq_ignore_ascii_case("transfer-encoding"))
    {
        return Err(LENGTH_REQUIRED);
    }
    let body = content_length(headers.iter().copied()).map_err(|()| BAD)?;
    let path = match url.query() {
        Some(q) => format!("{}?{q}", url.path()),
        None => url.path().to_owned(),
    };
    let authority = match url.port() {
        Some(p) => format!("{host}:{p}"),
        None => host.to_owned(),
    };
    let mut out = format!("{method} {path} {version}\r\nHost: {authority}\r\n");
    for h in headers {
        if !DROPPED
            .iter()
            .any(|d| header_name(h).eq_ignore_ascii_case(d))
        {
            out.push_str(h);
            out.push_str("\r\n");
        }
    }
    out.push_str("Connection: close\r\n\r\n");
    Ok(Request {
        url,
        forward: Some(Forward {
            head: out.into_bytes(),
            body: body.unwrap_or(0),
            head_only: method == "HEAD",
        }),
    })
}

/// The status code of a response head.
fn status_code(head: &[u8]) -> Option<u16> {
    let line = std::str::from_utf8(head).ok()?.split("\r\n").next()?;
    line.split(' ').nth(1)?.parse().ok()
}

/// An interim response head without its hop-by-hop headers.
fn strip_hop_by_hop(head: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(head).ok()?;
    let mut lines = text.split("\r\n");
    let mut out = format!("{}\r\n", lines.next()?);
    for h in lines.take_while(|l| !l.is_empty()) {
        if !DROPPED
            .iter()
            .any(|d| header_name(h).eq_ignore_ascii_case(d))
        {
            out.push_str(h);
            out.push_str("\r\n");
        }
    }
    out.push_str("\r\n");
    Some(out.into_bytes())
}

/// A response head with its hop-by-hop headers replaced by `Connection: close` and
/// `Proxy-Connection: close`, and how many body bytes follow (`None`: until the upstream
/// closes).
fn rewrite_reply(head: &[u8], head_only: bool) -> Option<(Vec<u8>, Option<u64>)> {
    let text = std::str::from_utf8(head).ok()?;
    let mut lines = text.split("\r\n");
    let status_line = lines.next()?;
    let code: u16 = status_line.split(' ').nth(1)?.parse().ok()?;
    let headers: Vec<&str> = lines.take_while(|l| !l.is_empty()).collect();
    let chunked = headers
        .iter()
        .any(|h| header_name(h).eq_ignore_ascii_case("transfer-encoding"));
    let body = if head_only || (100..200).contains(&code) || code == 204 || code == 304 {
        Some(0)
    } else if chunked {
        None
    } else {
        content_length(headers.iter().copied()).ok()?
    };
    let mut out = format!("{status_line}\r\n");
    for h in headers {
        if !DROPPED
            .iter()
            .any(|d| header_name(h).eq_ignore_ascii_case(d))
        {
            out.push_str(h);
            out.push_str("\r\n");
        }
    }
    out.push_str("Connection: close\r\nProxy-Connection: close\r\n\r\n");
    Some((out.into_bytes(), body))
}

/// Caps both kernel buffers of `s` at [`SOCK_BUF`]; best effort.
fn cap_buffers(s: &impl std::os::fd::AsFd) {
    use rustix::net::sockopt;
    let _ = sockopt::set_socket_recv_buffer_size(s, SOCK_BUF);
    let _ = sockopt::set_socket_send_buffer_size(s, SOCK_BUF);
}

/// Serves one client connection.
async fn serve(mut client: TcpStream, sh: Rc<Shared>) {
    cap_buffers(&client);
    let lim = sh.limits;
    let (head, rest) = match tokio::time::timeout(lim.head_timeout, read_head(&mut client)).await {
        Ok(Ok(Some(h))) => h,
        Ok(Err(e)) if e.kind() == io::ErrorKind::InvalidData => {
            let _ = client.write_all(BAD).await;
            return;
        }
        _ => return,
    };
    let req = match parse(&head) {
        Ok(r) => r,
        Err(reply) => {
            let _ = client.write_all(reply).await;
            return;
        }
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
    let Some(up) = connect_any(&sh.connect, &addrs, lim.connect_timeout).await else {
        let _ = client.write_all(BAD_GATEWAY).await;
        return;
    };
    cap_buffers(&up);
    match req.forward {
        None => {
            let mut up = up;
            if client.write_all(ESTABLISHED).await.is_err() || up.write_all(&rest).await.is_err() {
                return;
            }
            pipe(client, up, lim.idle).await;
        }
        Some(f) => {
            let _ = Box::pin(forward(client, up, f, rest, lim)).await;
        }
    }
}

/// One plain-http exchange: the request and its body up, the reply down with
/// `Connection: close`, then both sockets close. Nothing more is read from the client, so a
/// second request on the connection never reaches the upstream.
async fn forward(
    mut client: TcpStream,
    mut up: TcpStream,
    f: Forward,
    rest: Vec<u8>,
    lim: Limits,
) -> io::Result<()> {
    let first = usize::try_from(f.body)
        .unwrap_or(usize::MAX)
        .min(rest.len());
    up.write_all(&f.head).await?;
    up.write_all(&rest[..first]).await?;
    copy_n(&mut client, &mut up, Some(f.body - first as u64), lim.idle).await?;
    // Interim replies (103 Early Hints, 100 Continue) go on as they are; 101 is final.
    let mut pending = Vec::new();
    let mut interim = 0;
    let (head, extra) = loop {
        let reply = tokio::time::timeout(lim.idle, read_head_after(&mut up, pending)).await;
        let Ok(Ok(Some((head, extra)))) = reply else {
            client.write_all(BAD_GATEWAY).await?;
            return Ok(());
        };
        let code = status_code(&head);
        if !code.is_some_and(|c| (100..200).contains(&c) && c != 101) {
            break (head, extra);
        }
        interim += 1;
        if interim > INTERIM_MAX {
            client.write_all(BAD_GATEWAY).await?;
            return Ok(());
        }
        let Some(passed) = strip_hop_by_hop(&head) else {
            client.write_all(BAD_GATEWAY).await?;
            return Ok(());
        };
        client.write_all(&passed).await?;
        pending = extra;
    };
    let Some((head, body)) = rewrite_reply(&head, f.head_only) else {
        client.write_all(BAD_GATEWAY).await?;
        return Ok(());
    };
    client.write_all(&head).await?;
    let take = body.map_or(extra.len(), |n| {
        usize::try_from(n).unwrap_or(usize::MAX).min(extra.len())
    });
    client.write_all(&extra[..take]).await?;
    let left = body.map(|n| n - take as u64);
    copy_n(&mut up, &mut client, left, lim.idle).await?;
    client.shutdown().await
}

/// Copies `n` bytes (`None`: to EOF) from `from` to `to`, each read and write within `idle`.
async fn copy_n(
    from: &mut TcpStream,
    to: &mut TcpStream,
    mut n: Option<u64>,
    idle: Duration,
) -> io::Result<()> {
    let mut buf = vec![0u8; 16 * 1024];
    let timed_out = || io::Error::new(io::ErrorKind::TimedOut, "idle");
    while n != Some(0) {
        let want = n.map_or(buf.len(), |n| {
            usize::try_from(n).unwrap_or(usize::MAX).min(buf.len())
        });
        let got = tokio::time::timeout(idle, from.read(&mut buf[..want]))
            .await
            .map_err(|_| timed_out())??;
        if got == 0 {
            return if n.is_none() {
                Ok(())
            } else {
                Err(io::ErrorKind::UnexpectedEof.into())
            };
        }
        tokio::time::timeout(idle, to.write_all(&buf[..got]))
            .await
            .map_err(|_| timed_out())??;
        n = n.map(|n| n - got as u64);
    }
    Ok(())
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
                    // IPv4-mapped and NAT64 forms of loopback and private addresses.
                    "CONNECT [::ffff:127.0.0.1]:443 HTTP/1.1\r\n\r\n",
                    "GET http://[::ffff:7f00:1]:8095/ HTTP/1.1\r\n\r\n",
                    "GET http://[::ffff:192.168.1.1]/ HTTP/1.1\r\n\r\n",
                    "CONNECT [64:ff9b::7f00:1]:443 HTTP/1.1\r\n\r\n",
                    "GET http://[64:ff9b::a00:5]/ HTTP/1.1\r\n\r\n",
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
                    b"POST http://public.test/a/b?c=1 HTTP/1.1\r\nHost: other.test\r\n\
                      Proxy-Connection: keep-alive\r\nProxy-Authorization: Basic eA==\r\n\
                      Connection: keep-alive\r\nContent-Length: 2\r\n\r\nhi",
                )
                .await;
                assert_eq!(
                    reply,
                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\
                     Proxy-Connection: close\r\n\r\nok"
                );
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
    async fn plain_http_is_one_request_even_against_a_keep_alive_upstream() {
        LocalSet::new()
            .run_until(async {
                let up = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
                let up_addr = up.local_addr().unwrap();
                let seen = Rc::new(RefCell::new(Vec::<u8>::new()));
                let conns = Rc::new(Cell::new(0));
                let (sn, cn) = (seen.clone(), conns.clone());
                // Answers keep-alive and keeps reading, hoping for more requests.
                tokio::task::spawn_local(async move {
                    while let Ok((mut s, _)) = up.accept().await {
                        cn.set(cn.get() + 1);
                        let sn = sn.clone();
                        tokio::task::spawn_local(async move {
                            let mut b = [0u8; 4096];
                            let mut answered = false;
                            while let Ok(n) = s.read(&mut b).await {
                                if n == 0 {
                                    break;
                                }
                                sn.borrow_mut().extend_from_slice(&b[..n]);
                                if !answered {
                                    answered = true;
                                    let _ = s
                                        .write_all(
                                            b"HTTP/1.1 200 OK\r\nConnection: keep-alive\r\n\
                                              Keep-Alive: timeout=60\r\nProxy-Connection: \
                                              keep-alive\r\nContent-Length: 2\r\n\r\nok",
                                        )
                                        .await;
                                }
                            }
                        });
                    }
                });
                let (c, _) = redirect(up_addr);
                let p = Proxy::start(policy(), c, Limits::default()).await.unwrap();
                let mut s = TcpStream::connect((Ipv4Addr::LOCALHOST, p.port()))
                    .await
                    .unwrap();
                // A second request pipelined right behind the first.
                s.write_all(
                    b"GET http://public.test/one HTTP/1.1\r\nHost: evil.other\r\n\r\n\
                      GET http://public.test/two HTTP/1.1\r\nHost: public.test\r\n\r\n",
                )
                .await
                .unwrap();
                let mut got = Vec::new();
                let read = tokio::time::timeout(Duration::from_secs(2), s.read_to_end(&mut got));
                assert!(read.await.is_ok(), "the client socket stayed open");
                let reply = String::from_utf8_lossy(&got).into_owned();
                assert!(reply.ends_with("\r\n\r\nok"), "{reply:?}");
                assert!(reply.contains("\r\nConnection: close\r\n"), "{reply:?}");
                assert!(
                    reply.contains("\r\nProxy-Connection: close\r\n"),
                    "{reply:?}"
                );
                assert!(
                    !reply.to_ascii_lowercase().contains("keep-alive"),
                    "{reply:?}"
                );
                // A third one on the same, now closed, connection.
                let _ = s
                    .write_all(b"GET http://public.test/three HTTP/1.1\r\n\r\n")
                    .await;
                tokio::time::sleep(Duration::from_millis(100)).await;
                let up_saw = String::from_utf8_lossy(&seen.borrow()).into_owned();
                assert_eq!(
                    up_saw,
                    "GET /one HTTP/1.1\r\nHost: public.test\r\nConnection: close\r\n\r\n"
                );
                assert_eq!(conns.get(), 1);
            })
            .await;
    }

    #[tokio::test]
    async fn a_close_delimited_reply_ends_with_the_upstream() {
        LocalSet::new()
            .run_until(async {
                let up = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
                let up_addr = up.local_addr().unwrap();
                tokio::task::spawn_local(async move {
                    let (mut s, _) = up.accept().await.unwrap();
                    let mut b = [0u8; 1024];
                    let _ = s.read(&mut b).await.unwrap();
                    s.write_all(b"HTTP/1.0 200 OK\r\nContent-Type: text/plain\r\n\r\nall of it")
                        .await
                        .unwrap();
                });
                let (c, _) = redirect(up_addr);
                let p = Proxy::start(policy(), c, Limits::default()).await.unwrap();
                let reply = ask(p.port(), b"GET http://public.test/ HTTP/1.1\r\n\r\n").await;
                assert_eq!(
                    reply,
                    "HTTP/1.0 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\
                     Proxy-Connection: close\r\n\r\nall of it"
                );
            })
            .await;
    }

    #[tokio::test]
    async fn interim_replies_pass_before_the_final_one() {
        LocalSet::new()
            .run_until(async {
                let up = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
                let up_addr = up.local_addr().unwrap();
                tokio::task::spawn_local(async move {
                    let (mut s, _) = up.accept().await.unwrap();
                    let mut b = [0u8; 1024];
                    let _ = s.read(&mut b).await.unwrap();
                    // Both heads in one write: the second one is already buffered.
                    s.write_all(
                        b"HTTP/1.1 103 Early Hints\r\nLink: </s.css>; rel=preload\r\n\r\n\
                          HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok",
                    )
                    .await
                    .unwrap();
                });
                let (c, _) = redirect(up_addr);
                let p = Proxy::start(policy(), c, Limits::default()).await.unwrap();
                let reply = ask(p.port(), b"GET http://public.test/ HTTP/1.1\r\n\r\n").await;
                assert_eq!(
                    reply,
                    "HTTP/1.1 103 Early Hints\r\nLink: </s.css>; rel=preload\r\n\r\n\
                     HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\
                     Proxy-Connection: close\r\n\r\nok"
                );
            })
            .await;
    }

    #[test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    fn limits_and_socket_buffers() {
        assert_eq!(Limits::default().max_conns, 32);
        let l = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let a = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        cap_buffers(&a);
        // Linux reports twice the value it was given.
        let rcv = rustix::net::sockopt::socket_recv_buffer_size(&a).unwrap();
        let snd = rustix::net::sockopt::socket_send_buffer_size(&a).unwrap();
        assert_eq!((rcv, snd), (2 * SOCK_BUF, 2 * SOCK_BUF));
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
                    (
                        "POST http://public.test/ HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
                        "411",
                    ),
                    (
                        "POST http://public.test/ HTTP/1.1\r\nContent-Length: 1\r\n\
                         Content-Length: 2\r\n\r\n",
                        "400",
                    ),
                    (
                        "POST http://public.test/ HTTP/1.1\r\nContent-Length: x\r\n\r\n",
                        "400",
                    ),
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
