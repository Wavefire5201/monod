//! Unix-socket server: JSON lines, one task per client.

use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::rc::Rc;

use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use crate::config::Paths;
use crate::protocol::{ClientMsg, ServerMsg, decode, encode};
use crate::state::State;

/// Longest accepted line, newline excluded.
const MAX_LINE: usize = 64 * 1024;
/// Per-client outgoing queue length.
const QUEUE: usize = 64;
/// Said for a line that is not a valid message.
const BAD_REQUEST: &str = "I didn't understand that request.";

/// Server errors.
#[derive(Debug, Error)]
pub enum ServerError {
    /// Another monod answers on the socket.
    #[error("monod is already running (socket {0})")]
    AlreadyRunning(String),
    /// Socket or directory I/O failed.
    #[error("socket {context}: {source}")]
    Io {
        /// What was being done.
        context: &'static str,
        /// Underlying error.
        source: io::Error,
    },
}

fn io_err(context: &'static str) -> impl FnOnce(io::Error) -> ServerError {
    move |source| ServerError::Io { context, source }
}

/// Opaque connection id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClientId(pub u64);

/// What the daemon does with client messages. Task 12 plugs the conversation manager in here.
pub trait Handler {
    /// A decoded message arrived; replies go to `out`.
    fn on_msg(&self, client: ClientId, msg: ClientMsg, out: mpsc::Sender<ServerMsg>);
    /// The connection ended (EOF, error or drop); cancel anything tied to it.
    fn on_disconnect(&self, client: ClientId);
}

/// M0 handler: status, hello and announce broadcast; `ask` is refused.
pub struct BasicHandler {
    state: Rc<State>,
}

impl BasicHandler {
    /// Handler over the shared state.
    #[must_use]
    pub fn new(state: Rc<State>) -> Self {
        Self { state }
    }
}

impl Handler for BasicHandler {
    fn on_msg(&self, client: ClientId, msg: ClientMsg, out: mpsc::Sender<ServerMsg>) {
        match msg {
            ClientMsg::Hello { client: name } => info!(id = client.0, %name, "client hello"),
            ClientMsg::Status => {
                let _ = out.try_send(ServerMsg::Status(self.state.status_info()));
            }
            ClientMsg::Announce { text } => self.state.broadcast(&ServerMsg::Announce { text }),
            ClientMsg::Ask { conv, .. } => {
                let _ = out.try_send(ServerMsg::Error {
                    conv: Some(conv),
                    message: "not ready".into(),
                });
            }
            ClientMsg::Answer { .. } | ClientMsg::Cancel { .. } | ClientMsg::End { .. } => {}
        }
    }

    fn on_disconnect(&self, client: ClientId) {
        debug!(id = client.0, "client gone");
    }
}

/// A bound listener plus the lock that makes us the only owner of the socket path.
pub struct Bound {
    /// The listening socket.
    pub listener: UnixListener,
    /// Held for the process lifetime; dropping it releases the lock.
    _lock: File,
}

/// The exclusive lock on `mono.lock`: whoever holds it owns the socket path and the runtime
/// dir's leftovers.
pub struct Lock(File);

/// Create the runtime dir (0700) and take an exclusive lock on `mono.lock`. Startup cleanup
/// runs only after this, so a second instance touches nothing of the first's.
///
/// # Errors
/// [`ServerError::AlreadyRunning`] when another process holds the lock; [`ServerError::Io`]
/// otherwise.
pub fn lock(paths: &Paths) -> Result<Lock, ServerError> {
    let dir = &paths.runtime;
    std::fs::create_dir_all(dir).map_err(io_err("creating runtime dir"))?;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
        .map_err(io_err("chmod runtime dir"))?;
    let path = dir.join("mono.sock");
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(0o600)
        .open(dir.join("mono.lock"))
        .map_err(io_err("opening lock file"))?;
    match lock.try_lock() {
        Ok(()) => Ok(Lock(lock)),
        Err(TryLockError::WouldBlock) => {
            Err(ServerError::AlreadyRunning(path.display().to_string()))
        }
        Err(TryLockError::Error(e)) => Err(io_err("locking")(e)),
    }
}

/// [`lock`], then replace any socket file (stale by definition once we hold the lock), bind
/// and chmod 0600.
///
/// # Errors
/// As [`lock`]; [`ServerError::Io`] for the socket. Must be called inside a tokio runtime.
pub fn bind(paths: &Paths) -> Result<Bound, ServerError> {
    bind_locked(paths, lock(paths)?)
}

/// Binds the socket under a lock already held.
fn bind_locked(paths: &Paths, Lock(lock): Lock) -> Result<Bound, ServerError> {
    let path = paths.runtime.join("mono.sock");
    match std::fs::remove_file(&path) {
        Ok(()) => debug!("removed stale socket"),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(io_err("removing stale socket")(e)),
    }
    let listener = UnixListener::bind(&path).map_err(io_err("bind"))?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
        .map_err(io_err("chmod socket"))?;
    Ok(Bound {
        listener,
        _lock: lock,
    })
}

/// Our effective uid: the owner of `/proc/self` (no `unsafe`, no extra crate).
fn own_uid() -> io::Result<u32> {
    Ok(std::fs::metadata("/proc/self")?.uid())
}

/// Whether a peer may talk to us.
#[must_use]
pub fn peer_allowed(peer_uid: u32, own_uid: u32) -> bool {
    peer_uid == own_uid
}

/// Binds the socket under `lock` (from [`lock`]) and accepts clients until SIGTERM or SIGINT,
/// then removes the socket.
///
/// Needs a `tokio::task::LocalSet` (clients run via `spawn_local`).
///
/// # Errors
/// Bind, signal or accept setup failures.
pub async fn serve(
    lock: Lock,
    state: Rc<State>,
    handler: Rc<dyn Handler>,
) -> Result<(), ServerError> {
    // Signals first: once the socket exists, a SIGTERM must remove it.
    let mut term = signal(SignalKind::terminate()).map_err(io_err("signal"))?;
    let mut int = signal(SignalKind::interrupt()).map_err(io_err("signal"))?;
    let Bound { listener, _lock } = bind_locked(&state.paths, lock)?;
    let sock_path = state.paths.runtime.join("mono.sock");
    let uid = own_uid().map_err(io_err("reading own uid"))?;
    info!(socket = %sock_path.display(), "listening");

    let mut next_id = 0u64;
    let result = loop {
        tokio::select! {
            _ = term.recv() => break Ok(()),
            _ = int.recv() => break Ok(()),
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => {
                    let allowed = stream.peer_cred().is_ok_and(|c| peer_allowed(c.uid(), uid));
                    if !allowed {
                        warn!("dropping connection from another uid");
                        continue;
                    }
                    next_id += 1;
                    tokio::task::spawn_local(client_task(
                        ClientId(next_id),
                        stream,
                        state.clone(),
                        handler.clone(),
                    ));
                }
                Err(e) => warn!(error = %e, "accept failed"),
            },
        }
    };
    drop(listener);
    let _ = std::fs::remove_file(&sock_path);
    info!("shut down");
    result
}

enum Line {
    Text(String),
    TooLong,
    Eof,
}

/// Read one line, never buffering more than [`MAX_LINE`] + 1 bytes.
async fn read_line<R: AsyncBufReadExt + Unpin>(r: &mut R) -> io::Result<Line> {
    let mut buf = Vec::new();
    let n = (&mut *r)
        .take(MAX_LINE as u64 + 1)
        .read_until(b'\n', &mut buf)
        .await?;
    if n == 0 {
        return Ok(Line::Eof);
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
        return Ok(Line::Text(String::from_utf8_lossy(&buf).into_owned()));
    }
    Ok(if buf.len() > MAX_LINE {
        Line::TooLong
    } else {
        Line::Eof
    })
}

fn error_msg(message: String) -> ServerMsg {
    ServerMsg::Error {
        conv: None,
        message,
    }
}

async fn client_task(id: ClientId, stream: UnixStream, state: Rc<State>, handler: Rc<dyn Handler>) {
    let (rd, mut wr) = stream.into_split();
    let (tx, mut rx) = mpsc::channel::<ServerMsg>(QUEUE);
    state.clients.borrow_mut().push(tx.clone());

    let writer = tokio::task::spawn_local(async move {
        while let Some(msg) = rx.recv().await {
            let mut line = encode(&msg);
            line.push('\n');
            if wr.write_all(line.as_bytes()).await.is_err() {
                break;
            }
        }
        let _ = wr.shutdown().await;
    });

    let mut rd = BufReader::new(rd);
    loop {
        match read_line(&mut rd).await {
            Ok(Line::Text(line)) if line.trim().is_empty() => {}
            Ok(Line::Text(line)) => match decode(&line) {
                Ok(msg) => handler.on_msg(id, msg, tx.clone()),
                Err(e) => {
                    // The detail is for the log; the client gets something speakable.
                    debug!(id = id.0, error = %e, "bad line");
                    if tx.send(error_msg(BAD_REQUEST.into())).await.is_err() {
                        break;
                    }
                }
            },
            Ok(Line::TooLong) => {
                let _ = tx.send(error_msg("line too long".into())).await;
                break;
            }
            Ok(Line::Eof) | Err(_) => break,
        }
    }

    state.clients.borrow_mut().retain(|c| !c.same_channel(&tx));
    handler.on_disconnect(id);
    drop(tx);
    // Writer drains what is queued, then ends once every sender is gone.
    let _ = writer.await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_uid_must_match() {
        assert!(peer_allowed(1000, 1000));
        assert!(!peer_allowed(0, 1000));
        assert!(!peer_allowed(1001, 1000));
    }

    #[test]
    fn own_uid_matches_file_owner() {
        let f = tempfile::NamedTempFile::new().unwrap();
        assert_eq!(own_uid().unwrap(), f.as_file().metadata().unwrap().uid());
    }
}
