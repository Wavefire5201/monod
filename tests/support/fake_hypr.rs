//! Fake Hyprland request socket: scripted replies per command prefix, every request recorded.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixListener;
use tokio::task::JoinHandle;

/// What a matching request gets.
#[derive(Clone)]
enum Reply {
    Text(String),
    /// Accept, then never answer.
    Hang,
    /// Answer after a delay.
    Slow(Duration, String),
}

#[derive(Default)]
struct Inner {
    replies: Vec<(String, Reply)>,
    requests: Vec<String>,
}

/// A listening fake; dropped, it stops.
pub struct FakeHypr {
    path: PathBuf,
    inner: Arc<Mutex<Inner>>,
    task: JoinHandle<()>,
}

impl Drop for FakeHypr {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl FakeHypr {
    /// Listens on `dir/.socket.sock`. Needs a running tokio runtime.
    pub fn start(dir: &Path) -> Self {
        let path = dir.join(".socket.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let inner = Arc::new(Mutex::new(Inner::default()));
        let shared = inner.clone();
        let task = tokio::spawn(async move {
            while let Ok((mut s, _)) = listener.accept().await {
                let shared = shared.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = s.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                    let reply = {
                        let mut g = shared.lock().unwrap();
                        g.requests.push(req.clone());
                        g.replies
                            .iter()
                            .find(|(p, _)| req.starts_with(p.as_str()))
                            .map(|(_, r)| r.clone())
                    };
                    match reply {
                        Some(Reply::Text(t)) => {
                            let _ = s.write_all(t.as_bytes()).await;
                        }
                        Some(Reply::Slow(d, t)) => {
                            tokio::time::sleep(d).await;
                            let _ = s.write_all(t.as_bytes()).await;
                        }
                        Some(Reply::Hang) => std::future::pending::<()>().await,
                        None => {
                            let _ = s.write_all(b"unknown request").await;
                        }
                    }
                });
            }
        });
        Self { path, inner, task }
    }

    /// The socket path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Answers requests starting with `prefix` with `text`.
    pub fn reply(&self, prefix: &str, text: &str) {
        self.add(prefix, Reply::Text(text.to_owned()));
    }

    /// Answers `prefix` with `text` from now on, dropping its earlier replies.
    pub fn replace(&self, prefix: &str, text: &str) {
        self.inner
            .lock()
            .unwrap()
            .replies
            .retain(|(p, _)| p != prefix);
        self.reply(prefix, text);
    }

    /// Accepts requests starting with `prefix` and never answers.
    pub fn hang(&self, prefix: &str) {
        self.add(prefix, Reply::Hang);
    }

    /// Answers after `delay`.
    pub fn slow(&self, prefix: &str, delay: Duration, text: &str) {
        self.add(prefix, Reply::Slow(delay, text.to_owned()));
    }

    fn add(&self, prefix: &str, r: Reply) {
        self.inner
            .lock()
            .unwrap()
            .replies
            .push((prefix.to_owned(), r));
    }

    /// Every request received, in order.
    pub fn requests(&self) -> Vec<String> {
        self.inner.lock().unwrap().requests.clone()
    }
}
