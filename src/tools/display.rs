//! `display` tool: a picture in `imv` or a video in `mpv`, one at a time, both with the app
//! id `mono-display`, which a Hyprland rule floats and centres.
//!
//! No text a page, search or file chose reaches a viewer's argv beyond the absolute target:
//! imv shell-expands its window title (`title_text`, wordexp), so it gets no `-w`.

use std::cell::Cell;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use url::Url;

use super::detach::{STOP_WITH_MONO, spawn_unit};
use super::files::{self, Media};
use super::web_fetch::spoken_url;
use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::net;
use crate::protocol::DisplayKind;
use crate::safety::{BAD_NAME, FileGuard, Promotion, web_url};
use crate::text::single_line;

/// Longest `query`.
const QUERY_MAX: usize = 100;
/// Largest picture downloaded (spec §13).
const IMAGE_MAX: u64 = 50 << 20;
/// Limit for one picture download.
const IMAGE_TIMEOUT: Duration = Duration::from_secs(20);
/// Largest Commons API reply read.
const API_MAX: usize = 1 << 20;
/// Limit for the Commons API call.
const API_TIMEOUT: Duration = Duration::from_secs(10);
/// Least `MemAvailable`, in KiB, for starting a video (ruling #29): mpv and yt-dlp take
/// hundreds of MB, and the local model's watchdog kills its server below 2.5 GB.
const MIN_AVAILABLE_KIB: u64 = 3 << 20;
/// Limit for each `systemctl --user` call.
const STOP_TIMEOUT: Duration = Duration::from_secs(5);
/// Every display unit, for `systemctl`: tracked or left by a crashed run.
const UNITS: &str = "mono-display-*";
/// The viewers' Wayland app id, which the window rule matches.
const APP_ID: &str = "mono-display";
/// Bytes of a download the sniff looks at.
const SNIFF_BYTES: u64 = 4096;
/// What a throttled or refused Commons call is unavailable as (ruling #33).
const COMMONS: &str = "Wikimedia Commons";
/// What a video can't start for when memory is short.
const LOW_MEMORY: &str = "not enough memory";
/// Refusal for a download that isn't a picture.
const NOT_PICTURE: &str = "That isn't a picture I can show.";
/// What `close` says when nothing is open.
const NOTHING: &str = "Nothing is showing.";
/// What a search found nothing as; never the query, which the model chose.
const NO_MATCH: &str = "a picture like that";
/// Picture types a download may have, with its cache file's extension; each is one of the
/// `files.open` image types.
const IMAGE_EXT: [(&str, &str); 9] = [
    ("image/png", "png"),
    ("image/jpeg", "jpg"),
    ("image/gif", "gif"),
    ("image/webp", "webp"),
    ("image/bmp", "bmp"),
    ("image/avif", "avif"),
    ("image/heif", "heif"),
    ("image/heic", "heic"),
    ("image/tiff", "tiff"),
];
/// ISO media brands of AVIF and HEIF pictures.
const HEIF_BRANDS: [&[u8]; 10] = [
    b"avif", b"avis", b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1",
];

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    ShowImage,
    PlayVideo,
    Close,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    action: Action,
    /// Web address.
    url: Option<String>,
    /// File in the user's folders.
    path: Option<String>,
    /// What to search for.
    query: Option<String>,
}

/// Where a picture or video comes from: exactly one of `url`, `path` or `query`.
#[derive(Debug)]
enum Source {
    Url(Url),
    Path(String),
    Query(String),
}

fn source(a: Args) -> Result<Source, ToolError> {
    let given = |s: Option<String>| s.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    match (given(a.url), given(a.path), given(a.query)) {
        (Some(u), None, None) => Ok(Source::Url(web_url(&u)?)),
        (None, Some(p), None) => Ok(Source::Path(p)),
        (None, None, Some(q)) => {
            if q.chars().count() > QUERY_MAX {
                return Err(ToolError::BadArgs("`query` is over 100 characters".into()));
            }
            let q = single_line(&q, QUERY_MAX);
            if q.is_empty() {
                return Err(ToolError::BadArgs("`query` is empty".into()));
            }
            Ok(Source::Query(q))
        }
        _ => Err(ToolError::BadArgs(
            "give exactly one of `url`, `path` or `query`".into(),
        )),
    }
}

fn refused(msg: &str) -> ToolError {
    ToolError::Refused(msg.into())
}

fn failed(e: impl std::fmt::Display) -> ToolError {
    ToolError::Failed(e.to_string())
}

fn spoken(text: &str) -> ToolOutput {
    ToolOutput {
        text: text.into(),
        template: Some(text.into()),
        ..ToolOutput::default()
    }
}

/// `MemAvailable` in KiB from `/proc/meminfo` text.
pub(crate) fn mem_available_kib(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|l| {
        let rest = l.strip_prefix("MemAvailable:")?;
        rest.split_whitespace().next()?.parse().ok()
    })
}

/// Whether `head` starts like one of the [`IMAGE_EXT`] types.
fn image_magic(head: &[u8]) -> bool {
    let at = |r: std::ops::Range<usize>| head.get(r).unwrap_or_default();
    head.starts_with(b"\x89PNG\r\n\x1a\n")
        || head.starts_with(b"\xff\xd8\xff")
        || head.starts_with(b"GIF87a")
        || head.starts_with(b"GIF89a")
        || (head.starts_with(b"RIFF") && at(8..12) == b"WEBP")
        || head.starts_with(b"BM")
        || head.starts_with(b"II*\0")
        || head.starts_with(b"MM\0*")
        || (at(4..8) == b"ftyp" && HEIF_BRANDS.contains(&at(8..12)))
}

/// Whether the file at `path` is a picture by its bytes, and nothing a handler would run.
fn is_picture(path: &Path) -> bool {
    let mut head = Vec::new();
    let read = fs::File::open(path).and_then(|f| f.take(SNIFF_BYTES).read_to_end(&mut head));
    read.is_ok() && image_magic(&head) && !files::exec_magic(&head)
}

/// The cache file stem for `url`: not a security use (ruling #33).
fn cache_stem(url: &Url) -> String {
    let mut h = DefaultHasher::new();
    url.as_str().hash(&mut h);
    format!("{:016x}", h.finish())
}

/// The picture cache directory.
fn cache_dir(ctx: &ToolCtx) -> PathBuf {
    ctx.paths.cache.join("display")
}

/// Removes every file in the picture cache but `keep`.
fn clear_cache(dir: &Path, keep: Option<&Path>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if Some(p.as_path()) != keep
            && e.file_type().is_ok_and(|t| !t.is_dir())
            && let Err(err) = fs::remove_file(&p)
        {
            tracing::debug!(error = %err, "display cache file not removed");
        }
    }
}

/// Runs a `systemctl` command and returns its stdout; a non-zero exit is `Failed`.
async fn systemctl(ctx: &ToolCtx, cmd: &[String]) -> Result<String, ToolError> {
    let o = ctx.run.run(cmd, STOP_TIMEOUT).await?;
    if o.status != 0 {
        return Err(ToolError::Failed(format!(
            "systemctl exited {}: {}",
            o.status,
            single_line(&o.stderr, 200)
        )));
    }
    Ok(o.stdout)
}

/// Maps a 403 or 429 from Commons to `Unavailable` (ruling #33).
fn throttled(e: ToolError) -> ToolError {
    match net::http_status(&e) {
        Some(403 | 429) => ToolError::Unavailable(COMMONS.into()),
        _ => e,
    }
}

/// Downloads the picture at `url` into the cache, refusing anything but an image type with
/// image bytes.
async fn download(ctx: &ToolCtx, url: &Url) -> Result<PathBuf, ToolError> {
    let dir = cache_dir(ctx);
    fs::create_dir_all(&dir).map_err(failed)?;
    let stem = cache_stem(url);
    let place = |_: &Url, ct: &str| {
        let mime = ct.split(';').next().unwrap_or_default().trim();
        IMAGE_EXT
            .iter()
            .find(|(m, _)| m.eq_ignore_ascii_case(mime))
            .map(|(_, ext)| dir.join(format!("{stem}.{ext}")))
            .ok_or_else(|| refused(NOT_PICTURE))
    };
    let (path, _) = net::download_checked(ctx, url, IMAGE_MAX, IMAGE_TIMEOUT, place).await?;
    if !is_picture(&path) {
        let _ = fs::remove_file(&path);
        return Err(refused(NOT_PICTURE));
    }
    Ok(path)
}

#[derive(Debug, Deserialize)]
struct Reply {
    query: Option<Pages>,
}

#[derive(Debug, Deserialize)]
struct Pages {
    #[serde(default)]
    pages: std::collections::HashMap<String, Page>,
}

#[derive(Debug, Deserialize)]
struct Page {
    #[serde(default)]
    index: u32,
    #[serde(default)]
    imageinfo: Vec<Info>,
}

#[derive(Debug, Deserialize)]
struct Info {
    thumburl: Option<String>,
    mime: Option<String>,
}

/// The thumbnail of the first picture Commons finds for `q`, in search order. Titles are
/// never used: they are uploaders' text.
async fn commons(ctx: &ToolCtx, q: &str) -> Result<Url, ToolError> {
    let mut api = ctx.endpoints.commons.join("w/api.php").map_err(failed)?;
    api.query_pairs_mut()
        .append_pair("action", "query")
        .append_pair("generator", "search")
        .append_pair("gsrsearch", q)
        .append_pair("gsrnamespace", "6")
        .append_pair("gsrlimit", "5")
        .append_pair("prop", "imageinfo")
        .append_pair("iiprop", "url|mime")
        .append_pair("iiurlwidth", "1280")
        .append_pair("format", "json");
    let got = net::get_capped(ctx, &api, API_MAX, API_TIMEOUT)
        .await
        .map_err(throttled)?;
    let reply: Reply = serde_json::from_slice(&got.body).map_err(failed)?;
    let mut pages: Vec<Page> = reply
        .query
        .map(|q| q.pages.into_values().collect())
        .unwrap_or_default();
    pages.sort_by_key(|p| p.index);
    pages
        .into_iter()
        .find_map(|p| {
            let info = p.imageinfo.into_iter().find(|i| {
                i.mime
                    .as_deref()
                    .is_some_and(|m| m.to_ascii_lowercase().starts_with("image/"))
            })?;
            let thumb = web_url(info.thumburl.as_deref()?).ok()?;
            from_upload(&thumb, &ctx.endpoints.commons_upload).then_some(thumb)
        })
        .ok_or_else(|| ToolError::NotFound(NO_MATCH.into()))
}

/// Whether `url` lies under `base` (`https://upload.wikimedia.org/`): same scheme, host and
/// port, and a path below its path.
fn from_upload(url: &Url, base: &Url) -> bool {
    url.scheme() == base.scheme()
        && url.host_str() == base.host_str()
        && url.port_or_known_default() == base.port_or_known_default()
        && url.path().starts_with(base.path())
}

/// What to start and what the overlay shows.
struct Target {
    /// The file or address handed to the viewer.
    arg: String,
    /// The display event's `ref`.
    shown: String,
    /// The downloaded picture, if any.
    cache: Option<PathBuf>,
}

/// The `display` tool.
#[derive(Debug)]
pub struct Display {
    /// Canonical home, for `~/` paths.
    home: PathBuf,
    /// `/proc/meminfo`, or a test's stand-in.
    meminfo: PathBuf,
    /// The millisecond in the last unit name, so each name is new.
    last_ms: Cell<i64>,
}

impl Display {
    /// The tool over `$HOME` and `/proc/meminfo`.
    #[must_use]
    pub fn from_env() -> Self {
        let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("/"), PathBuf::from);
        Self::new(
            fs::canonicalize(&home).unwrap_or(home),
            "/proc/meminfo".into(),
        )
    }

    fn new(home: PathBuf, meminfo: PathBuf) -> Self {
        Self {
            home,
            meminfo,
            last_ms: Cell::new(0),
        }
    }

    /// A unit name no earlier call used: `mono-display-<ms>`.
    fn unit_name(&self, ctx: &ToolCtx) -> String {
        let now = (ctx.clock)().timestamp().as_millisecond();
        let ms = now.max(self.last_ms.get() + 1);
        self.last_ms.set(ms);
        format!("mono-display-{ms}")
    }

    /// Refuses a video while `MemAvailable` is under [`MIN_AVAILABLE_KIB`].
    fn check_memory(&self) -> Result<(), ToolError> {
        let text = fs::read_to_string(&self.meminfo).map_err(failed)?;
        match mem_available_kib(&text) {
            Some(kib) if kib >= MIN_AVAILABLE_KIB => Ok(()),
            Some(_) => Err(ToolError::Unavailable(LOW_MEMORY.into())),
            None => Err(ToolError::Failed("no MemAvailable".into())),
        }
    }

    /// Stops every display unit and empties the cache but `keep`.
    async fn stop(&self, ctx: &ToolCtx, keep: Option<&Path>) -> Result<(), ToolError> {
        let cmd = ["systemctl", "--user", "stop", UNITS].map(String::from);
        let out = systemctl(ctx, &cmd).await;
        clear_cache(&cache_dir(ctx), keep);
        out.map(drop)
    }

    /// `close`: whether a display unit was active, then [`Self::stop`].
    async fn close(&self, ctx: &ToolCtx) -> Result<ToolOutput, ToolError> {
        let cmd = [
            "systemctl",
            "--user",
            "list-units",
            UNITS,
            "--state=active",
            "--no-legend",
            "--plain",
        ]
        .map(String::from);
        let active = !systemctl(ctx, &cmd).await?.trim().is_empty();
        self.stop(ctx, None).await?;
        Ok(spoken(if active { "Closed it." } else { NOTHING }))
    }

    /// A file in the user's folders that `media` takes, checked as `files.open` checks.
    async fn local(&self, ctx: &ToolCtx, path: String, media: Media) -> Result<Target, ToolError> {
        let (cfg, home) = (ctx.config.files.clone(), self.home.clone());
        let canon = files::blocking(move || {
            files::openable(&FileGuard::new(&cfg, &home), Path::new(&path))
        })
        .await?;
        // Absolute, so it starts with `/` and can't be read as an option.
        let arg = canon.to_str().ok_or_else(|| refused(BAD_NAME))?.to_owned();
        files::probe(ctx, &arg, media).await?;
        Ok(Target {
            shown: files::home_relative(&self.home, &canon),
            arg,
            cache: None,
        })
    }

    async fn image(&self, ctx: &ToolCtx, src: Source) -> Result<Target, ToolError> {
        let (file, shown) = match src {
            Source::Path(p) => return self.local(ctx, p, Media::Image).await,
            Source::Url(u) => (download(ctx, &u).await?, u.to_string()),
            Source::Query(q) => {
                let thumb = commons(ctx, &q).await?;
                let file = download(ctx, &thumb).await.map_err(throttled)?;
                (file, format!("query:{q}"))
            }
        };
        Ok(Target {
            // Absolute (under the cache) and named by a hash, never by the page.
            arg: file.to_str().ok_or_else(|| refused(BAD_NAME))?.to_owned(),
            shown,
            cache: Some(file),
        })
    }

    async fn video(&self, ctx: &ToolCtx, src: Source) -> Result<Target, ToolError> {
        match src {
            Source::Path(p) => self.local(ctx, p, Media::Playable).await,
            Source::Url(u) => {
                // Only the start is checked: mpv and yt-dlp resolve and follow redirects
                // themselves (ruling #33).
                net::check_url(&ctx.net, &u).await?;
                Ok(Target {
                    arg: u.to_string(),
                    shown: u.to_string(),
                    cache: None,
                })
            }
            Source::Query(q) => {
                if !ctx.run.exists("yt-dlp") {
                    return Err(ToolError::Unavailable("yt-dlp".into()));
                }
                Ok(Target {
                    arg: format!("ytdl://ytsearch1:{q}"),
                    shown: format!("query:{q}"),
                    cache: None,
                })
            }
        }
    }

    /// Resolves the target, stops what is showing, then starts the viewer in a new unit.
    async fn show(
        &self,
        ctx: &ToolCtx,
        action: Action,
        src: Source,
    ) -> Result<ToolOutput, ToolError> {
        let (program, kind, done) = if action == Action::ShowImage {
            ("imv", DisplayKind::Image, "Here it is.")
        } else {
            ("mpv", DisplayKind::Video, "Playing it.")
        };
        if !ctx.run.exists(program) {
            return Err(ToolError::Unavailable(program.into()));
        }
        let t = if action == Action::ShowImage {
            self.image(ctx, src).await?
        } else {
            self.check_memory()?;
            self.video(ctx, src).await?
        };
        let argv: Vec<String> = if action == Action::ShowImage {
            // No `-w`: imv shell-expands the title.
            vec!["imv".into(), "-i".into(), APP_ID.into(), "--".into(), t.arg]
        } else {
            let ipc = ctx.paths.runtime.join("mpv.sock");
            vec![
                "mpv".into(),
                format!("--wayland-app-id={APP_ID}"),
                format!("--input-ipc-server={}", ipc.display()),
                "--force-window=immediate".into(),
                "--".into(),
                t.arg,
            ]
        };
        let unit = self.unit_name(ctx);
        if let Err(e) = self.stop(ctx, t.cache.as_deref()).await {
            tracing::warn!(error = ?e, "previous display not stopped");
        }
        let props = ["-p", STOP_WITH_MONO];
        if let Err(e) = spawn_unit(ctx, Some(&unit), "display", &props, &argv).await {
            if let Some(c) = &t.cache {
                let _ = fs::remove_file(c);
            }
            return Err(e);
        }
        Ok(ToolOutput {
            display: Some((kind, t.shown)),
            ..spoken(done)
        })
    }
}

/// The action named in `args`.
fn action_of(args: &Value) -> Option<&str> {
    args.get("action").and_then(Value::as_str)
}

impl Tool for Display {
    fn name(&self) -> &'static str {
        "display"
    }

    fn description(&self) -> &'static str {
        "Show a picture or play a video or stream on screen from one of url, path or query (searched online), or close it."
    }

    fn capability(&self) -> &'static str {
        "show pictures and play videos on screen"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["show_image", "play_video", "close"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        self.actions().contains(&action).then_some(Tier::Act)
    }

    fn label(&self, args: &Value) -> String {
        match action_of(args) {
            Some("play_video") => "Playing the video".into(),
            Some("close") => "Closing the display".into(),
            _ if args.get("query").is_some_and(|q| !q.is_null()) => "Finding a picture".into(),
            _ => "Showing the picture".into(),
        }
    }

    fn confirm_question(&self, args: &Value) -> String {
        let shown = args.get("url").and_then(Value::as_str).and_then(spoken_url);
        match (action_of(args), shown) {
            (Some("play_video"), Some(h)) => format!("Play the video from {h}?"),
            (Some("play_video"), None) => "Play that video?".into(),
            (_, Some(h)) => format!("Show the picture from {h}?"),
            (_, None) => "Show that picture?".into(),
        }
    }

    // Outside text could steer a download or a player to any address (spec §12.2).
    fn promotion(&self, action: &str, args: &Value) -> Promotion {
        let shows = matches!(action, "show_image" | "play_video");
        if shows && args.get("url").is_some_and(|u| !u.is_null()) {
            Promotion::Always
        } else {
            Promotion::No
        }
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let a: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            match a.action {
                Action::Close => self.close(ctx).await,
                action => {
                    let src = source(a)?;
                    self.show(ctx, action, src).await
                }
            }
        })
    }

    // Closes every display unit and empties the picture cache (ruling #27).
    fn shutdown<'a>(&'a self, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            self.stop(ctx, None).await?;
            Ok(ToolOutput::default())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::http::{HeaderMap, StatusCode, Uri, header};
    use axum::response::IntoResponse;
    use axum::routing::get;
    use serde_json::json;
    use tempfile::TempDir;

    use super::*;
    use crate::config::{self, Config, Paths};
    use crate::safety::{OUTSIDE, Taint, effective_tier};
    use crate::tools::files::WONT_OPEN;
    use crate::tools::{CmdOutput, Endpoints, FakeRunner, NetPolicy, test_ctx, tool_tokens};

    const FIXTURE: &str = include_str!("../../tests/data/commons.json");
    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR";
    const JPEG: &[u8] = b"\xff\xd8\xff\xe0\0\x10JFIF\0";
    const PRIVATE: &str = "I can't open local or private addresses.";

    /// What the fake site saw and how its API answers.
    #[derive(Default)]
    struct Site {
        /// `path?query` of every request.
        seen: Mutex<Vec<String>>,
        /// `User-Agent` of every request.
        agents: Mutex<Vec<String>>,
        /// The API's status and body; the fixture when unset.
        api: Mutex<Option<(StatusCode, String)>>,
    }

    /// A `.tmpXXXX` home whose `Docs` is the read list, with the cache, runtime and meminfo
    /// stand-in beside it, and a fake site the context may reach.
    struct Rig {
        _dir: TempDir,
        docs: PathBuf,
        cache: PathBuf,
        runtime: PathBuf,
        tool: Display,
        run: Rc<FakeRunner>,
        ctx: ToolCtx,
        base: Url,
        site: Arc<Site>,
    }

    async fn serve(site: Arc<Site>) -> Url {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = Url::parse(&format!("http://{}/", l.local_addr().unwrap())).unwrap();
        let fixture = FIXTURE.replace("{base}", base.as_str());
        let file = |ct: &'static str, body: Vec<u8>| {
            move || {
                let body = body.clone();
                async move { ([(header::CONTENT_TYPE, ct)], body) }
            }
        };
        let app = Router::new()
            .route(
                "/w/api.php",
                get(
                    |axum::extract::State(s): axum::extract::State<Arc<Site>>| async move {
                        let api = s.api.lock().unwrap().clone();
                        match api {
                            Some((status, body)) => (status, body).into_response(),
                            None => (
                                [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
                                fixture,
                            )
                                .into_response(),
                        }
                    },
                ),
            )
            .route("/thumb/red-panda.jpg", get(file("image/jpeg", JPEG.into())))
            .route("/a.png", get(file("image/png", PNG.into())))
            .route("/b.png", get(file("image/png", PNG.into())))
            .route("/typed.png", get(file("IMAGE/PNG; x=1", PNG.into())))
            .route("/page", get(file("text/html", b"<p>hi</p>".to_vec())))
            .route("/svg", get(file("image/svg+xml", b"<svg/>".to_vec())))
            .route(
                "/list.png",
                get(file("image/png", b"#EXTM3U\nhttp://10.0.0.1/\n".to_vec())),
            )
            .route(
                "/text.png",
                get(file("image/png", b"<svg onload=x>".to_vec())),
            )
            .route(
                "/big.png",
                get(|| async {
                    let mut body = PNG.to_vec();
                    body.resize(60_000_000, 0);
                    ([(header::CONTENT_TYPE, "image/png")], body)
                }),
            )
            .route(
                "/private",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(header::LOCATION, "http://10.0.0.1/x.png")],
                    )
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                site.clone(),
                |axum::extract::State(s): axum::extract::State<Arc<Site>>,
                 uri: Uri,
                 h: HeaderMap,
                 req: axum::extract::Request,
                 next: axum::middleware::Next| async move {
                    let pq = uri.path_and_query().map(ToString::to_string);
                    s.seen.lock().unwrap().push(pq.unwrap_or_default());
                    let ua = h.get(header::USER_AGENT).and_then(|v| v.to_str().ok());
                    s.agents.lock().unwrap().push(ua.unwrap_or_default().into());
                    next.run(req).await
                },
            ))
            .with_state(site);
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        base
    }

    async fn rig() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let home = fs::canonicalize(dir.path()).unwrap();
        let docs = home.join("Docs");
        fs::create_dir_all(&docs).unwrap();
        let (cache, runtime) = (home.join("cache"), home.join("run"));
        let meminfo = home.join("meminfo");
        fs::write(
            &meminfo,
            "MemTotal: 32000000 kB\nMemAvailable: 8000000 kB\n",
        )
        .unwrap();
        let run = Rc::new(FakeRunner::new());
        for p in ["systemd-run", "systemctl"] {
            run.script(p, CmdOutput::default());
        }
        run.set_exists("imv").set_exists("mpv").set_exists("yt-dlp");
        run.script(
            "xdg-mime",
            CmdOutput {
                stdout: "image/png\n".into(),
                ..CmdOutput::default()
            },
        );
        let site = Arc::new(Site::default());
        let base = serve(site.clone()).await;
        let mut ctx =
            test_ctx(run.clone()).with_fixed_clock("2026-12-10T09:00:00[UTC]".parse().unwrap());
        ctx.config = Rc::new(Config {
            files: config::Files {
                allow: vec![docs.clone()],
                write: vec![docs.join("w")],
            },
            ..Config::default()
        });
        ctx.paths = Rc::new(Paths {
            config: home.join("config"),
            state: home.join("state"),
            cache: cache.clone(),
            runtime: runtime.clone(),
        });
        ctx.endpoints.commons = base.clone();
        ctx.endpoints.commons_upload = base.join("thumb/").unwrap();
        ctx.net = NetPolicy {
            allow_hosts: vec![format!(
                "{}:{}",
                base.host_str().unwrap(),
                base.port().unwrap()
            )],
            ..NetPolicy::default()
        };
        Rig {
            _dir: dir,
            docs,
            cache: cache.join("display"),
            runtime,
            tool: Display::new(home, meminfo),
            run,
            ctx,
            base,
            site,
        }
    }

    impl Rig {
        async fn go(&self, args: Value) -> Result<ToolOutput, ToolError> {
            self.tool.call(args, &self.ctx).await
        }

        async fn image_url(&self, path: &str) -> Result<ToolOutput, ToolError> {
            let url = self.base.join(path).unwrap();
            self.go(json!({"action": "show_image", "url": url.as_str()}))
                .await
        }

        /// The unit named `mono-display-<now + n>`.
        fn unit(&self, n: i64) -> String {
            let ms = (self.ctx.clock)().timestamp().as_millisecond();
            format!("mono-display-{}", ms + n)
        }

        /// The argv of every `systemd-run`, from the viewer on.
        fn started(&self) -> Vec<Vec<String>> {
            self.run
                .calls()
                .into_iter()
                .filter(|c| c[0] == "systemd-run")
                .map(|c| {
                    let at = c.iter().position(|a| a == "--").unwrap();
                    c[at + 1..].to_vec()
                })
                .collect()
        }

        fn cached(&self) -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = fs::read_dir(&self.cache)
                .map(|d| d.flatten().map(|e| e.path()).collect())
                .unwrap_or_default();
            v.sort();
            v
        }
    }

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_owned()).collect()
    }

    fn stop_all() -> Vec<String> {
        argv(&["systemctl", "--user", "stop", "mono-display-*"])
    }

    fn list_active() -> Vec<String> {
        argv(&[
            "systemctl",
            "--user",
            "list-units",
            "mono-display-*",
            "--state=active",
            "--no-legend",
            "--plain",
        ])
    }

    /// Makes `list-units` report one active display unit.
    fn one_active(r: &Rig) {
        r.run.script_when(
            "systemctl",
            "list-units",
            CmdOutput {
                stdout: "mono-display-1.service loaded active running /usr/bin/imv\n".into(),
                ..CmdOutput::default()
            },
        );
    }

    /// No argv element carries shell syntax or text the page or file chose.
    fn no_derived_text(r: &Rig, words: &[&str]) {
        for c in r.run.calls() {
            for a in &c {
                assert!(!a.contains(['$', '`']), "{c:?}");
                for w in words {
                    assert!(!a.contains(w), "{w:?} in {c:?}");
                }
            }
        }
    }

    fn cache_file(r: &Rig, url: &Url, ext: &str) -> PathBuf {
        r.cache.join(format!("{}.{ext}", cache_stem(url)))
    }

    #[tokio::test]
    async fn query_finds_a_commons_picture_and_shows_it() {
        let r = rig().await;
        let o = r
            .go(json!({"action": "show_image", "query": "red panda"}))
            .await
            .unwrap();
        assert_eq!(o.template.as_deref(), Some("Here it is."));
        assert_eq!(o.text, "Here it is.");
        assert_eq!(
            o.display,
            Some((DisplayKind::Image, "query:red panda".into()))
        );
        assert!(o.untrusted.is_none() && !o.bulk);
        // The API call, then the first image result's thumbnail (the PDF ranks first).
        let seen = r.site.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "{seen:?}");
        let api = Url::parse(&format!("http://x{}", seen[0])).unwrap();
        assert_eq!(api.path(), "/w/api.php");
        let params: Vec<(String, String)> = api.query_pairs().into_owned().collect();
        let want = [
            ("action", "query"),
            ("generator", "search"),
            ("gsrsearch", "red panda"),
            ("gsrnamespace", "6"),
            ("gsrlimit", "5"),
            ("prop", "imageinfo"),
            ("iiprop", "url|mime"),
            ("iiurlwidth", "1280"),
            ("format", "json"),
        ]
        .map(|(k, v)| (k.to_owned(), v.to_owned()));
        assert_eq!(params, want);
        assert_eq!(seen[1], "/thumb/red-panda.jpg");
        let ua = format!("mono/{} (local desktop assistant)", crate::VERSION);
        assert!(r.site.agents.lock().unwrap().iter().all(|a| *a == ua));
        // Downloaded into the cache, then shown through a fresh transient unit.
        let thumb = r.base.join("/thumb/red-panda.jpg").unwrap();
        let file = cache_file(&r, &thumb, "jpg");
        assert_eq!(fs::read(&file).unwrap(), JPEG);
        assert_eq!(r.cached(), std::slice::from_ref(&file));
        let unit = format!("--unit={}", r.unit(0));
        assert_eq!(
            r.run.calls(),
            [
                stop_all(),
                argv(&[
                    "systemd-run",
                    "--user",
                    "--collect",
                    "--quiet",
                    "--expand-environment=no",
                    "-p",
                    "Type=exec",
                    "--description=mono display",
                    &unit,
                    "-p",
                    "StopPropagatedFrom=mono.service",
                    "--",
                    "imv",
                    "-i",
                    "mono-display",
                    "--",
                    file.to_str().unwrap(),
                ]),
            ]
        );
        // The title `Red panda $(touch x).jpg` reaches no program.
        no_derived_text(&r, &["Red panda", "touch"]);
    }

    #[test]
    fn thumbnails_come_only_from_the_upload_host() {
        let up = Endpoints::default().commons_upload;
        assert_eq!(up.as_str(), "https://upload.wikimedia.org/");
        let ok = |u: &str| from_upload(&Url::parse(u).unwrap(), &up);
        assert!(ok(
            "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/x.jpg/1280px-x.jpg"
        ));
        for bad in [
            "http://upload.wikimedia.org/x.jpg",
            "https://upload.wikimedia.org.evil.example/x.jpg",
            "https://upload.wikimedia.org:8443/x.jpg",
            "https://evil.example/upload.wikimedia.org/x.jpg",
            "https://commons.wikimedia.org/x.jpg",
        ] {
            assert!(!ok(bad), "{bad}");
        }
        let sub = Url::parse("http://127.0.0.1:9/thumb/").unwrap();
        let in_sub = |u: &str| from_upload(&Url::parse(u).unwrap(), &sub);
        assert!(in_sub("http://127.0.0.1:9/thumb/a.jpg"));
        assert!(!in_sub("http://127.0.0.1:9/full/a.jpg"));
    }

    #[tokio::test]
    async fn commons_refusals_and_misses() {
        for status in [StatusCode::TOO_MANY_REQUESTS, StatusCode::FORBIDDEN] {
            let r = rig().await;
            *r.site.api.lock().unwrap() = Some((status, "slow down".into()));
            assert_eq!(
                r.go(json!({"action": "show_image", "query": "red panda"}))
                    .await,
                Err(ToolError::Unavailable("Wikimedia Commons".into())),
                "{status}"
            );
            assert!(r.started().is_empty() && r.cached().is_empty());
        }
        let r = rig().await;
        *r.site.api.lock().unwrap() = Some((StatusCode::OK, r#"{"batchcomplete":""}"#.into()));
        assert_eq!(
            r.go(json!({"action": "show_image", "query": "zzqx"})).await,
            Err(ToolError::NotFound("a picture like that".into()))
        );
        assert!(r.started().is_empty());
    }

    #[tokio::test]
    async fn next_show_stops_the_first_and_deletes_its_file() {
        let r = rig().await;
        r.image_url("/a.png").await.unwrap();
        let a = cache_file(&r, &r.base.join("/a.png").unwrap(), "png");
        assert_eq!(r.cached(), [a]);
        let o = r.image_url("/b.png").await.unwrap();
        let b = cache_file(&r, &r.base.join("/b.png").unwrap(), "png");
        assert_eq!(r.cached(), std::slice::from_ref(&b));
        let url = r.base.join("/b.png").unwrap();
        assert_eq!(o.display, Some((DisplayKind::Image, url.to_string())));
        let calls = r.run.calls();
        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0], stop_all());
        assert_eq!(calls[2], stop_all());
        assert!(calls[1].contains(&format!("--unit={}", r.unit(0))));
        assert!(calls[3].contains(&format!("--unit={}", r.unit(1))));
        assert_eq!(r.started()[1][..3], argv(&["imv", "-i", "mono-display"]));
        // The same picture again keeps its (rewritten) file.
        r.image_url("/b.png").await.unwrap();
        assert_eq!(r.cached(), [b]);
    }

    #[tokio::test]
    async fn oversized_pictures_fail_and_leave_nothing() {
        let r = rig().await;
        assert_eq!(
            r.image_url("/big.png").await,
            Err(ToolError::Failed("too large".into()))
        );
        assert!(r.started().is_empty());
        assert!(r.cached().is_empty(), "{:?}", r.cached());
    }

    #[tokio::test]
    async fn private_picture_urls_are_refused() {
        let r = rig().await;
        // The redirect hop is private.
        assert_eq!(r.image_url("/private").await, Err(refused(PRIVATE)));
        // Without the test exemption the fake itself is loopback.
        let mut r = rig().await;
        r.ctx.net = NetPolicy::default();
        assert_eq!(r.image_url("/a.png").await, Err(refused(PRIVATE)));
        // A name that resolves to a private address.
        r.ctx.net = NetPolicy::fixed(&[("intranet.example", "192.168.1.5".parse().unwrap())]);
        assert_eq!(
            r.go(json!({"action": "show_image", "url": "intranet.example/cam.jpg"}))
                .await,
            Err(refused(PRIVATE))
        );
        assert!(r.site.seen.lock().unwrap().is_empty());
        assert!(r.started().is_empty() && r.cached().is_empty());
    }

    #[tokio::test]
    async fn downloads_must_be_pictures() {
        for path in ["/page", "/svg", "/list.png", "/text.png"] {
            let r = rig().await;
            assert_eq!(
                r.image_url(path).await,
                Err(refused("That isn't a picture I can show.")),
                "{path}"
            );
            assert!(r.started().is_empty(), "{path}");
            assert!(r.cached().is_empty(), "{path}: {:?}", r.cached());
        }
        // The type is matched without case or parameters.
        let r = rig().await;
        r.image_url("/typed.png").await.unwrap();
        assert_eq!(r.cached().len(), 1);
    }

    #[tokio::test]
    async fn a_failed_start_leaves_no_file_or_unit() {
        let r = rig().await;
        r.run.script(
            "systemd-run",
            CmdOutput {
                status: 1,
                stderr: "Unit already exists".into(),
                ..CmdOutput::default()
            },
        );
        assert!(matches!(
            r.image_url("/a.png").await,
            Err(ToolError::Failed(_))
        ));
        assert!(r.cached().is_empty());
        let o = r.go(json!({"action": "close"})).await.unwrap();
        assert_eq!(o.template.as_deref(), Some("Nothing is showing."));
    }

    #[tokio::test]
    async fn local_pictures_and_videos_pass_the_open_checks() {
        let r = rig().await;
        let pic = r.docs.join("cat.png");
        fs::write(&pic, PNG).unwrap();
        let o = r
            .go(json!({"action": "show_image", "path": pic}))
            .await
            .unwrap();
        assert_eq!(
            o.display,
            Some((DisplayKind::Image, "~/Docs/cat.png".into()))
        );
        assert_eq!(
            r.started(),
            [argv(&[
                "imv",
                "-i",
                "mono-display",
                "--",
                pic.to_str().unwrap()
            ])]
        );
        // A file name with shell syntax goes only as the target path.
        let odd = r.docs.join("a $(id) `id`.png");
        fs::write(&odd, PNG).unwrap();
        r.go(json!({"action": "show_image", "path": odd}))
            .await
            .unwrap();
        let started = r.started();
        assert_eq!(
            started[1],
            argv(&["imv", "-i", "mono-display", "--", odd.to_str().unwrap()])
        );
        assert!(
            started
                .iter()
                .flatten()
                .filter(|a| a.contains('$'))
                .all(|a| a == odd.to_str().unwrap())
        );
        assert!(
            r.run
                .calls()
                .iter()
                .any(|c| c[..3] == argv(&["xdg-mime", "query", "filetype"]))
        );
        assert!(r.cached().is_empty());
        // A picture is no video, and a PDF no picture.
        assert_eq!(
            r.go(json!({"action": "play_video", "path": pic})).await,
            Err(refused(WONT_OPEN))
        );
        r.run.script(
            "xdg-mime",
            CmdOutput {
                stdout: "application/pdf\n".into(),
                ..CmdOutput::default()
            },
        );
        fs::write(r.docs.join("a.pdf"), "%PDF-1.7").unwrap();
        assert_eq!(
            r.go(json!({"action": "show_image", "path": r.docs.join("a.pdf")}))
                .await,
            Err(refused(WONT_OPEN))
        );
        // A playlist or edit list named like a video never reaches mpv.
        r.run.script(
            "xdg-mime",
            CmdOutput {
                stdout: "video/mp4\n".into(),
                ..CmdOutput::default()
            },
        );
        for (name, body) in [
            ("list.mp4", "#EXTM3U\nhttp://10.0.0.1/\n"),
            ("edl.mp4", "# mpv EDL v0\nhttp://10.0.0.1/a.mkv\n"),
        ] {
            fs::write(r.docs.join(name), body).unwrap();
            assert_eq!(
                r.go(json!({"action": "play_video", "path": r.docs.join(name)}))
                    .await,
                Err(refused(WONT_OPEN)),
                "{name}"
            );
        }
        // Outside the read list.
        assert_eq!(
            r.go(json!({"action": "play_video", "path": "/etc/hostname"}))
                .await,
            Err(refused(OUTSIDE))
        );
        assert_eq!(r.started().len(), 2);
        let clip = r.docs.join("clip.mp4");
        fs::write(&clip, b"\0\0\0\x18ftypmp42").unwrap();
        let o = r
            .go(json!({"action": "play_video", "path": "clip.mp4"}))
            .await
            .unwrap();
        assert_eq!(
            o.display,
            Some((DisplayKind::Video, "~/Docs/clip.mp4".into()))
        );
        assert_eq!(r.started()[2].last().unwrap(), clip.to_str().unwrap());
    }

    #[tokio::test]
    async fn mpv_gets_the_url_after_dashdash() {
        let mut r = rig().await;
        r.ctx.net = NetPolicy::fixed(&[("video.example", "93.184.216.34".parse().unwrap())]);
        let o = r
            .go(json!({"action": "play_video", "url": "video.example/clip?t=3"}))
            .await
            .unwrap();
        assert_eq!(o.template.as_deref(), Some("Playing it."));
        let url = "https://video.example/clip?t=3";
        assert_eq!(o.display, Some((DisplayKind::Video, url.into())));
        let ipc = format!(
            "--input-ipc-server={}",
            r.runtime.join("mpv.sock").display()
        );
        assert_eq!(
            r.started(),
            [argv(&[
                "mpv",
                "--wayland-app-id=mono-display",
                &ipc,
                "--force-window=immediate",
                "--",
                url,
            ])]
        );
        // Nothing was fetched: mpv does that.
        assert!(r.site.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn private_video_urls_are_refused() {
        let mut r = rig().await;
        r.ctx.net = NetPolicy::fixed(&[("nas.example", "10.1.2.3".parse().unwrap())]);
        for url in [
            "http://127.0.0.1:8317/",
            "http://[::1]/v.mp4",
            "nas.example/movie.mkv",
            "http://169.254.169.254/",
        ] {
            assert_eq!(
                r.go(json!({"action": "play_video", "url": url})).await,
                Err(refused(PRIVATE)),
                "{url}"
            );
        }
        assert!(r.started().is_empty());
    }

    #[tokio::test]
    async fn video_query_is_a_ytsearch() {
        let r = rig().await;
        let o = r
            .go(json!({"action": "play_video", "query": "red panda"}))
            .await
            .unwrap();
        assert_eq!(
            o.display,
            Some((DisplayKind::Video, "query:red panda".into()))
        );
        assert_eq!(
            r.started()[0][4..],
            argv(&["--", "ytdl://ytsearch1:red panda"])
        );
        assert!(r.site.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn video_needs_three_gb_free() {
        assert_eq!(MIN_AVAILABLE_KIB, 3 * 1024 * 1024);
        let r = rig().await;
        let at =
            |kib: u64| fs::write(&r.tool.meminfo, format!("MemAvailable: {kib} kB\n")).unwrap();
        at(MIN_AVAILABLE_KIB - 1);
        let play = json!({"action": "play_video", "query": "red panda"});
        assert_eq!(
            r.go(play.clone()).await,
            Err(ToolError::Unavailable("not enough memory".into()))
        );
        assert!(r.started().is_empty());
        at(MIN_AVAILABLE_KIB);
        r.go(play).await.unwrap();
        assert_eq!(r.started().len(), 1);
        // Pictures don't check.
        at(1);
        r.image_url("/a.png").await.unwrap();
    }

    #[test]
    fn meminfo_parses() {
        let text = "MemTotal:       32768000 kB\nMemFree:  100 kB\nMemAvailable:    4096 kB\n";
        assert_eq!(mem_available_kib(text), Some(4096));
        assert_eq!(mem_available_kib("MemFree: 1 kB\n"), None);
        assert_eq!(mem_available_kib("MemAvailable: x kB\n"), None);
    }

    #[tokio::test]
    async fn missing_programs_are_unavailable() {
        let r = rig().await;
        let bare = Rc::new(FakeRunner::new());
        bare.script("systemd-run", CmdOutput::default());
        let mut ctx = test_ctx(bare.clone());
        ctx.paths = r.ctx.paths.clone();
        ctx.net = NetPolicy::fixed(&[("v.example", "93.184.216.34".parse().unwrap())]);
        let call = |a: Value| r.tool.call(a, &ctx);
        assert_eq!(
            call(json!({"action": "show_image", "url": "a.example/x.png"})).await,
            Err(ToolError::Unavailable("imv".into()))
        );
        assert_eq!(
            call(json!({"action": "play_video", "url": "v.example/x"})).await,
            Err(ToolError::Unavailable("mpv".into()))
        );
        bare.set_exists("mpv");
        assert_eq!(
            call(json!({"action": "play_video", "query": "x"})).await,
            Err(ToolError::Unavailable("yt-dlp".into()))
        );
        assert!(bare.calls().is_empty());
    }

    #[tokio::test]
    async fn sources_must_be_exactly_one() {
        let r = rig().await;
        for bad in [
            json!({"action": "show_image"}),
            json!({"action": "show_image", "url": " ", "query": ""}),
            json!({"action": "show_image", "url": "a.org/x.png", "query": "x"}),
            json!({"action": "play_video", "path": "a.mp4", "query": "x"}),
            json!({"action": "play_video", "query": "x".repeat(101)}),
            json!({"action": "play_video", "query": "\u{7}\n"}),
            json!({"action": "show_image", "url": "file:///etc/passwd"}),
            json!({"action": "show_image", "query": "x", "extra": 1}),
            json!({"action": "open"}),
        ] {
            assert!(
                matches!(r.go(bad.clone()).await, Err(ToolError::BadArgs(_))),
                "{bad}"
            );
        }
        assert!(r.run.calls().is_empty());
        // 100 characters is fine, and the query reaches yt-dlp as one line.
        let q = format!("{}\nb", "a".repeat(98));
        r.go(json!({"action": "play_video", "query": q}))
            .await
            .unwrap();
        let want = format!("ytdl://ytsearch1:{} b", "a".repeat(98));
        assert_eq!(r.started()[0].last().unwrap(), &want);
    }

    #[tokio::test]
    async fn close_stops_the_unit_or_says_nothing_is_showing() {
        let r = rig().await;
        // Nothing active: say so, and still sweep any leftover.
        let o = r.go(json!({"action": "close"})).await.unwrap();
        assert_eq!(o.template.as_deref(), Some("Nothing is showing."));
        assert!(o.display.is_none());
        assert_eq!(r.run.calls(), [list_active(), stop_all()]);
        r.image_url("/a.png").await.unwrap();
        one_active(&r);
        let o = r.go(json!({"action": "close"})).await.unwrap();
        assert_eq!(o.template.as_deref(), Some("Closed it."));
        assert_eq!(
            r.run.calls()[r.run.calls().len() - 2..],
            [list_active(), stop_all()]
        );
        assert!(r.cached().is_empty());
        // A unit monod never tracked (a crashed run's) counts too.
        let fresh = rig().await;
        one_active(&fresh);
        let o = fresh.go(json!({"action": "close"})).await.unwrap();
        assert_eq!(o.template.as_deref(), Some("Closed it."));
        // A failing systemctl is a failure, not "nothing".
        let bad = rig().await;
        bad.run.script(
            "systemctl",
            CmdOutput {
                status: 1,
                stderr: "Failed to connect to bus".into(),
                ..CmdOutput::default()
            },
        );
        assert!(matches!(
            bad.go(json!({"action": "close"})).await,
            Err(ToolError::Failed(_))
        ));
    }

    #[tokio::test]
    async fn a_failing_stop_still_shows_the_next() {
        let r = rig().await;
        r.run.script_when(
            "systemctl",
            "stop",
            CmdOutput {
                status: 1,
                ..CmdOutput::default()
            },
        );
        r.image_url("/a.png").await.unwrap();
        assert_eq!(r.started().len(), 1);
    }

    #[tokio::test]
    async fn shutdown_stops_every_display_unit_and_empties_the_cache() {
        let r = rig().await;
        // A leftover unit or file from a crashed run goes too.
        fs::create_dir_all(&r.cache).unwrap();
        fs::write(r.cache.join("0000000000000000.png"), PNG).unwrap();
        r.tool.shutdown(&r.ctx).await.unwrap();
        assert_eq!(r.run.calls(), [stop_all()]);
        assert!(r.cached().is_empty());
        r.image_url("/a.png").await.unwrap();
        r.tool.shutdown(&r.ctx).await.unwrap();
        assert_eq!(r.run.calls().last().unwrap(), &stop_all());
        assert!(r.cached().is_empty());
    }

    #[test]
    fn image_types_are_open_types_with_magic() {
        for (m, _) in IMAGE_EXT {
            assert!(Media::Image.takes(m), "{m}");
        }
        for head in [
            PNG,
            JPEG,
            b"GIF89a\x01\0",
            b"RIFF\0\0\0\0WEBPVP8 ",
            b"BM\0\0",
            b"II*\0\x08\0",
            b"\0\0\0\x1cftypavif\0\0",
            b"\0\0\0\x18ftypheic",
        ] {
            assert!(image_magic(head), "{head:?}");
        }
        for head in [
            &b"<svg/>"[..],
            b"#EXTM3U",
            b"RIFF\0\0\0\0AVI ",
            b"\0\0\0\x18ftypmp42",
            b"",
        ] {
            assert!(!image_magic(head), "{head:?}");
        }
    }

    #[test]
    fn tiers_labels_questions_and_promotion() {
        let d = Display::from_env();
        assert_eq!(d.actions(), ["show_image", "play_video", "close"]);
        for a in d.actions() {
            assert_eq!(d.tier(a), Some(Tier::Act), "{a}");
        }
        assert_eq!(d.tier("open"), None);
        assert_eq!(d.capability(), "show pictures and play videos on screen");
        let img = json!({"action": "show_image", "url": "https://pics.example.org/a.png?d=1"});
        let vid = json!({"action": "play_video", "url": "http://videos.example.com:8080/v"});
        let q = json!({"action": "show_image", "query": "red panda"});
        let p = json!({"action": "play_video", "path": "~/Videos/a.mp4"});
        let close = json!({"action": "close", "url": "https://x.org/"});
        assert_eq!(d.label(&q), "Finding a picture");
        assert_eq!(d.label(&img), "Showing the picture");
        assert_eq!(d.label(&vid), "Playing the video");
        assert_eq!(d.label(&close), "Closing the display");
        assert_eq!(
            d.confirm_question(&img),
            "Show the picture from pics.example.org/a.png d=1?"
        );
        assert_eq!(
            d.confirm_question(&vid),
            "Play the video from videos.example.com:8080/v?"
        );
        // The path and query are where a tainted model would put stolen text.
        let ask = |a: &str, u: &str| d.confirm_question(&json!({"action": a, "url": u}));
        assert_eq!(
            ask("show_image", "https://evil.org/c?d=secret"),
            "Show the picture from evil.org/c d=secret?"
        );
        assert_eq!(
            ask("play_video", "https://evil.org/"),
            "Play the video from evil.org?"
        );
        assert_eq!(
            ask(
                "play_video",
                &format!("https://evil.org/?d={}", "a".repeat(100))
            ),
            format!(
                "Play the video from evil.org/ d={}… and more?",
                "a".repeat(48)
            )
        );
        assert_eq!(
            d.confirm_question(&json!({"action": "show_image", "url": "::"})),
            "Show that picture?"
        );
        assert_eq!(d.promotion("show_image", &img), Promotion::Always);
        assert_eq!(d.promotion("play_video", &vid), Promotion::Always);
        assert_eq!(d.promotion("show_image", &q), Promotion::No);
        assert_eq!(d.promotion("play_video", &p), Promotion::No);
        assert_eq!(d.promotion("close", &close), Promotion::No);
        // Tainted, a URL asks; a search or a file doesn't.
        let t = Taint::tainted_by("web:x");
        assert_eq!(effective_tier(&d, "show_image", &img, &t), Tier::Confirm);
        assert_eq!(effective_tier(&d, "play_video", &vid, &t), Tier::Confirm);
        assert_eq!(effective_tier(&d, "show_image", &q, &t), Tier::Act);
        assert_eq!(effective_tier(&d, "play_video", &p, &t), Tier::Act);
        assert_eq!(
            effective_tier(&d, "show_image", &img, &Taint::default()),
            Tier::Act
        );
    }

    #[test]
    fn registered_after_web_fetch_before_files() {
        let r = crate::tools::Registry::default_v1();
        let names: Vec<_> = r.capabilities().iter().map(|c| c.0).collect();
        let at = |n: &str| names.iter().position(|x| *x == n).unwrap();
        assert_eq!(at("display"), at("web_fetch") + 1);
        assert_eq!(at("files"), at("display") + 1);
    }

    #[test]
    fn budget() {
        let n = tool_tokens("display");
        eprintln!("display schema tokens: {n} (max 150)");
        assert!(n <= 150, "{n}");
    }
}
