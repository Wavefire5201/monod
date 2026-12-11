//! `monoctl` entry point.

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, ErrorKind, IsTerminal, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use jiff::tz::TimeZone;
use mono::config::{Config, Paths, Provider};
use mono::memory::Store;
use mono::memory::cli::{self, Consent, Forgot};
use mono::memory::embed::POTION;
use mono::memory::hermes;
use mono::protocol::{ClientMsg, ServerMsg, Source, StatusInfo, decode_server, encode_client};
use serde_json::Value;

const TIMEOUT: Duration = Duration::from_secs(2);

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some("--version") => {
            println!("monoctl {}", mono::VERSION);
            ExitCode::SUCCESS
        }
        Some("status") => status(),
        Some("announce") => announce(std::env::args().skip(2).collect()),
        Some("ask") => ask(&std::env::args().skip(2).collect::<Vec<_>>().join(" ")),
        Some("doctor") => doctor(&std::env::args().skip(2).collect::<Vec<_>>()),
        Some("memory") => memory(&std::env::args().skip(2).collect::<Vec<_>>()),
        _ => {
            eprintln!(
                "usage: monoctl status | announce [--notify TITLE] TEXT | ask TEXT | doctor [--setup [--force]] | memory list|search|forget|export|import-hermes|fetch-model | --version"
            );
            ExitCode::from(2)
        }
    }
}

fn status() -> ExitCode {
    match fetch_status() {
        Ok(info) => {
            print_status(&info);
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("monoctl: {msg}");
            ExitCode::FAILURE
        }
    }
}

/// `announce [--notify TITLE] TEXT...`: have the voice engine say TEXT. With `--notify`, a
/// critical desktop notification follows (so a timer still shows when monod is down); it
/// comes second because a missing notification daemon can stall `notify-send` for ~25 s.
fn announce(mut args: Vec<String>) -> ExitCode {
    let title =
        (args.first().map(String::as_str) == Some("--notify") && args.len() > 1).then(|| {
            args.remove(0);
            args.remove(0)
        });
    let text = args.join(" ");
    if text.trim().is_empty() {
        eprintln!("usage: monoctl announce [--notify TITLE] TEXT");
        return ExitCode::from(2);
    }
    let sent = send_announce(&text);
    if let Err(msg) = &sent {
        eprintln!("monoctl: {msg}");
    }
    if let Some(title) = title {
        let shown = std::process::Command::new("notify-send")
            .args(["-u", "critical", "-a", "mono", "--", &title, &text])
            .status();
        if !shown.is_ok_and(|s| s.success()) {
            eprintln!("monoctl: notify-send failed");
        }
    }
    if sent.is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn send_announce(text: &str) -> Result<(), String> {
    let mut stream = connect()?;
    let io = |e: std::io::Error| format!("talking to monod: {e}");
    let hello = ClientMsg::Hello {
        client: "monoctl".into(),
    };
    let msg = ClientMsg::Announce { text: text.into() };
    for m in [hello, msg] {
        writeln!(stream, "{}", encode_client(&m)).map_err(io)?;
    }
    stream.flush().map_err(io)
}

fn connect() -> Result<UnixStream, String> {
    let paths = Paths::from_env().map_err(|e| e.to_string())?;
    let sock = paths.runtime.join("mono.sock");
    let stream = UnixStream::connect(&sock).map_err(|e| match e.kind() {
        ErrorKind::NotFound | ErrorKind::ConnectionRefused => "monod isn't running".to_string(),
        _ => format!("connecting to {}: {e}", sock.display()),
    })?;
    let io = |e: std::io::Error| format!("talking to monod: {e}");
    stream.set_read_timeout(Some(TIMEOUT)).map_err(io)?;
    stream.set_write_timeout(Some(TIMEOUT)).map_err(io)?;
    Ok(stream)
}

fn fetch_status() -> Result<StatusInfo, String> {
    let mut stream = connect()?;
    let io = |e: std::io::Error| format!("talking to monod: {e}");
    let hello = ClientMsg::Hello {
        client: "monoctl".into(),
    };
    for msg in [hello, ClientMsg::Status] {
        writeln!(stream, "{}", encode_client(&msg)).map_err(io)?;
    }
    let mut reader = BufReader::new(stream);
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).map_err(io)? == 0 {
            return Err("monod closed the connection".into());
        }
        match decode_server(line.trim_end()).map_err(|e| e.to_string())? {
            ServerMsg::Status(info) => return Ok(info),
            ServerMsg::Error { message, .. } => return Err(format!("monod: {message}")),
            _ => {}
        }
    }
}

fn print_status(s: &StatusInfo) {
    println!("model: {}", s.model);
    println!("slot_free: {}", s.slot_free);
    println!("memory_facts: {}", s.memory_facts);
    println!("memory: {}", s.memory);
    println!("rss_mb: {}", s.rss_mb);
    println!("uptime_s: {}", s.uptime_s);
    for (name, n) in &s.served {
        println!("served.{name}: {n}");
    }
}

/// `ask TEXT...`: one typed turn. Streams the reply (rewriting the line on a terminal),
/// prints tool labels, and asks `y/N` on stdin for confirmations.
fn ask(text: &str) -> ExitCode {
    if text.trim().is_empty() {
        eprintln!("usage: monoctl ask TEXT");
        return ExitCode::from(2);
    }
    match run_ask(text) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("monoctl: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn send(stream: &mut UnixStream, msg: &ClientMsg) -> Result<(), String> {
    let io = |e: std::io::Error| format!("talking to monod: {e}");
    writeln!(stream, "{}", encode_client(msg)).map_err(io)?;
    stream.flush().map_err(io)
}

fn run_ask(text: &str) -> Result<(), String> {
    let mut stream = connect()?;
    // monod enforces the turn timeout; only the writes keep theirs.
    stream.set_read_timeout(None).map_err(|e| e.to_string())?;
    let reader = stream.try_clone().map_err(|e| e.to_string())?;
    let conv = format!(
        "typed-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis())
    );
    let hello = ClientMsg::Hello {
        client: "monoctl".into(),
    };
    send(&mut stream, &hello)?;
    let ask = ClientMsg::Ask {
        conv: conv.clone(),
        text: text.into(),
        source: Source::Typed,
    };
    send(&mut stream, &ask)?;
    let tty = std::io::stdout().is_terminal();
    let mut out = std::io::stdout();
    let mut open_line = false;
    let mut lines = BufReader::new(reader);
    loop {
        let mut line = String::new();
        let n = lines.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("monod went away".into());
        }
        let msg = decode_server(line.trim_end()).map_err(|e| e.to_string())?;
        // Finish a rewritten line before printing anything that isn't the reply.
        if open_line && !matches!(msg, ServerMsg::Delta { .. } | ServerMsg::Done { .. }) {
            let _ = writeln!(out);
            open_line = false;
        }
        match msg {
            ServerMsg::Delta { text, .. } if tty => {
                let _ = write!(out, "\r{text}\x1b[K");
                let _ = out.flush();
                open_line = true;
            }
            ServerMsg::Tool { label, .. } => {
                let _ = writeln!(out, "[tool] {label}");
            }
            ServerMsg::Confirm {
                confirm_id,
                question,
                ..
            } => {
                let _ = write!(out, "{question} [y/N] ");
                let _ = out.flush();
                let yes = read_yes(&mut std::io::stdin().lock());
                if !std::io::stdin().is_terminal() {
                    let _ = writeln!(out);
                }
                let answer = ClientMsg::Answer {
                    conv: conv.clone(),
                    confirm_id,
                    yes,
                };
                send(&mut stream, &answer)?;
            }
            ServerMsg::Done { text, .. } => {
                let _ = if tty {
                    writeln!(out, "\r{text}\x1b[K")
                } else {
                    writeln!(out, "{text}")
                };
                let _ = out.flush();
                return send(&mut stream, &ClientMsg::End { conv });
            }
            ServerMsg::Error { message, .. } => return Err(message),
            _ => {}
        }
    }
}

use mono::memory::cli::read_yes;

/// `doctor [--setup [--force]]`: check the install, or copy the CPA key into place.
fn doctor(args: &[String]) -> ExitCode {
    let has = |f: &str| args.iter().any(|a| a == f);
    let known = args.iter().all(|a| a == "--setup" || a == "--force");
    if !known || (has("--force") && !has("--setup")) {
        eprintln!("usage: monoctl doctor [--setup [--force]]");
        return ExitCode::from(2);
    }
    if has("--setup") {
        return match setup_key(has("--force")) {
            Ok(msg) => {
                println!("{msg}");
                ExitCode::SUCCESS
            }
            Err(msg) => {
                eprintln!("monoctl: {msg}");
                ExitCode::FAILURE
            }
        };
    }
    let Ok(rt) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        eprintln!("monoctl: cannot start the async runtime");
        return ExitCode::FAILURE;
    };
    let checks = rt.block_on(run_checks());
    let mut failed = false;
    for (name, status) in checks {
        failed |= matches!(status, Check::Fail(_));
        println!("{name}: {status}");
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

const MEMORY_USAGE: &str = "usage: monoctl memory list [--all] [--json] | search TEXT... | forget ID... [--yes] | export [PATH] [--force] | import-hermes PATH [--dry-run] [--no-wait] [--quiet] | fetch-model";

/// `memory list|search|forget|export|fetch-model`. All but `fetch-model` open `memory.db`
/// directly, so they work with monod running or stopped.
fn memory(args: &[String]) -> ExitCode {
    let Some((cmd, rest)) = args.split_first() else {
        eprintln!("{MEMORY_USAGE}");
        return ExitCode::from(2);
    };
    let result = match cmd.as_str() {
        "list" => memory_list(rest),
        "search" => memory_search(rest),
        "forget" => memory_forget(rest),
        "export" => memory_export(rest),
        "import-hermes" => memory_import_hermes(rest),
        "fetch-model" if rest.is_empty() => fetch_model().map(|()| ExitCode::SUCCESS),
        _ => {
            eprintln!("{MEMORY_USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("monoctl: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn usage_err(what: &str) -> ExitCode {
    eprintln!("{what}");
    ExitCode::from(2)
}

/// The database read-only, or `None` when monod hasn't made it yet.
fn read_store() -> Result<(Paths, Option<Store>), String> {
    let paths = Paths::from_env().map_err(|e| e.to_string())?;
    let store = cli::open_existing(&cli::db_path(&paths)).map_err(|e| e.to_string())?;
    Ok((paths, store))
}

fn memory_list(args: &[String]) -> Result<ExitCode, String> {
    if let Some(bad) = args
        .iter()
        .find(|a| !matches!(a.as_str(), "--all" | "--json"))
    {
        return Ok(usage_err(&format!(
            "monoctl memory list: unknown argument {bad}"
        )));
    }
    let all = args.iter().any(|a| a == "--all");
    let (_, store) = read_store()?;
    let facts = match &store {
        Some(s) => s.list(all).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    if args.iter().any(|a| a == "--json") {
        println!("{}", cli::list_json(&facts));
    } else {
        print!("{}", cli::list_text(&facts, &TimeZone::system()));
    }
    Ok(ExitCode::SUCCESS)
}

fn memory_search(args: &[String]) -> Result<ExitCode, String> {
    let query = args.join(" ");
    if query.trim().is_empty() {
        return Ok(usage_err("usage: monoctl memory search TEXT..."));
    }
    let (paths, store) = read_store()?;
    let Some(store) = store else {
        println!("No matches.");
        return Ok(ExitCode::SUCCESS);
    };
    let (emb, why) = cli::load_embedder(&paths, &POTION);
    if emb.is_none() {
        eprintln!("monoctl: keyword search only: {why}");
    }
    let hits = cli::search(&store, emb.as_deref(), &query).map_err(|e| e.to_string())?;
    print!("{}", cli::search_text(&hits, &TimeZone::system()));
    Ok(ExitCode::SUCCESS)
}

fn memory_forget(args: &[String]) -> Result<ExitCode, String> {
    let yes = args.iter().any(|a| a == "--yes");
    let mut ids = Vec::new();
    for a in args.iter().filter(|a| *a != "--yes") {
        match a.trim_start_matches('#').parse::<i64>() {
            Ok(id) => ids.push(id),
            Err(_) => {
                return Ok(usage_err(&format!("monoctl memory forget: not an id: {a}")));
            }
        }
    }
    if ids.is_empty() {
        return Ok(usage_err("usage: monoctl memory forget ID... [--yes]"));
    }
    let paths = Paths::from_env().map_err(|e| e.to_string())?;
    let db = cli::db_path(&paths);
    if !db.exists() {
        eprintln!(
            "monoctl: no memories: {}",
            ids.iter()
                .map(|i| format!("#{i}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        return Ok(ExitCode::FAILURE);
    }
    let mut store = Store::open(&db).map_err(|e| e.to_string())?;
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let consent = if yes {
        Consent::Yes
    } else if stdin_is_tty() {
        Consent::Ask(&mut input)
    } else {
        Consent::Unavailable
    };
    let done = cli::forget(&mut store, &ids, consent, &mut std::io::stderr())
        .map_err(|e| e.to_string())?;
    Ok(match done {
        Forgot::Done {
            erased,
            text_may_remain,
        } => {
            let note = if text_may_remain {
                " Some text may stay on disk until mono checkpoints."
            } else {
                ""
            };
            println!("Forgot {erased}.{note}");
            ExitCode::SUCCESS
        }
        Forgot::Declined => {
            println!("Nothing forgotten.");
            ExitCode::FAILURE
        }
        Forgot::NeedsYes => {
            eprintln!("monoctl: not a terminal; pass --yes to forget without asking");
            ExitCode::from(2)
        }
        Forgot::Unknown(ids) => {
            let list: Vec<String> = ids.iter().map(|i| format!("#{i}")).collect();
            eprintln!("monoctl: no such memory: {}", list.join(" "));
            ExitCode::FAILURE
        }
    })
}

fn stdin_is_tty() -> bool {
    std::io::stdin().is_terminal()
}

fn memory_export(args: &[String]) -> Result<ExitCode, String> {
    let force = args.iter().any(|a| a == "--force");
    let paths: Vec<&String> = args.iter().filter(|a| *a != "--force").collect();
    if paths.len() > 1 || paths.iter().any(|a| a.starts_with("--")) {
        return Ok(usage_err("usage: monoctl memory export [PATH] [--force]"));
    }
    let (_, store) = read_store()?;
    let empty;
    let store = if let Some(s) = &store {
        s
    } else {
        empty = Store::open_in_memory().map_err(|e| e.to_string())?;
        &empty
    };
    let json = cli::export(store).map_err(|e| e.to_string())?;
    match paths.first() {
        Some(p) => cli::write_export(Path::new(p), &json, force).map_err(|e| e.to_string())?,
        None => println!(
            "{}",
            serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?
        ),
    }
    Ok(ExitCode::SUCCESS)
}

/// How often `import-hermes` checks on its jobs, and for how long.
const IMPORT_POLL: Duration = Duration::from_secs(2);
const IMPORT_WAIT: Duration = Duration::from_secs(20 * 60);

/// `memory import-hermes PATH [--dry-run] [--no-wait] [--quiet]`: queues each entry of a copy
/// of Hermes's memory files for monod's writer, then waits for the writes. `--quiet` prints
/// counts and ids, never fact text.
fn memory_import_hermes(args: &[String]) -> Result<ExitCode, String> {
    const USAGE: &str =
        "usage: monoctl memory import-hermes PATH [--dry-run] [--no-wait] [--quiet]";
    let flag = |f: &str| args.iter().any(|a| a == f);
    let (dry, no_wait, quiet) = (flag("--dry-run"), flag("--no-wait"), flag("--quiet"));
    let paths: Vec<&String> = args
        .iter()
        .filter(|a| !matches!(a.as_str(), "--dry-run" | "--no-wait" | "--quiet"))
        .collect();
    let [path] = paths.as_slice() else {
        return Ok(usage_err(USAGE));
    };
    if path.starts_with("--") {
        return Ok(usage_err(USAGE));
    }
    let entries = hermes::parse_dir(Path::new(path)).map_err(|e| e.to_string())?;
    let paths = Paths::from_env().map_err(|e| e.to_string())?;
    let db = cli::db_path(&paths);
    if dry {
        let store = cli::open_existing(&db).map_err(|e| e.to_string())?;
        print!(
            "{}",
            hermes::dry_run(&entries, store.as_ref()).map_err(|e| e.to_string())?
        );
        return Ok(ExitCode::SUCCESS);
    }
    let mut store = Store::open(&db).map_err(|e| e.to_string())?;
    let queued =
        hermes::enqueue(&mut store, &entries, jiff::Timestamp::now()).map_err(|e| e.to_string())?;
    let mut skipped = 0;
    let mut waiting: Vec<(&hermes::HermesEntry, i64)> = Vec::new();
    for (e, q) in entries.iter().zip(&queued) {
        if let Some(line) = hermes::queued_line(e, *q) {
            println!("{line}");
        }
        match q.job() {
            Some(id) => waiting.push((e, id)),
            None => skipped += 1,
        }
    }
    let n = waiting.len();
    if n > 0 && no_wait {
        println!("queued {n}");
        return Ok(ExitCode::SUCCESS);
    }
    if n > 0 {
        match fetch_status() {
            Err(_) => {
                println!("queued {n}; monod will write them when it runs");
                return Ok(ExitCode::SUCCESS);
            }
            Ok(s) if s.memory != "on" => {
                println!(
                    "queued {n}; monod's memory is {}, so they wait until it's on",
                    s.memory
                );
                return Ok(ExitCode::SUCCESS);
            }
            Ok(_) => println!("queued {n}; waiting for monod to write them"),
        }
    }
    wait_for_writes(&store, waiting, skipped, quiet)
}

/// Prints each queued entry's result as monod writes it, for up to [`IMPORT_WAIT`], then the
/// totals. Fails when the writer gave a job up.
fn wait_for_writes(
    store: &Store,
    mut waiting: Vec<(&hermes::HermesEntry, i64)>,
    skipped: usize,
    quiet: bool,
) -> Result<ExitCode, String> {
    let (mut facts, mut written, mut failed) = (0, 0, 0);
    let end = std::time::Instant::now() + IMPORT_WAIT;
    while !waiting.is_empty() && std::time::Instant::now() < end {
        std::thread::sleep(IMPORT_POLL);
        let ids: Vec<i64> = waiting.iter().map(|(_, id)| *id).collect();
        let progress = hermes::progress(store, &ids).map_err(|e| e.to_string())?;
        let mut still = Vec::new();
        for ((e, id), p) in waiting.into_iter().zip(progress) {
            match &p {
                hermes::Progress::Pending => {
                    still.push((e, id));
                    continue;
                }
                hermes::Progress::Added(ids) => {
                    facts += ids.len();
                    written += 1;
                }
                hermes::Progress::NothingNew => written += 1,
                hermes::Progress::Failed(_) => failed += 1,
            }
            print!(
                "{}",
                hermes::done_lines(store, e, &p, quiet).map_err(|e| e.to_string())?
            );
        }
        waiting = still;
    }
    let mut total = format!("added {facts} facts from {written} entries, skipped {skipped}");
    if failed > 0 {
        let _ = write!(total, ", failed {failed}");
    }
    if !waiting.is_empty() {
        let _ = write!(
            total,
            "; {} still queued, monod will finish them",
            waiting.len()
        );
    }
    println!("{total}");
    Ok(if failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

/// Downloads the embedding model at its pinned revision and verifies every file. This is the
/// only download path: monod never fetches it. Does nothing when the files are already there
/// and verified.
fn fetch_model() -> Result<(), String> {
    use mono::memory::embed::{HF_BASE, download_redirect_policy, fetch_model, model_dir};
    let paths = Paths::from_env().map_err(|e| e.to_string())?;
    let dir = model_dir(&paths, POTION.name);
    if cli::report_if_present(&dir, &POTION, &mut std::io::stdout()).map_err(|e| e.to_string())? {
        return Ok(());
    }
    mono::llm::install_crypto();
    // Its own client: https-only redirects to the CDN, and a read timeout instead of a
    // total one.
    let http = reqwest::Client::builder()
        .redirect(download_redirect_policy())
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| format!("cannot build the HTTP client: {e}"))?;
    let base = reqwest::Url::parse(HF_BASE).map_err(|e| e.to_string())?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| "cannot start the async runtime".to_owned())?;
    println!(
        "fetching {} at {} into {}",
        POTION.repo,
        POTION.revision,
        dir.display()
    );
    rt.block_on(fetch_model(&http, &base, &dir, &POTION))
        .map_err(|e| e.to_string())?;
    cli::print_files(&POTION, &mut std::io::stdout()).map_err(|e| e.to_string())?;
    println!("ok");
    Ok(())
}

/// One doctor line's verdict; the text never contains a key.
enum Check {
    Ok(String),
    /// Optional and absent; does not fail the run.
    Missing(String),
    Fail(String),
    /// Works, but not as a real install should; does not fail the run.
    Warn(String),
    /// Neither good nor bad: printed as is (`yes`/`no`).
    Info(&'static str),
}

impl std::fmt::Display for Check {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (word, why) = match self {
            Self::Info(s) => return f.write_str(s),
            Self::Ok(s) => ("ok", s),
            Self::Missing(s) => ("missing", s),
            Self::Fail(s) => ("fail", s),
            Self::Warn(s) => ("warn", s),
        };
        if why.is_empty() {
            f.write_str(word)
        } else {
            write!(f, "{word} ({why})")
        }
    }
}

fn config_path() -> Result<PathBuf, String> {
    let paths = Paths::from_env().map_err(|e| e.to_string())?;
    Ok(paths.config.join("config.toml"))
}

async fn run_checks() -> Vec<(String, Check)> {
    let mut out: Vec<(String, Check)> = Vec::new();
    let loaded = config_path().and_then(|p| {
        Config::load(Some(&p))
            .map(|c| (c, p))
            .map_err(|e| e.to_string())
    });
    let cfg = match loaded {
        Ok((cfg, path)) => {
            let shown = if path.exists() {
                path.display().to_string()
            } else {
                format!("defaults; no {}", path.display())
            };
            out.push(("config".into(), Check::Ok(shown)));
            for w in cfg.test_warnings(false) {
                out.push(("test overrides".into(), Check::Warn(w)));
            }
            cfg
        }
        Err(e) => {
            out.push(("config".into(), Check::Fail(e)));
            Config::default()
        }
    };
    let status = fetch_status();
    let socket = match &status {
        Ok(_) => Check::Ok(String::new()),
        Err(e) => Check::Fail(e.clone()),
    };
    out.push(("socket".into(), socket));
    out.extend(memory_checks(status.as_ref().ok()));
    // Plain-http endpoints only, but reqwest wants a provider; same one as monod.
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    match reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(1))
        .build()
    {
        Ok(http) => {
            for name in &cfg.llm.order {
                let Some(p) = cfg.llm.providers.get(name) else {
                    continue;
                };
                let check = if p.slots {
                    check_slots(&http, p).await
                } else {
                    check_models(&http, p).await
                };
                out.push((name.clone(), check));
            }
        }
        Err(_) => out.push(("http".into(), Check::Fail("cannot build client".into()))),
    }
    for name in &cfg.llm.order {
        if let Some(f) = cfg
            .llm
            .providers
            .get(name)
            .and_then(|p| p.key_file.as_ref())
        {
            out.push((format!("key_file[{name}]"), check_key_file(f)));
        }
    }
    for tool in ["playerctl", "wpctl", "systemd-run", "notify-send"] {
        out.push((tool.into(), tool_check(&[tool])));
    }
    out.push(("launcher".into(), tool_check(&["uwsm", "gtk-launch"])));
    for tool in [
        "imv", "mpv", "yt-dlp", "grim", "wl-copy", "wl-paste", "xdg-open", "xdg-mime",
    ] {
        out.push((tool.into(), tool_check(&[tool])));
    }
    out.push((
        "agent-browser".into(),
        tool_check(&[&cfg.browser.agent_browser]),
    ));
    out.push((
        "browser engine".into(),
        tool_check(&[cfg.browser.engine.as_os_str()]),
    ));
    out.push(("hyprland".into(), check_hyprland().await));
    out.push(("monoline".into(), check_monoline().await));
    out.push(("local vision".into(), check_vision(&cfg).await));
    out
}

/// The memory lines: the database as monoctl sees it (never created or migrated here), what
/// monod says about its own memory, and whether the embedding model is on disk.
fn memory_checks(status: Option<&StatusInfo>) -> Vec<(String, Check)> {
    let mut out = Vec::new();
    let Ok(paths) = Paths::from_env() else {
        return out;
    };
    let db = match cli::inspect(&cli::db_path(&paths)) {
        Ok(None) => Check::Info("none yet (monod hasn't run)"),
        Ok(Some(i)) => {
            let counts = format!("{} facts, {} pending", i.facts, i.pending);
            if i.loose.is_empty() {
                Check::Ok(counts)
            } else {
                Check::Warn(format!("{counts}; {}, want 0600/0700", i.loose.join(", ")))
            }
        }
        Err(e) => Check::Fail(e.to_string()),
    };
    out.push(("memory".into(), db));
    if let Some(s) = status {
        out.push(("monod memory".into(), monod_memory(&s.memory)));
    }
    let dir = mono::memory::embed::model_dir(&paths, POTION.name);
    let embedder = if mono::memory::embed::model_present(&dir, &POTION) {
        Check::Ok(String::new())
    } else {
        Check::Missing("run monoctl memory fetch-model".into())
    };
    out.push(("embedder".into(), embedder));
    out
}

/// monod's own `status.memory`: `on` is fine, `disabled: …` fails, anything else (`off`) warns.
fn monod_memory(state: &str) -> Check {
    match state {
        "on" => Check::Ok("on".into()),
        m if m.starts_with("disabled") => Check::Fail(m.into()),
        m => Check::Warn(m.into()),
    }
}

/// The Hyprland socket answers `j/version`; no socket is `missing`, a broken one `fail`.
async fn check_hyprland() -> Check {
    use mono::hypr::{Hypr, HyprError};
    match Hypr::from_env().request("j/version").await {
        Ok(reply) => match serde_json::from_str::<Value>(&reply) {
            Ok(v) => Check::Ok(v.get("tag").and_then(Value::as_str).unwrap_or("").into()),
            Err(_) => Check::Fail("unexpected j/version reply".into()),
        },
        Err(HyprError::NoSocket) => Check::Missing("no socket".into()),
        Err(HyprError::Io(_)) => Check::Missing("socket not answering".into()),
        Err(e) => Check::Fail(e.to_string()),
    }
}

/// `monoline ipc lock isLocked` prints `true` or `false`; its exit status means nothing.
async fn check_monoline() -> Check {
    use tokio::process::Command;
    let run = Command::new("monoline")
        .args(["ipc", "lock", "isLocked"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .output();
    let out = match tokio::time::timeout(TIMEOUT, run).await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) if e.kind() == ErrorKind::NotFound => return Check::Missing(String::new()),
        Ok(Err(e)) => return Check::Fail(e.kind().to_string()),
        Err(_) => return Check::Fail("timed out".into()),
    };
    match String::from_utf8_lossy(&out.stdout).trim() {
        "false" => Check::Ok("unlocked".into()),
        "true" => Check::Ok("locked".into()),
        s if s.contains("not found") => Check::Missing("monoline isn't running".into()),
        _ => Check::Fail("unexpected reply".into()),
    }
}

/// Whether the local model takes images (the `screen` tool needs it); informational.
async fn check_vision(cfg: &Config) -> Check {
    let Ok(client) = mono::llm::Client::new() else {
        return Check::Info("no");
    };
    let yes = mono::llm::Router::new(client, cfg.llm.clone())
        .local_vision()
        .await;
    Check::Info(if yes { "yes" } else { "no" })
}

/// `http://host/v1` to `http://host/slots`.
fn slots_url(p: &Provider) -> url::Url {
    let mut url = p.url.clone();
    let path = url.path().trim_end_matches('/').to_owned();
    let base = path.strip_suffix("/v1").unwrap_or(&path);
    url.set_path(&format!("{base}/slots"));
    url.set_query(None);
    url
}

async fn check_slots(http: &reqwest::Client, p: &Provider) -> Check {
    let get = http
        .get(slots_url(p))
        .timeout(Duration::from_millis(300))
        .send()
        .await;
    // The router falls back to CPA, so a down local server is not a failure.
    let Ok(resp) = get else {
        return Check::Missing("unreachable".into());
    };
    if !resp.status().is_success() {
        return Check::Fail(format!("HTTP {}", resp.status().as_u16()));
    }
    let Ok(Value::Array(slots)) = resp.json::<Value>().await else {
        return Check::Fail("unexpected /slots reply".into());
    };
    let idle = slots
        .iter()
        .filter(|s| s.get("is_processing").and_then(Value::as_bool) == Some(false))
        .count();
    Check::Ok(format!("{idle} idle of {} slots", slots.len()))
}

async fn check_models(http: &reqwest::Client, p: &Provider) -> Check {
    let Ok(key) = p.key() else {
        return Check::Fail("key unavailable; run doctor --setup".into());
    };
    let mut url = p.url.clone();
    let path = format!("{}/models", url.path().trim_end_matches('/'));
    url.set_path(&path);
    let mut req = http.get(url).timeout(Duration::from_secs(2));
    if let Some(k) = &key {
        req = req.bearer_auth(k.expose());
    }
    // reqwest errors can carry the URL, never the header, but say only what we know.
    let Ok(resp) = req.send().await else {
        return Check::Fail("unreachable".into());
    };
    match resp.status().as_u16() {
        401 | 403 => Check::Fail("key rejected".into()),
        c if !(200..300).contains(&c) => Check::Fail(format!("HTTP {c}")),
        _ => match resp.json::<Value>().await {
            Ok(v) => {
                let n = v.get("data").and_then(Value::as_array).map_or(0, Vec::len);
                Check::Ok(format!("{n} models"))
            }
            Err(_) => Check::Fail("unexpected /models reply".into()),
        },
    }
}

fn check_key_file(path: &Path) -> Check {
    match std::fs::metadata(path) {
        Ok(m) if m.permissions().mode() & 0o077 != 0 => Check::Fail(format!(
            "mode {:04o}, want 0600",
            m.permissions().mode() & 0o777
        )),
        Ok(m) => Check::Ok(format!("{:04o}", m.permissions().mode() & 0o777)),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            Check::Fail(format!("{} not found; run doctor --setup", path.display()))
        }
        Err(e) => Check::Fail(e.kind().to_string()),
    }
}

/// Looks `names` up on `$PATH` without running anything; the first hit is ok.
fn tool_check<S: AsRef<std::ffi::OsStr>>(names: &[S]) -> Check {
    let path = std::env::var_os("PATH").unwrap_or_default();
    for name in names {
        let name = name.as_ref();
        let runs = |p: &Path| {
            std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        };
        // A configured full path is checked as it is, not against `$PATH`.
        let found = if Path::new(name).is_absolute() {
            runs(Path::new(name))
        } else {
            std::env::split_paths(&path).any(|d| runs(&d.join(name)))
        };
        if found {
            return Check::Ok(if names.len() > 1 {
                name.to_string_lossy().into_owned()
            } else {
                String::new()
            });
        }
    }
    Check::Missing(String::new())
}

/// First `sk-` item of the `api-keys:` list that is a direct child of the top-level `access:`
/// key. Other `api-keys:` lists (upstream providers, nested sections) are skipped. A line scan
/// is enough for CPA's config and avoids a YAML dependency.
fn find_cpa_key(yaml: &str) -> Option<String> {
    let indent = |l: &str| l.len() - l.trim_start().len();
    // YAML comments start at `#` preceded by whitespace; `sk-abc#def` is a value.
    let uncomment = |t: &str| t.split(" #").next().unwrap_or("").trim().to_owned();
    let mut in_access = false;
    let mut child_indent = None;
    let mut in_list = false;
    for l in yaml.lines() {
        let t = l.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if indent(l) == 0 {
            in_access = uncomment(t) == "access:";
            child_indent = None;
            in_list = false;
            continue;
        }
        if !in_access {
            continue;
        }
        let first = *child_indent.get_or_insert(indent(l));
        let item = t
            .strip_prefix('-')
            .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace));
        if indent(l) == first && item.is_none() {
            in_list = uncomment(t) == "api-keys:";
        } else if in_list && indent(l) >= first {
            let Some(item) = item else { continue };
            let item = item.trim();
            let value = match item.chars().next() {
                Some(q @ ('"' | '\'')) => item[1..].split(q).next().unwrap_or("").to_owned(),
                _ => uncomment(item),
            };
            if value.starts_with("sk-") {
                return Some(value);
            }
        }
    }
    None
}

/// Copies the CPA key into the configured key file (0600, atomically).
fn setup_key(force: bool) -> Result<String, String> {
    let src = match std::env::var_os("MONO_CPA_CONFIG") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(std::env::var_os("HOME").ok_or("HOME is not set")?)
            .join(".cli-proxy-api/config.yaml"),
    };
    let cfg = Config::load(Some(&config_path()?)).map_err(|e| e.to_string())?;
    let dest = cfg
        .llm
        .providers
        .get("cpa")
        .and_then(|p| p.key_file.clone())
        .ok_or("[llm.cpa] has no key_file")?;
    let yaml = std::fs::read_to_string(&src)
        .map_err(|e| format!("reading {}: {}", src.display(), e.kind()))?;
    let key = find_cpa_key(&yaml)
        .ok_or_else(|| format!("no sk- key under access.api-keys in {}", src.display()))?;
    match std::fs::read_to_string(&dest) {
        Ok(old) if old.trim() == key => {
            if std::fs::symlink_metadata(&dest).is_ok_and(|m| m.is_symlink()) {
                return Err("key file is a symlink".into());
            }
            std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("chmod {}: {}", dest.display(), e.kind()))?;
            return Ok(format!("the CPA key is already in {}", dest.display()));
        }
        Ok(_) if !force => return Err("key file exists; use --force".into()),
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(format!("reading {}: {}", dest.display(), e.kind())),
    }
    write_private(&dest, &key).map_err(|e| format!("writing {}: {}", dest.display(), e.kind()))?;
    Ok(format!("wrote the CPA key to {}", dest.display()))
}

/// Temp file (0600) next to `dest`, then rename over it.
fn write_private(dest: &Path, secret: &str) -> std::io::Result<()> {
    let dir = dest.parent().unwrap_or_else(|| Path::new("."));
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    let tmp = dir.join(format!(".cpa.key.{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let result = (|| {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        writeln!(f, "{secret}")?;
        f.sync_all()?;
        std::fs::rename(&tmp, dest)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::{Check, find_cpa_key, monod_memory};

    #[test]
    fn monod_memory_states_map_to_checks() {
        assert_eq!(monod_memory("on").to_string(), "ok (on)");
        assert_eq!(monod_memory("off").to_string(), "warn (off)");
        let d = monod_memory("disabled: database");
        assert!(matches!(d, Check::Fail(_)));
        assert_eq!(d.to_string(), "fail (disabled: database)");
    }

    const DECOY: &str =
        "openai-compatibility:\n  - name: up\n    api-keys:\n      - \"sk-upstream-secret\"\n";

    #[test]
    fn skips_decoy_sections_before_access() {
        let y = format!("{DECOY}access:\n  api-keys:\n    - \"sk-mine\"\n");
        assert_eq!(find_cpa_key(&y).as_deref(), Some("sk-mine"));
    }

    #[test]
    fn ignores_decoys_after_access_and_nested_ones() {
        let y = format!("access:\n  other: 1\n{DECOY}");
        assert_eq!(find_cpa_key(&y), None);
        let y = "access:\n  api-keys:\n    - \"sk-a\"\nnext:\n  api-keys:\n    - sk-b\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-a"));
    }

    #[test]
    fn comments_quotes_and_non_sk_items() {
        let y = "# top\naccess: # c\n  # note\n  api-keys: # c\n    # - \"sk-commented\"\n    - \"not-a-key\"\n    - 'sk-single' # why\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-single"));
        let y = "access:\n  api-keys:\n    - sk-bare # trailing\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-bare"));
    }

    #[test]
    fn nested_deeper_than_access_children_is_none() {
        let y = "access:\n  providers:\n    api-keys:\n      - \"sk-x\"\n";
        assert_eq!(find_cpa_key(y), None);
    }

    #[test]
    fn sibling_key_ends_the_list_and_a_later_header_counts() {
        let y = "access:\n  api-keys:\n    - nope\n  other:\n    - sk-wrong\n  api-keys:\n    - sk-second\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-second"));
        let y = "access:\n  api-keys:\n    - nope\n  other: 1\n    - sk-wrong\n";
        assert_eq!(find_cpa_key(y), None);
    }

    #[test]
    fn hash_inside_a_value_is_kept() {
        let y = "access:\n  api-keys:\n    - sk-abc#def\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-abc#def"));
        let y = "access:\n  api-keys:\n    - sk-abc #def\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-abc"));
    }

    #[test]
    fn items_at_the_keys_own_indent() {
        let y = "access:\n  api-keys:\n  - \"sk-a\"\n  - sk-b\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-a"));
        let y = "access:\n  api-keys:\n  - nope\n  other: 1\n  - sk-wrong\n";
        assert_eq!(find_cpa_key(y), None);
    }

    #[test]
    fn leading_comment_does_not_set_the_indent() {
        let y = "access:\n# c\n      # c\n  api-keys:\n    - sk-a\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-a"));
    }

    #[test]
    fn tab_indented() {
        let y = "access:\n\tapi-keys:\n\t\t- sk-t\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-t"));
        let y = "access:\n\tapi-keys:\n\t- sk-t\n";
        assert_eq!(find_cpa_key(y).as_deref(), Some("sk-t"));
    }

    #[test]
    fn missing_is_none() {
        assert_eq!(find_cpa_key("port: 1\n"), None);
        assert_eq!(find_cpa_key("access:\n  api-keys:\n    - \"nope\"\n"), None);
    }
}
