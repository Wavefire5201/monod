//! `monoctl` entry point.

use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::Duration;

use mono::config::Paths;
use mono::protocol::{ClientMsg, ServerMsg, StatusInfo, decode_server, encode_client};

const TIMEOUT: Duration = Duration::from_secs(2);

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some("--version") => {
            println!("monoctl {}", mono::VERSION);
            ExitCode::SUCCESS
        }
        Some("status") => status(),
        Some("announce") => announce(std::env::args().skip(2).collect()),
        _ => {
            eprintln!("usage: monoctl status | announce [--notify TITLE] TEXT | --version");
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
/// critical desktop notification is shown first (so a timer still shows when monod is down).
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
    if let Some(title) = title {
        let shown = std::process::Command::new("notify-send")
            .args(["-u", "critical", "-a", "mono", "--", &title, &text])
            .status();
        if !shown.is_ok_and(|s| s.success()) {
            eprintln!("monoctl: notify-send failed");
        }
    }
    match send_announce(&text) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("monoctl: {msg}");
            ExitCode::FAILURE
        }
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
    println!("rss_mb: {}", s.rss_mb);
    println!("uptime_s: {}", s.uptime_s);
    for (name, n) in &s.served {
        println!("served.{name}: {n}");
    }
}
