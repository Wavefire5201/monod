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
        _ => {
            eprintln!("usage: monoctl status | --version");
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

fn fetch_status() -> Result<StatusInfo, String> {
    let paths = Paths::from_env().map_err(|e| e.to_string())?;
    let sock = paths.runtime.join("mono.sock");
    let mut stream = UnixStream::connect(&sock).map_err(|e| match e.kind() {
        ErrorKind::NotFound | ErrorKind::ConnectionRefused => "monod isn't running".to_string(),
        _ => format!("connecting to {}: {e}", sock.display()),
    })?;
    let io = |e: std::io::Error| format!("talking to monod: {e}");
    stream.set_read_timeout(Some(TIMEOUT)).map_err(io)?;
    stream.set_write_timeout(Some(TIMEOUT)).map_err(io)?;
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
