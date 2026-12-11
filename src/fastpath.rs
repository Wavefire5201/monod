//! Fast path (spec §9): deterministic parser for common, unambiguous commands.
//!
//! The whole utterance must match after normalisation (lowercase, punctuation dropped, polite
//! filler trimmed); anything extra or unclear returns `None` and the agent loop takes it.

use serde_json::{Value, json};

use crate::config::Clock;
use crate::safety::web_url;
use crate::tools::AppIndex;

/// What a fast-path match asks for.
#[derive(Debug, Clone, PartialEq)]
pub enum FastCall {
    /// Run `tool` with `args`; the tool's template is the spoken reply.
    Tool {
        /// Tool name.
        tool: &'static str,
        /// Flat arguments exactly as the tool takes them.
        args: Value,
    },
    /// Speak this directly.
    Answer(String),
}

/// Words that may open an utterance, longest first.
const LEAD: &[&[&str]] = &[
    &["hey", "mono"],
    &["okay", "mono"],
    &["ok", "mono"],
    &["can", "you"],
    &["could", "you"],
    &["would", "you"],
    &["will", "you"],
    &["please"],
    &["mono"],
];
/// Words that may close an utterance.
const TRAIL: &[&[&str]] = &[&["thank", "you"], &["thanks"], &["please"], &["mono"]];
/// Verbs that open an app.
const OPEN: &[&str] = &["open", "launch", "start"];
/// First words of a name that is never an app.
const NOT_APPS: &[&str] = &["timer", "volume", "alarm", "reminder", "meeting", "call"];
/// Longest app name, in words.
const NAME_WORDS: usize = 4;
/// Longest timer label, in words.
const LABEL_WORDS: usize = 3;
/// Timer ceiling, the tool's own.
const MAX_SECONDS: u32 = 86_400;
/// Longest spoken site, in characters.
const SITE_MAX: usize = 100;
/// Shortest and longest last label of a site (letters only).
const TLD_LEN: std::ops::RangeInclusive<usize> = 2..=24;
/// Last labels that name a file, not a site, though some are also real top-level domains.
const FILE_EXTENSIONS: &[&str] = &[
    "txt", "pdf", "png", "jpg", "jpeg", "gif", "svg", "webp", "zip", "tar", "gz", "doc", "docx",
    "xls", "xlsx", "ppt", "pptx", "mp3", "mp4", "mkv", "wav", "flac", "mov", "json", "csv", "xml",
    "log", "conf", "cfg", "toml", "yaml", "yml", "exe", "deb", "rpm", "iso", "sh", "py",
];
/// Words before "dot" that make it part of a sentence, not an address.
const NOT_HOSTS: &[&str] = &["the", "my", "a", "an", "this"];

/// Parses `text`; `None` means the agent loop handles it. Times are spoken in 24-hour style.
#[must_use]
pub fn parse(text: &str, apps: &AppIndex) -> Option<FastCall> {
    parse_with(text, apps, Clock::default(), jiff::Zoned::now)
}

/// Like [`parse`], with the clock style and the clock used for time questions.
#[must_use]
pub fn parse_with(
    text: &str,
    apps: &AppIndex,
    style: Clock,
    now: impl FnOnce() -> jiff::Zoned,
) -> Option<FastCall> {
    let norm = normalise(text);
    let all: Vec<&str> = norm.split_whitespace().collect();
    let words = trim_filler(&all);
    if words.is_empty() {
        return None;
    }
    // Determiners that never change the meaning of a media, volume or time command.
    let core: Vec<&str> = words
        .iter()
        .copied()
        .filter(|w| !matches!(*w, "the" | "my" | "this"))
        .collect();
    let core = Cur(&core);
    if let Some(c) = volume(core).or_else(|| media(Cur(words))) {
        return Some(c);
    }
    if let Some(c) = system(core) {
        return Some(c);
    }
    if is_time(Cur(words)) {
        return Some(FastCall::Answer(spoken_time(&now(), style)));
    }
    if let Some(c) = timer(Cur(words)) {
        return Some(c);
    }
    if let Some(host) = site(text) {
        return Some(tool(
            "browser",
            json!({"action": "open", "url": format!("https://{host}")}),
        ));
    }
    let name = app_name(words)?;
    let app = apps.confident(&name)?;
    Some(tool("apps", json!({"action": "launch", "name": app.name})))
}

/// Whether `text` is an open/launch/start request, so the caller loads the app index.
#[must_use]
pub fn wants_apps(text: &str) -> bool {
    let norm = normalise(text);
    let all: Vec<&str> = norm.split_whitespace().collect();
    app_name(trim_filler(&all)).is_some() && site(text).is_none()
}

/// The host of "go to <site>" or "open <site>": a dotted name ("example.com", or spoken
/// "example dot com") with a top-level label of letters that is not a file extension. Words
/// like "bed", "settings" or "the door" have no dot, so they never match.
fn site(text: &str) -> Option<String> {
    let flat: String = text
        .chars()
        .filter(|c| !matches!(c, '\'' | '\u{2019}'))
        .map(|c| match c {
            '.' | '-' => c,
            c if c.is_alphanumeric() => c.to_lowercase().next().unwrap_or(c),
            _ => ' ',
        })
        .collect();
    let mut spoken: Vec<String> = Vec::new();
    let mut parts = flat
        .split_whitespace()
        .map(|w| w.trim_matches(['.', '-']))
        .filter(|w| !w.is_empty())
        .peekable();
    while let Some(w) = parts.next() {
        let joins = |prev: Option<&String>| {
            w == "dot" && prev.is_some_and(|p| !NOT_HOSTS.contains(&p.as_str()))
        };
        if joins(spoken.last())
            && let Some(next) = parts.next_if(|n| *n != "dot")
            && let Some(prev) = spoken.last_mut()
        {
            prev.push('.');
            prev.push_str(next);
        } else {
            spoken.push(w.to_owned());
        }
    }
    let words: Vec<&str> = spoken.iter().map(String::as_str).collect();
    let mut c = Cur(trim_filler(&words));
    (c.eat_seq(&["go", "to"]) || c.eat("open")).then_some(())?;
    let [host] = c.0 else {
        return None;
    };
    is_site(host).then(|| (*host).to_owned())
}

/// Whether `host` is a dotted name a browser can go to.
fn is_site(host: &str) -> bool {
    let labels: Vec<&str> = host.split('.').collect();
    let Some(last) = labels.last() else {
        return false;
    };
    host.len() <= SITE_MAX
        && labels.len() >= 2
        && labels.iter().all(|l| {
            !l.is_empty()
                && !l.starts_with('-')
                && !l.ends_with('-')
                && l.chars().all(|c| c.is_alphanumeric() || c == '-')
        })
        && TLD_LEN.contains(&last.len())
        && last.chars().all(|c| c.is_ascii_alphabetic())
        && !FILE_EXTENSIONS.contains(last)
        && web_url(&format!("https://{host}")).is_ok()
}

fn tool(tool: &'static str, args: Value) -> FastCall {
    FastCall::Tool { tool, args }
}

/// Lowercase words; apostrophes vanish, `%` becomes "percent", everything else splits.
fn normalise(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        match c {
            '\'' | '\u{2019}' => {}
            '%' => out.push_str(" percent "),
            c if c.is_alphanumeric() => out.extend(c.to_lowercase()),
            _ => out.push(' '),
        }
    }
    out
}

/// Strips polite filler from both ends.
fn trim_filler<'a, 'b>(mut w: &'b [&'a str]) -> &'b [&'a str] {
    loop {
        let before = w.len();
        for p in LEAD {
            if w.len() > p.len() && w.starts_with(p) {
                w = &w[p.len()..];
            }
        }
        for p in TRAIL {
            if w.len() > p.len() && w.ends_with(p) {
                w = &w[..w.len() - p.len()];
            }
        }
        if w.len() == before {
            return w;
        }
    }
}

/// A cursor over words.
#[derive(Clone, Copy)]
struct Cur<'a>(&'a [&'a str]);

impl<'a> Cur<'a> {
    fn done(self) -> bool {
        self.0.is_empty()
    }

    fn eat(&mut self, w: &str) -> bool {
        self.eat_any(&[w]).is_some()
    }

    fn eat_any(&mut self, ws: &[&str]) -> Option<&'a str> {
        let first = *self.0.first()?;
        ws.contains(&first).then(|| {
            self.0 = &self.0[1..];
            first
        })
    }

    fn eat_seq(&mut self, ws: &[&str]) -> bool {
        let ok = self.0.starts_with(ws);
        if ok {
            self.0 = &self.0[ws.len()..];
        }
        ok
    }

    /// `rest` must be exactly one of `ws`, or empty when `ws` is.
    fn only(mut self, ws: &[&str]) -> bool {
        self.eat_any(ws);
        self.done()
    }

    /// Digits (up to six) or number words from zero to one hundred.
    fn number(&mut self) -> Option<u32> {
        let w = *self.0.first()?;
        if w.bytes().all(|b| b.is_ascii_digit()) && w.len() <= 6 {
            self.0 = &self.0[1..];
            return w.parse().ok();
        }
        let mut v = word_value(w)?;
        let mut used = 1;
        if v >= 20 {
            if let Some(u) = self
                .0
                .get(1)
                .and_then(|n| word_value(n))
                .filter(|u| (1..10).contains(u))
            {
                v += u;
                used = 2;
            }
        } else if v == 1 && self.0.get(1) == Some(&"hundred") {
            v = 100;
            used = 2;
        }
        self.0 = &self.0[used..];
        Some(v)
    }
}

fn word_value(w: &str) -> Option<u32> {
    const UNITS: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 8] = [
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    let small = |p: usize| u32::try_from(p).ok();
    UNITS
        .iter()
        .position(|u| *u == w)
        .and_then(small)
        .or_else(|| {
            TENS.iter()
                .position(|t| *t == w)
                .and_then(small)
                .map(|i| (i + 2) * 10)
        })
}

fn volume_op(op: &str, step: Option<u32>) -> FastCall {
    let mut a = json!({"action": "volume", "op": op});
    if let Some(n) = step {
        a["step"] = json!(n);
    }
    tool("media", a)
}

fn relative(up: bool, step: Option<u32>) -> FastCall {
    volume_op(if up { "up" } else { "down" }, step)
}

const UP_WORDS: &[&str] = &["up", "louder", "higher"];
const DOWN_WORDS: &[&str] = &["down", "quieter", "softer", "lower"];

fn direction(w: &str) -> Option<bool> {
    if UP_WORDS.contains(&w) {
        Some(true)
    } else {
        DOWN_WORDS.contains(&w).then_some(false)
    }
}

fn volume(core: Cur) -> Option<FastCall> {
    for (word, op) in [("mute", "mute"), ("unmute", "unmute")] {
        let mut c = core;
        if c.eat(word) && c.only(&["it", "sound", "audio", "volume", "speakers"]) {
            return Some(volume_op(op, None));
        }
    }
    // "[set] volume [to] 30 [percent]".
    let mut c = core;
    c.eat_any(&["set", "change", "make", "turn", "put", "adjust"]);
    if c.eat("volume") {
        c.eat_any(&["to", "at"]);
        if let Some(level) = c.number() {
            c.eat("percent");
            return (c.done() && level <= 100).then(|| {
                tool(
                    "media",
                    json!({"action": "volume", "op": "set", "level": level}),
                )
            });
        }
    }
    // "louder", "a bit quieter", "a lot louder", "make it louder", "turn it up".
    let mut c = core;
    let with_it = c.eat_any(&["make", "turn"]).is_some() && c.eat("it");
    let step = if c.eat_seq(&["a", "lot"]) || c.eat("much") {
        Some(15)
    } else {
        // "a bit" and "a little" are the default step.
        let _ = c.eat_seq(&["a", "bit"]) || c.eat_seq(&["a", "little"]) || c.eat("slightly");
        None
    };
    if let [w] = c.0
        && let Some(up) = direction(w)
        && (with_it || !matches!(*w, "up" | "down" | "lower" | "higher"))
    {
        return Some(relative(up, step));
    }
    // "volume up [by 10]", "turn the volume down", "turn up the volume".
    let mut c = core;
    c.eat_any(&["turn", "bring", "put", "adjust", "make"]);
    let before = c.eat_any(&["up", "down"]);
    if c.eat("volume") {
        let after = c.eat_any(&[
            "up", "down", "louder", "quieter", "softer", "lower", "higher",
        ]);
        let up = direction(before.xor(after)?)?;
        return rest_step(c).map(|st| relative(up, st)).ok();
    }
    // "raise the volume [by 10]".
    let mut c = core;
    let verb = c.eat_any(&["raise", "increase", "lower", "decrease", "reduce"])?;
    c.eat("volume").then_some(())?;
    rest_step(c)
        .map(|st| relative(matches!(verb, "raise" | "increase"), st))
        .ok()
}

/// Optional `by N [percent]` to the end; `Err` means something else follows.
fn rest_step(mut c: Cur) -> Result<Option<u32>, ()> {
    if c.done() {
        return Ok(None);
    }
    if !c.eat("by") {
        return Err(());
    }
    let n = c.number().ok_or(())?;
    c.eat("percent");
    if c.done() && (1..=50).contains(&n) {
        Ok(Some(n))
    } else {
        Err(())
    }
}

fn control(command: &str) -> FastCall {
    tool("media", json!({"action": "control", "command": command}))
}

fn media(core: Cur) -> Option<FastCall> {
    const OBJ: &[&str] = &["it", "music", "song", "track", "playback"];
    let mut back = core;
    if back.eat_seq(&["go", "back"]) {
        return (back.eat_any(&["a", "one"]).is_some() && back.only(&["song", "track"]))
            .then(|| control("previous"));
    }
    let mut c = core;
    let verb = c.eat_any(&[
        "pause", "play", "resume", "unpause", "next", "skip", "previous",
    ])?;
    // "pause the music": an article only before a noun; "play this" names something.
    if verb != "play" && c.0.len() > 1 {
        c.eat_any(&["the", "this", "my"]);
    }
    match verb {
        "pause" if c.only(OBJ) => Some(control("pause")),
        // "play" alone only: "play <anything>" names something to play.
        "play" if c.done() => Some(control("play")),
        "resume" | "unpause" if c.only(&["music", "song", "track", "playback"]) => {
            Some(control("play"))
        }
        "next" | "skip" if c.only(&["song", "track"]) => Some(control("next")),
        "previous" if c.only(&["song", "track"]) => Some(control("previous")),
        _ => None,
    }
}

fn system_status(what: Option<&str>) -> FastCall {
    let mut a = json!({"action": "status"});
    if let Some(w) = what {
        a["what"] = json!(w);
    }
    tool("system", a)
}

/// Questions about disk space, memory, the GPU and "system status".
fn system(core: Cur) -> Option<FastCall> {
    const FREE: &[&str] = &["left", "free", "available", "remaining", "spare"];
    const ASK: &[&[&str]] = &[
        &["whats"],
        &["what", "is"],
        &["show", "me"],
        &["show"],
        &["give", "me"],
        &["tell", "me"],
    ];
    // "how much [free] [disk] space [do i have | is there | is] [left|free]".
    let mut c = core;
    if c.eat_seq(&["how", "much"]) {
        let pre = c.eat_any(FREE).is_some();
        let disk = c.eat_any(&["disk", "storage", "drive", "hard"]).is_some();
        c.eat("drive");
        if c.eat("space") || disk {
            let _ = c.eat_seq(&["do", "i", "have"]) || c.eat_seq(&["is", "there"]) || c.eat("is");
            if (c.eat_any(FREE).is_some() || pre) && c.done() {
                return Some(system_status(Some("disk")));
            }
            return None;
        }
        // "how much [free] ram|memory|vram am i using | is used | is free | do i have ...".
        let mut m = core;
        m.eat_seq(&["how", "much"]);
        let pre = m.eat_any(FREE).is_some();
        let gpu = m.eat("vram") || m.eat_seq(&["video", "memory"]) || m.eat_seq(&["gpu", "memory"]);
        if !gpu && m.eat_any(&["ram", "memory"]).is_none() {
            return None;
        }
        let said = m.eat_seq(&["am", "i", "using"])
            || m.eat_seq(&["is", "being", "used"])
            || m.eat_seq(&["is", "in", "use"])
            || m.eat_seq(&["is", "used"])
            || m.eat_seq(&["do", "i", "have"])
            || pre && m.eat_seq(&["is", "there"])
            || m.eat("is") && m.eat_any(FREE).is_some();
        if !said {
            return None;
        }
        m.eat_any(FREE);
        return m
            .done()
            .then(|| system_status(Some(if gpu { "gpu" } else { "ram" })));
    }
    // "how busy is the gpu".
    let mut c = core;
    if c.eat_seq(&["how", "busy", "is"]) && c.eat("gpu") && c.done() {
        return Some(system_status(Some("gpu")));
    }
    // "[whats | what is | show me] [the] gpu|ram|memory usage" and "system status".
    let mut c = core;
    let _ = ASK.iter().any(|p| c.eat_seq(p));
    if c.eat("system") {
        return (c.eat_any(&["status", "stats"]).is_some() && c.done())
            .then(|| system_status(None));
    }
    let what = if c.eat_any(&["gpu", "vram"]).is_some() {
        "gpu"
    } else if c.eat_any(&["ram", "memory"]).is_some() {
        "ram"
    } else {
        return None;
    };
    (c.eat_any(&["usage", "utilization", "load", "status"])
        .is_some()
        && c.done())
    .then(|| system_status(Some(what)))
}

fn is_time(core: Cur) -> bool {
    let mut c = core;
    let asks = c.eat_seq(&["what", "time", "is", "it"])
        || (c.eat("whats") || c.eat_seq(&["what", "is"]))
            && (c.eat_seq(&["the", "time"]) || c.eat_seq(&["the", "current", "time"]))
        || c.eat_seq(&["tell", "me", "the", "time"])
        || c.eat_seq(&["do", "you", "have", "the", "time"]);
    asks && (c.done() || c.only(&["now", "currently"]) || {
        let mut r = c;
        r.eat_seq(&["right", "now"]) && r.done()
    })
}

fn spoken_time(now: &jiff::Zoned, style: Clock) -> String {
    format!("It's {}.", now.strftime(style.time_format()))
}

/// Seconds in a spoken duration: "10 minutes", "an hour and a half", "2 hours 30 minutes".
fn duration(c: &mut Cur) -> Option<u32> {
    let mut total = 0u32;
    let mut last_rank = None;
    loop {
        let before = *c;
        c.eat("and");
        let Some((secs, rank)) = component(c) else {
            *c = before;
            break;
        };
        if last_rank.is_some_and(|r| r >= rank) {
            return None;
        }
        last_rank = Some(rank);
        total = total.checked_add(secs)?;
    }
    (1..=MAX_SECONDS).contains(&total).then_some(total)
}

/// One `quantity unit`, with its halves, as `(seconds, rank)`; rank orders hours before seconds.
fn component(c: &mut Cur) -> Option<(u32, u8)> {
    let unit = |w: &str| match w {
        "hour" | "hours" | "hr" | "hrs" => Some((3600, 0)),
        "minute" | "minutes" | "min" | "mins" => Some((60, 1)),
        "second" | "seconds" | "sec" | "secs" => Some((1, 2)),
        _ => None,
    };
    let half_of = |per: u32, rank: u8| (per.is_multiple_of(2) && rank < 2).then_some(per / 2);
    if c.eat("half") {
        c.eat_any(&["a", "an"]);
        let (per, rank) = unit(c.eat_any(&["hour", "minute"])?)?;
        return Some((half_of(per, rank)?, rank));
    }
    let qty = if let Some(n) = c.number() {
        n
    } else {
        c.eat_any(&["a", "an"])?;
        1
    };
    let mut half = c.eat_seq(&["and", "a", "half"]);
    let (per, rank) = unit(c.eat_any(&[
        "hour", "hours", "hr", "hrs", "minute", "minutes", "min", "mins", "second", "seconds",
        "sec", "secs",
    ])?)?;
    half |= c.eat_seq(&["and", "a", "half"]);
    let mut secs = qty.checked_mul(per)?;
    if half {
        secs += half_of(per, rank)?;
    }
    Some((secs, rank))
}

fn timer(words: Cur) -> Option<FastCall> {
    let mut c = words;
    c.eat_any(&["set", "start", "make", "create"]);
    // "[a] timer [for] <duration> [for <label>]".
    let mut a = c;
    a.eat_any(&["a", "an"]);
    if a.eat("timer") {
        a.eat_any(&["for", "of"]);
        let secs = duration(&mut a)?;
        return label(a).map(|l| set_timer(secs, l)).ok();
    }
    // "[a] <duration> timer [for <label>]": the article may belong to the duration.
    for skip_article in [true, false] {
        let mut b = c;
        if skip_article {
            b.eat_any(&["a", "an"]);
        }
        let Some(secs) = duration(&mut b) else {
            continue;
        };
        if b.eat("timer") {
            return label(b).map(|l| set_timer(secs, l)).ok();
        }
    }
    None
}

fn set_timer(seconds: u32, label: Option<String>) -> FastCall {
    let mut args = json!({"action": "set", "seconds": seconds});
    if let Some(l) = label {
        args["label"] = json!(l);
    }
    tool("timer", args)
}

/// An optional `for|called <label>` to the end: up to three plain words. `Err` means the
/// rest is not a label.
fn label(mut c: Cur) -> Result<Option<String>, ()> {
    if c.done() {
        return Ok(None);
    }
    c.eat_any(&["for", "called", "named", "labeled", "labelled"])
        .ok_or(())?;
    c.eat_any(&["the", "my", "a", "an"]);
    let w = c.0;
    let plain = |x: &&str| x.chars().all(|ch| ch.is_ascii_alphabetic());
    let junk = |x: &&str| {
        matches!(
            *x,
            "me" | "us"
                | "now"
                | "it"
                | "that"
                | "this"
                | "and"
                | "then"
                | "to"
                | "in"
                | "at"
                | "or"
                | "so"
                | "when"
                | "if"
                | "after"
                | "before"
        )
    };
    (!w.is_empty() && w.len() <= LABEL_WORDS && w.iter().all(plain) && !w.iter().any(junk))
        .then(|| Some(w.join(" ")))
        .ok_or(())
}

/// The app name in "open [up] [the] <name> [app]", if the shape fits.
fn app_name(words: &[&str]) -> Option<String> {
    let mut c = Cur(words);
    c.eat_any(OPEN)?;
    c.eat("up");
    c.eat_any(&["the", "my", "a", "an"]);
    let mut name = c.0;
    if let [rest @ .., "app" | "application" | "program"] = name {
        name = rest;
    }
    let first = name.first()?;
    (name.len() <= NAME_WORDS && !NOT_APPS.contains(first)).then(|| name.join(" "))
}
