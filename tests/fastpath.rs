//! Fast-path cases from `tests/data/fastpath.toml`: matches, near misses, timing, and that
//! every tool case is accepted by the real tool.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use mono::config::{Clock, Config, Paths};
use mono::fastpath::{FastCall, parse_with};
use mono::memory::Memory;
use mono::tools::{AppIndex, Apps, FakeRunner, Features, Registry, ToolCtx, ToolError};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct File {
    case: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    expect: Expect,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Expect {
    Agent(String),
    Tool { tool: String, args: Value },
    Answer { answer: String },
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn apps_dirs() -> Vec<PathBuf> {
    vec![data().join("applications")]
}

fn cases() -> Vec<Case> {
    let text = std::fs::read_to_string(data().join("fastpath.toml")).unwrap();
    let file: File = toml::from_str(&text).unwrap();
    for c in &file.case {
        if let Expect::Agent(s) = &c.expect {
            assert_eq!(s, "agent", "{}", c.text);
        }
    }
    file.case
}

fn clock() -> jiff::Zoned {
    "2026-12-10T15:04:00[UTC]".parse().unwrap()
}

/// The data file's answers are in 12-hour time.
fn run(text: &str, index: &AppIndex) -> Option<FastCall> {
    parse_with(text, index, Clock::H12, clock)
}

#[test]
fn time_answer_follows_the_clock() {
    let index = AppIndex::default();
    let at = |hm: &str, c: Clock| {
        let now: jiff::Zoned = format!("2026-12-10T{hm}:00-06:00[America/Chicago]")
            .parse()
            .unwrap();
        match parse_with("what time is it", &index, c, || now) {
            Some(FastCall::Answer(a)) => a,
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(at("15:15", Clock::H12), "It's 3:15 PM.");
    assert_eq!(at("15:15", Clock::H24), "It's 15:15.");
    assert_eq!(at("09:05", Clock::H12), "It's 9:05 AM.");
    assert_eq!(at("09:05", Clock::H24), "It's 9:05.");
    assert_eq!(at("00:30", Clock::H12), "It's 12:30 AM.");
    assert_eq!(at("00:30", Clock::H24), "It's 0:30.");
}

#[test]
fn every_case_matches() {
    let index = AppIndex::load(&apps_dirs(), None);
    let cases = cases();
    assert!(cases.len() >= 100, "{} cases", cases.len());
    let near = cases
        .iter()
        .filter(|c| matches!(c.expect, Expect::Agent(_)))
        .count();
    assert!(near >= 40, "{near} near misses");
    let mut bad = Vec::new();
    for c in &cases {
        let got = run(&c.text, &index);
        let ok = match (&c.expect, &got) {
            (Expect::Agent(_), None) => true,
            (Expect::Tool { tool, args }, Some(FastCall::Tool { tool: t, args: a })) => {
                tool == t && args == a
            }
            (Expect::Answer { answer }, Some(FastCall::Answer(a))) => answer == a,
            _ => false,
        };
        if !ok {
            let want = match &c.expect {
                Expect::Agent(_) => "agent".to_owned(),
                Expect::Tool { tool, args } => format!("{tool} {args}"),
                Expect::Answer { answer } => format!("answer {answer}"),
            };
            bad.push(format!("{:?}: want {want}, got {got:?}", c.text));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} mismatches:\n{}",
        bad.len(),
        cases.len(),
        bad.join("\n")
    );
}

#[test]
fn fast_under_5ms() {
    let index = AppIndex::load(&apps_dirs(), None);
    let cases = cases();
    // Warm up, then average over many passes so one scheduler hiccup cannot fail the run.
    for c in &cases {
        let _ = run(&c.text, &index);
    }
    let passes = 20;
    let t0 = Instant::now();
    for _ in 0..passes {
        for c in &cases {
            std::hint::black_box(run(std::hint::black_box(&c.text), &index));
        }
    }
    let avg = t0.elapsed() / u32::try_from(passes * cases.len()).unwrap();
    eprintln!("fast path: {avg:?} per case");
    assert!(avg.as_millis() < 5, "average {avg:?} per case");
}

#[tokio::test]
async fn tool_cases_validate_in_the_real_tools() {
    let registry = Registry::v1_with(
        Apps::new(apps_dirs(), None),
        Rc::new(Memory::in_memory()),
        Features::default(),
    );
    let paths = Paths {
        config: "/c".into(),
        state: "/s".into(),
        cache: "/k".into(),
        runtime: "/r".into(),
    };
    let ctx = ToolCtx::new(
        Rc::new(FakeRunner::new()),
        Rc::new(Config::default()),
        Rc::new(paths),
    )
    .unwrap();
    let mut n = 0;
    for c in cases() {
        let Expect::Tool { tool, args } = c.expect else {
            continue;
        };
        let t = registry.get(&tool).unwrap();
        let action = args["action"].as_str().unwrap();
        assert!(mono::safety::fast_allowed(t.tier(action)), "{}", c.text);
        let r = t.call(args, &ctx).await;
        assert!(
            !matches!(r, Err(ToolError::BadArgs(_))),
            "{}: {r:?}",
            c.text
        );
        n += 1;
    }
    assert!(n >= 60, "{n} tool cases");
}

#[test]
fn odd_input_escalates_without_panicking() {
    let index = AppIndex::load(&apps_dirs(), None);
    let long = "volume ".repeat(5000);
    for t in [
        "",
        "   ",
        "%",
        "please",
        "mono",
        "hey mono please",
        "volume 99999999999999",
        "set a timer for 99999999999 minutes",
        "ünïcödé ✓ 🎵",
        "open ✓",
        &long,
    ] {
        assert_eq!(run(t, &index), None, "{t:?}");
    }
}

#[test]
fn app_verbs_need_the_index() {
    use mono::fastpath::wants_apps;
    assert!(wants_apps("open firefox") && wants_apps("Please launch the thing"));
    assert!(!wants_apps("volume 30") && !wants_apps("set a timer for 5 minutes"));
    // Without an index, an app request escalates.
    assert_eq!(run("open firefox", &AppIndex::default()), None);
}

#[test]
fn go_to_a_site_needs_no_app_index() {
    use mono::fastpath::wants_apps;
    let want = |u: &str| {
        Some(FastCall::Tool {
            tool: "browser",
            args: serde_json::json!({"action": "open", "url": u}),
        })
    };
    let none = AppIndex::default();
    assert_eq!(run("go to example.com", &none), want("https://example.com"));
    assert_eq!(run("open github.com", &none), want("https://github.com"));
    assert!(wants_apps("open firefox") && wants_apps("open notes.txt"));
    // An app name with no dot still wins for "open".
    let index = AppIndex::load(&apps_dirs(), None);
    assert!(matches!(
        run("open firefox", &index),
        Some(FastCall::Tool { tool: "apps", .. })
    ));
}

#[test]
fn an_app_named_like_a_site_wins() {
    let dir = tempfile::tempdir().unwrap();
    for (file, name) in [("drawio.desktop", "draw.io"), ("nodejs.desktop", "node.js")] {
        std::fs::write(
            dir.path().join(file),
            format!("[Desktop Entry]\nType=Application\nName={name}\nExec=true\n"),
        )
        .unwrap();
    }
    let index = AppIndex::load(&[dir.path().to_path_buf()], None);
    for (text, name) in [("open draw.io", "draw.io"), ("open node.js", "node.js")] {
        match run(text, &index) {
            Some(FastCall::Tool { tool: "apps", args }) => assert_eq!(args["name"], name),
            other => panic!("{text}: {other:?}"),
        }
    }
    // Without a matching app the same shape is a site (".io" is allowed, ".js" is not).
    assert!(matches!(
        run("open github.io", &index),
        Some(FastCall::Tool {
            tool: "browser",
            ..
        })
    ));
    assert_eq!(run("open other.js", &index), None);
    // The index must load for a site-shaped request so an app can win.
    assert!(mono::fastpath::wants_apps("open draw.io"));
}
