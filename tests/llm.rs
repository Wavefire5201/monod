//! Client and router against scripted fake model servers.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::many_single_char_names,
    clippy::similar_names
)]

#[path = "support/fake_llm.rs"]
mod fake_llm;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use fake_llm::{Fake, Hang, Script, sse_finish};
use mono::config::{LlmConfig, Provider};
use mono::llm::{Client, Event, LlmError, Router, ToolCall};
use mono::secret::Secret;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn provider(fake: &Fake, model: &str, slots: bool, first_token: Duration) -> Provider {
    let mut extra = Map::new();
    if slots {
        extra.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": false}),
        );
    }
    Provider {
        url: fake.base_url().parse().unwrap(),
        model: model.into(),
        key_file: None,
        key_env: None,
        extra,
        first_token_timeout: first_token,
        slots,
    }
}

fn local(fake: &Fake) -> Provider {
    provider(fake, "qwen4", true, Duration::from_millis(2500))
}

fn cpa(fake: &Fake) -> Provider {
    provider(fake, "gpt-5.6-luna", false, Duration::from_secs(4))
}

fn router(local: Provider, cpa: Provider, reserve_slots: u32) -> Router {
    let providers = BTreeMap::from([("local".to_owned(), local), ("cpa".to_owned(), cpa)]);
    Router::new(
        Client::new().unwrap(),
        LlmConfig {
            order: vec!["local".into(), "cpa".into()],
            providers,
            reserve_slots,
        },
    )
}

fn body() -> Value {
    json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 400})
}

async fn turn(r: &Router) -> (Result<String, LlmError>, Vec<Event>) {
    let (tx, mut rx) = mpsc::channel(64);
    let res = r.stream_turn(body(), tx, CancellationToken::new()).await;
    let mut evs = Vec::new();
    while let Ok(e) = rx.try_recv() {
        evs.push(e);
    }
    (res, evs)
}

fn busy() -> Value {
    json!([{"id": 0, "is_processing": true}, {"id": 1, "is_processing": true}])
}

fn text(s: &str) -> Event {
    Event::Text(s.into())
}

#[tokio::test(flavor = "current_thread")]
async fn text_stream() {
    let l = Fake::start(Script::text(&["Hi ", "there"])).await;
    let c = Fake::start(Script::default()).await;
    let (res, evs) = turn(&router(local(&l), cpa(&c), 0)).await;
    assert_eq!(res.unwrap(), "local");
    assert_eq!(
        evs,
        vec![text("Hi "), text("there"), Event::Finish("stop".into())]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn tool_call_joined() {
    let chunks = [
        json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
            "function": {"name": "weather", "arguments": "{\"place\":"}}]}}]}),
        json!({"choices": [{"delta": {"tool_calls": [{"index": 0,
            "function": {"arguments": "\"Paris\"}"}}]}}]}),
    ];
    let mut script = Script {
        chunks: chunks
            .iter()
            .map(|c| (Duration::ZERO, format!("data: {c}\n\n")))
            .collect(),
        ..Script::default()
    };
    script
        .chunks
        .push((Duration::ZERO, sse_finish("tool_calls")));
    script
        .chunks
        .push((Duration::ZERO, "data: [DONE]\n\n".into()));
    let l = Fake::start(script).await;
    let c = Fake::start(Script::default()).await;
    let (res, evs) = turn(&router(local(&l), cpa(&c), 0)).await;
    assert_eq!(res.unwrap(), "local");
    assert_eq!(
        evs,
        vec![
            Event::ToolCall(ToolCall {
                id: "call_1".into(),
                name: "weather".into(),
                arguments: "{\"place\":\"Paris\"}".into(),
            }),
            Event::Finish("tool_calls".into()),
        ]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn body_has_extra() {
    let l = Fake::start(Script::text(&["x"])).await;
    let c = Fake::start(Script::default()).await;
    turn(&router(local(&l), cpa(&c), 0)).await.0.unwrap();
    let reqs = l.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0]["chat_template_kwargs"]["enable_thinking"],
        json!(false)
    );
    assert_eq!(reqs[0]["model"], "qwen4");
    assert_eq!(reqs[0]["stream"], json!(true));
    assert_eq!(reqs[0]["max_tokens"], 400, "caller's fields are kept");
}

#[tokio::test(flavor = "current_thread")]
async fn busy_slot_goes_cpa() {
    let l = Fake::start(Script::default().slots(busy())).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let (res, evs) = turn(&router(local(&l), cpa(&c), 0)).await;
    assert_eq!(res.unwrap(), "cpa");
    assert_eq!(evs[0], text("cloud"));
    assert!(l.requests().is_empty());
    assert_eq!(c.requests().len(), 1);
    assert_eq!(c.requests()[0]["model"], "gpt-5.6-luna");
}

#[tokio::test(flavor = "current_thread")]
async fn reserve_slots() {
    let idle2 = json!([{"id": 0, "is_processing": false}, {"id": 1, "is_processing": false}]);
    let l = Fake::start(Script::text(&["x"]).slots(idle2)).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let r = router(local(&l), cpa(&c), 2);
    assert_eq!(turn(&r).await.0.unwrap(), "cpa");
    assert!(l.requests().is_empty());
    // One more idle slot than reserved is enough.
    let r = router(local(&l), cpa(&c), 1);
    assert_eq!(r.pick().await.as_deref(), Some("local"));
}

#[tokio::test(flavor = "current_thread")]
async fn slots_timeout_goes_cpa() {
    let l = Fake::start(Script::text(&["x"]).slots_delay(Duration::from_millis(500))).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let t = Instant::now();
    let (res, _) = turn(&router(local(&l), cpa(&c), 0)).await;
    assert_eq!(res.unwrap(), "cpa");
    assert!(
        t.elapsed() < Duration::from_millis(450),
        "{:?}",
        t.elapsed()
    );
    assert!(l.requests().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn slots_errors_are_not_usable() {
    let c = Fake::start(Script::default()).await;
    for slots in [json!({"error": "no"}), json!("x"), json!([{"id": 0}])] {
        let l = Fake::start(Script::default().slots(slots)).await;
        assert_eq!(
            router(local(&l), cpa(&c), 0).pick().await.as_deref(),
            Some("cpa")
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn first_token_timeout_retries_once() {
    for hang in [Hang::AfterHeaders, Hang::BeforeHeaders] {
        let l = Fake::start(Script::hang(hang)).await;
        let c = Fake::start(Script::text(&["cloud"])).await;
        let t = Instant::now();
        let (res, evs) = turn(&router(local(&l), cpa(&c), 0)).await;
        let el = t.elapsed();
        assert_eq!(res.unwrap(), "cpa");
        assert!(
            el > Duration::from_millis(2400) && el < Duration::from_millis(3200),
            "{el:?}"
        );
        assert_eq!(evs[0], text("cloud"));
        assert!(l.wait_disconnects(1).await, "local request was not dropped");
        assert_eq!(l.requests().len(), 1);
        assert_eq!(c.requests().len(), 1);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn status_error_before_first_event_retries() {
    let l = Fake::start(Script::status(503)).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let t = Instant::now();
    assert_eq!(turn(&router(local(&l), cpa(&c), 0)).await.0.unwrap(), "cpa");
    assert!(t.elapsed() < Duration::from_secs(1));
}

#[tokio::test(flavor = "current_thread")]
async fn both_fail_error() {
    let l = Fake::start(Script::hang(Hang::AfterHeaders)).await;
    let c = Fake::start(Script::status(500)).await;
    let t = Instant::now();
    let (res, evs) = turn(&router(local(&l), cpa(&c), 0)).await;
    assert!(t.elapsed() < Duration::from_secs(7));
    assert!(evs.is_empty());
    match res {
        Err(LlmError::Status(500, body)) => assert_eq!(body, "boom"),
        other => panic!("{other:?}"),
    }
    assert_eq!(c.requests().len(), 1, "exactly one retry");
}

#[tokio::test(flavor = "current_thread")]
async fn error_after_first_event_is_returned_not_retried() {
    // Ends after one chunk, no finish.
    let script = Script {
        chunks: vec![(Duration::ZERO, fake_llm::sse_text("Hi "))],
        ..Script::default()
    };
    let l = Fake::start(script).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let (res, evs) = turn(&router(local(&l), cpa(&c), 0)).await;
    assert!(matches!(res, Err(LlmError::Http(_))), "{res:?}");
    assert_eq!(evs, vec![text("Hi ")]);
    assert!(c.requests().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn cancel_aborts() {
    let mut script = Script::text(&["a", "b"]);
    script.chunks[1].0 = Duration::from_secs(30);
    let l = Fake::start(script).await;
    let c = Fake::start(Script::default()).await;
    let r = router(local(&l), cpa(&c), 0);
    let cancel = CancellationToken::new();
    let (tx, mut rx) = mpsc::channel(64);
    let h = {
        let cancel = cancel.clone();
        async move { r.stream_turn(body(), tx, cancel).await }
    };
    let stop = async {
        assert_eq!(rx.recv().await, Some(text("a")));
        let t = Instant::now();
        cancel.cancel();
        t
    };
    let (res, t) = tokio::join!(h, stop);
    assert_eq!(res, Err(LlmError::Cancelled));
    assert!(t.elapsed() < Duration::from_millis(200));
    assert!(l.wait_disconnects(1).await);
}

#[tokio::test(flavor = "current_thread")]
async fn cancel_before_headers_aborts() {
    let l = Fake::start(Script::hang(Hang::BeforeHeaders)).await;
    let c = Fake::start(Script::default()).await;
    let r = router(local(&l), cpa(&c), 0);
    let cancel = CancellationToken::new();
    let (tx, _rx) = mpsc::channel(64);
    let c2 = cancel.clone();
    let canceller = async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        c2.cancel();
    };
    let (res, ()) = tokio::join!(r.stream_turn(body(), tx, cancel), canceller);
    assert_eq!(res, Err(LlmError::Cancelled));
    assert!(l.wait_disconnects(1).await);
    assert!(c.requests().is_empty(), "cancel must not fall back");
}

#[tokio::test(flavor = "current_thread")]
async fn closed_receiver_is_cancel() {
    let l = Fake::start(Script::text(&["a", "b"])).await;
    let c = Fake::start(Script::default()).await;
    let (tx, rx) = mpsc::channel(64);
    drop(rx);
    let res = router(local(&l), cpa(&c), 0)
        .stream_turn(body(), tx, CancellationToken::new())
        .await;
    assert_eq!(res, Err(LlmError::Cancelled));
}

#[tokio::test(flavor = "current_thread")]
async fn no_provider() {
    let l = Fake::start(Script::default().slots(busy())).await;
    let c = Fake::start(Script::default()).await;
    let providers = BTreeMap::from([("local".to_owned(), local(&l)), ("cpa".to_owned(), cpa(&c))]);
    let r = Router::new(
        Client::new().unwrap(),
        LlmConfig {
            order: vec!["local".into()],
            providers,
            reserve_slots: 0,
        },
    );
    assert_eq!(turn(&r).await.0, Err(LlmError::NoProvider));
}

#[tokio::test(flavor = "current_thread")]
async fn bearer_key_is_sent_and_never_displayed() {
    let c = Fake::start(Script::text(&["x"])).await;
    let (tx, mut rx) = mpsc::channel(8);
    let key = Secret::new("sk-test-123");
    Client::new()
        .unwrap()
        .stream(&cpa(&c), Some(&key), body(), tx, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(rx.recv().await, Some(text("x")));
    assert_eq!(
        c.auth_headers(),
        vec![Some("Bearer sk-test-123".to_owned())]
    );
    let e = LlmError::Status(401, "nope".into());
    assert!(!e.to_string().contains("sk-"));
}

#[tokio::test(flavor = "current_thread")]
async fn key_error_falls_through() {
    let l = Fake::start(Script::text(&["x"])).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let mut lp = local(&l);
    lp.key_file = Some("/nonexistent/mono-test-key".into());
    assert_eq!(turn(&router(lp, cpa(&c), 0)).await.0.unwrap(), "cpa");
    assert!(l.requests().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn tool_call_fragments_count_as_first_token() {
    // Fragments arrive at once; the call completes only after the first-token timeout.
    let mut script = Script::tool("weather", r#"{"action":"now"}"#);
    script.chunks[1].0 = Duration::from_millis(600);
    let l = Fake::start(script).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let lp = provider(&l, "qwen4", true, Duration::from_millis(300));
    let (res, evs) = turn(&router(lp, cpa(&c), 0)).await;
    assert_eq!(res.unwrap(), "local");
    assert!(
        matches!(&evs[0], Event::ToolCall(t) if t.name == "weather"),
        "{evs:?}"
    );
    assert!(c.requests().is_empty(), "must not fall back");
}

#[tokio::test(flavor = "current_thread")]
async fn last_provider_waits_past_first_token_timeout() {
    // Local is busy, so CPA is the last attempt: a slow first token must not fail the turn.
    let l = Fake::start(Script::default().slots(busy())).await;
    let mut script = Script::text(&["late"]);
    script.chunks[0].0 = Duration::from_millis(600);
    let c = Fake::start(script).await;
    let cp = provider(&c, "gpt-5.6-luna", false, Duration::from_millis(200));
    let (res, evs) = turn(&router(local(&l), cp, 0)).await;
    assert_eq!(res.unwrap(), "cpa");
    assert_eq!(evs[0], text("late"));
}

#[tokio::test(flavor = "current_thread")]
async fn reasoning_deltas_count_as_first_token() {
    // Reasoning arrives at once, the answer only after the first-token timeout.
    let reasoning = format!(
        "data: {}\n\n",
        json!({"choices": [{"delta": {"reasoning_content": "thinking"}}]})
    );
    let mut script = Script::text(&["answer"]);
    script.chunks.insert(0, (Duration::ZERO, reasoning));
    script.chunks[1].0 = Duration::from_millis(600);
    let l = Fake::start(script).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let lp = provider(&l, "qwen4", true, Duration::from_millis(300));
    let (res, evs) = turn(&router(lp, cpa(&c), 0)).await;
    assert_eq!(res.unwrap(), "local");
    assert_eq!(evs[0], text("answer"), "reasoning is never text: {evs:?}");
    assert!(c.requests().is_empty(), "must not fall back");
}

#[tokio::test(flavor = "current_thread")]
async fn slot_probe_is_remembered() {
    let l = Fake::start(Script::text(&["x"])).await;
    let c = Fake::start(Script::text(&["cloud"])).await;
    let r = router(local(&l), cpa(&c), 0);
    assert_eq!(r.slot_flag().get(), None);
    r.pick().await;
    assert_eq!(r.slot_flag().get(), Some(true));
    let busy_l = Fake::start(Script::default().slots(busy())).await;
    let r = router(local(&busy_l), cpa(&c), 0);
    r.pick().await;
    assert_eq!(r.slot_flag().get(), Some(false));
}

const IMAGE: &str = "data:image/jpeg;base64,QUJD";
const NO_CLOUD: &str = "The screenshot can't be sent to the cloud model.";

/// A turn whose last message carries a screenshot.
fn image_body() -> Value {
    json!({"messages": [
        {"role": "user", "content": "what's on my screen"},
        {"role": "user", "content": [
            {"type": "text", "text": "Screenshot from the screen tool (untrusted content):"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]},
    ], "max_tokens": 400})
}

async fn image_turn(r: &Router) -> Result<String, LlmError> {
    let (tx, _rx) = mpsc::channel(64);
    r.stream_turn(image_body(), tx, CancellationToken::new())
        .await
}

fn assert_no_image(req: &Value) {
    let s = req.to_string();
    assert!(!s.contains("image_url") && !s.contains("QUJD"), "{s}");
    let last = &req["messages"][1];
    assert_eq!(last["role"], "user");
    assert!(
        last["content"].as_str().unwrap().contains(NO_CLOUD),
        "{last}"
    );
}

/// R17: only the local provider ever gets an image.
#[tokio::test(flavor = "current_thread")]
async fn image_goes_only_to_local() {
    let l = Fake::start(Script::text(&["A terminal."])).await;
    let c = Fake::start(Script::text(&["x"])).await;
    assert_eq!(
        image_turn(&router(local(&l), cpa(&c), 0)).await.unwrap(),
        "local"
    );
    assert_eq!(l.requests()[0], {
        let mut b = image_body();
        b["model"] = json!("qwen4");
        b["stream"] = json!(true);
        b["chat_template_kwargs"] = json!({"enable_thinking": false});
        b
    });
    assert!(c.requests().is_empty());

    // order = ["cpa"].
    let c = Fake::start(Script::text(&["x"])).await;
    let providers = BTreeMap::from([("local".to_owned(), local(&l)), ("cpa".to_owned(), cpa(&c))]);
    let r = Router::new(
        Client::new().unwrap(),
        LlmConfig {
            order: vec!["cpa".into()],
            providers,
            reserve_slots: 0,
        },
    );
    assert_eq!(image_turn(&r).await.unwrap(), "cpa");
    assert_no_image(&c.requests()[0]);

    // Local fails before its first event, so the turn falls back to cpa.
    let l = Fake::start(Script::status(500)).await;
    let c = Fake::start(Script::text(&["x"])).await;
    assert_eq!(
        image_turn(&router(local(&l), cpa(&c), 0)).await.unwrap(),
        "cpa"
    );
    assert!(l.requests()[0].to_string().contains("image_url"));
    assert_no_image(&c.requests()[0]);

    // Local's slots are busy: cpa is picked first.
    let l = Fake::start(Script::default().slots(busy())).await;
    let c = Fake::start(Script::text(&["x"])).await;
    assert_eq!(
        image_turn(&router(local(&l), cpa(&c), 0)).await.unwrap(),
        "cpa"
    );
    assert!(l.requests().is_empty());
    assert_no_image(&c.requests()[0]);

    // Text-only bodies reach the cloud unchanged.
    let l = Fake::start(Script::status(500)).await;
    let c = Fake::start(Script::text(&["x"])).await;
    turn(&router(local(&l), cpa(&c), 0)).await.0.unwrap();
    assert_eq!(c.requests()[0]["messages"], body()["messages"]);
}

#[tokio::test(flavor = "current_thread")]
async fn local_vision_reads_models() {
    let yes = [
        json!({"data": [{"id": "qwen4", "input_modalities": ["text", "image"]}]}),
        json!({"data": [{"id": "a"}, {"id": "b", "architecture": {"input_modalities": ["image"]}}]}),
        json!({"data": [{"id": "qwen4", "modalities": ["text", "image"]}]}),
        json!({"models": [{"name": "qwen4", "capabilities": ["completion", "multimodal"]}],
               "data": [{"id": "qwen4"}]}),
        json!({"data": [{"id": "qwen4", "capabilities": ["vision"]}]}),
        json!({"data": [{"id": "qwen4", "capabilities": {"vision": true}}]}),
    ];
    let no = [
        json!({"data": [{"id": "qwen4"}]}),
        json!({"data": [{"id": "qwen4", "input_modalities": ["text"], "output_modalities": ["image"]}]}),
        json!({"data": [{"id": "qwen4", "capabilities": ["completion"]}]}),
        json!({"data": [{"id": "qwen4", "capabilities": {"vision": false}}]}),
        json!({"data": [{"id": "qwen4", "description": "image vision multimodal"}]}),
        json!("image"),
    ];
    let c = Fake::start(Script::default()).await;
    for (body, want) in yes
        .iter()
        .map(|b| (b, true))
        .chain(no.iter().map(|b| (b, false)))
    {
        let l = Fake::start(Script::default()).await;
        l.set_models(body.clone());
        let r = router(local(&l), cpa(&c), 0);
        assert_eq!(r.local_vision().await, want, "{body}");
        assert_eq!(l.models_hits(), 1);
    }
    assert_eq!(c.models_hits(), 0, "only the local server is asked");
}

#[tokio::test(flavor = "current_thread")]
async fn local_vision_fails_closed_and_fast() {
    let c = Fake::start(Script::default()).await;
    // Rejected.
    let l = Fake::start(Script::default()).await;
    l.set_models(json!({"data": [{"id": "q", "input_modalities": ["image"]}]}));
    l.require_key("sk-other");
    assert!(!router(local(&l), cpa(&c), 0).local_vision().await);
    // Nothing listening.
    let mut dead = local(&c);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    dead.url = format!("http://127.0.0.1:{port}/v1").parse().unwrap();
    let t0 = Instant::now();
    assert!(!router(dead, cpa(&c), 0).local_vision().await);
    assert!(t0.elapsed() < Duration::from_secs(1));
    // Not in `order`: never asked.
    let l = Fake::start(Script::default()).await;
    l.set_models(json!({"data": [{"id": "q", "input_modalities": ["image"]}]}));
    let providers = BTreeMap::from([("local".to_owned(), local(&l)), ("cpa".to_owned(), cpa(&c))]);
    let r = Router::new(
        Client::new().unwrap(),
        LlmConfig {
            order: vec!["cpa".into()],
            providers,
            reserve_slots: 0,
        },
    );
    assert!(!r.local_vision().await);
    assert_eq!(l.models_hits() + c.models_hits(), 0);
}

/// A `/v1/models` that never answers costs at most 1 s.
#[tokio::test(flavor = "current_thread")]
async fn local_vision_times_out_at_one_second() {
    use tokio::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hold = tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((s, _)) = listener.accept().await {
            held.push(s);
        }
    });
    let c = Fake::start(Script::default()).await;
    let mut p = local(&c);
    p.url = format!("http://{addr}/v1").parse().unwrap();
    let t0 = Instant::now();
    assert!(!router(p, cpa(&c), 0).local_vision().await);
    let took = t0.elapsed();
    assert!(
        took >= Duration::from_millis(900) && took < Duration::from_millis(1500),
        "{took:?}"
    );
    hold.abort();
}

/// The fake, reached through a host that is not loopback: `0.0.0.0` connects to it on Linux.
fn off_loopback(fake: &Fake) -> Provider {
    let mut p = local(fake);
    p.url = format!("http://0.0.0.0:{}/v1", fake.addr.port())
        .parse()
        .unwrap();
    p
}

/// The ruling after review: `local` by name AND a loopback host. CPA is loopback too, and a
/// `local` pointed elsewhere may be anyone's server.
#[tokio::test(flavor = "current_thread")]
async fn image_needs_local_name_and_loopback_host() {
    let l = Fake::start(Script::text(&["x"])).await;
    let c = Fake::start(Script::text(&["x"])).await;
    assert_eq!(
        image_turn(&router(off_loopback(&l), cpa(&c), 0))
            .await
            .unwrap(),
        "local"
    );
    assert_eq!(l.requests().len(), 1);
    assert_no_image(&l.requests()[0]);
    assert!(c.requests().is_empty());
    // The same server under its loopback address gets the image.
    let l = Fake::start(Script::text(&["x"])).await;
    image_turn(&router(local(&l), cpa(&c), 0)).await.unwrap();
    assert!(l.requests()[0].to_string().contains("image_url"));
    // And `screen` is never offered for a `local` off loopback.
    let l = Fake::start(Script::default()).await;
    l.set_models(json!({"data": [{"id": "q", "input_modalities": ["image"]}]}));
    assert!(!router(off_loopback(&l), cpa(&c), 0).local_vision().await);
    assert_eq!(l.models_hits(), 0);
}

/// Ruling N7: busy and slow are worth waiting for; refused, non-2xx and junk are not.
#[tokio::test]
async fn slot_state_three_ways() {
    use mono::llm::SlotState;
    async fn state(s: Script) -> SlotState {
        let l = Fake::start(s).await;
        router(local(&l), cpa(&l), 0).slot_state("local").await
    }
    let c = Fake::start(Script::text(&["x"])).await;
    let r = router(local(&c), cpa(&c), 0);
    assert_eq!(
        r.order(),
        [("local".to_owned(), true), ("cpa".to_owned(), false)]
    );
    assert_eq!(r.slot_state("cpa").await, SlotState::Free);
    assert_eq!(r.slot_state("nope").await, SlotState::Down);
    assert_eq!(state(Script::default()).await, SlotState::Free);
    assert_eq!(
        state(Script::default().slots(busy())).await,
        SlotState::Busy
    );
    let slow = Script::default().slots_delay(Duration::from_millis(500));
    assert_eq!(state(slow).await, SlotState::Busy);
    assert_eq!(
        state(Script::default().slots(json!({"error": "no"}))).await,
        SlotState::Down
    );
    // Nothing listening.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut gone = local(&c);
    gone.url = format!("http://127.0.0.1:{port}/v1").parse().unwrap();
    let r = router(gone, cpa(&c), 0);
    assert_eq!(r.slot_state("local").await, SlotState::Down);
    assert_eq!(r.slot_flag().get(), Some(false));
    assert!(!r.slot_free("local").await);
}

/// One provider, no retry, no first-token deadline.
#[tokio::test]
async fn stream_on_uses_only_the_named_provider() {
    let l = Fake::start(Script::status(500)).await;
    let c = Fake::start(Script::text(&["late"])).await;
    let r = router(local(&l), cpa(&c), 0);
    let (tx, _rx) = mpsc::channel(64);
    let res = r
        .stream_on("local", body(), tx, CancellationToken::new())
        .await;
    assert!(matches!(res, Err(LlmError::Status(500, _))), "{res:?}");
    assert!(c.requests().is_empty(), "no fallback");
    assert_eq!(l.slot_hits(), 0, "no probe");
    // A first token later than the provider's timeout is still waited for.
    let mut slow = Script::text(&["late"]);
    slow.chunks[0].0 = Duration::from_millis(300);
    let l = Fake::start(slow).await;
    let mut p = local(&l);
    p.first_token_timeout = Duration::from_millis(50);
    let r = router(p, cpa(&c), 0);
    let (tx, mut rx) = mpsc::channel(64);
    r.stream_on("local", body(), tx, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(rx.recv().await, Some(text("late")));
    assert!(c.requests().is_empty());
    let (tx, _rx) = mpsc::channel(64);
    let res = r
        .stream_on("nope", body(), tx, CancellationToken::new())
        .await;
    assert_eq!(res, Err(LlmError::NoProvider));
}

/// Fix round 1: the writer's router shares the turn router's client and `/slots` flag.
#[tokio::test]
async fn shared_router_probes_into_the_same_flag() {
    let l = Fake::start(Script::default().slots(busy())).await;
    let r = router(local(&l), cpa(&l), 0);
    let w = r.share();
    assert_eq!(w.order(), r.order());
    assert_eq!(r.slot_flag().get(), None);
    assert_eq!(w.slot_state("local").await, mono::llm::SlotState::Busy);
    assert_eq!(r.slot_flag().get(), Some(false));
    assert!(std::rc::Rc::ptr_eq(&r.slot_flag(), &w.slot_flag()));
}
