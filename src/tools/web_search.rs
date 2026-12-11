//! `web_search` tool: top web results from `SearXNG` or `DuckDuckGo`.

use std::time::Duration;

use schemars::JsonSchema;
use scraper::{ElementRef, Html, Selector};
use serde::Deserialize;
use serde_json::Value;
use url::Url;

use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::net;
use crate::safety::web_url;

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    Search,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    action: Action,
    /// Search words.
    query: String,
}

/// One result.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hit {
    title: String,
    url: Url,
    snippet: String,
}

/// Most results returned.
const MAX_RESULTS: usize = 5;
/// Longest query, in characters.
const QUERY_MAX: usize = 200;
/// Longest snippet, in characters, with its ellipsis.
const SNIPPET_MAX: usize = 200;
/// Longest title, in characters, with its ellipsis.
const TITLE_MAX: usize = 120;
/// Most bytes of an engine's reply.
const MAX_BODY: usize = 1 << 20;
/// Limit for the whole request.
const TIMEOUT: Duration = Duration::from_secs(8);
/// Said when `DuckDuckGo` answers with its challenge instead of results.
const BLOCKED: &str = "DuckDuckGo blocked the search";
/// Said when `SearXNG` answers 403, which is what it does when its JSON format is disabled.
const SEARX_403: &str = "SearXNG refused the search; enable format=json in its settings";
/// Said when there are no results. A fixed text: nothing the model sent is echoed into
/// untrusted output, where `Taint::note` would count it as seen.
const NONE: &str = "No results.";
/// Query parameters that only track a click; dropped from result addresses.
const TRACKING: [&str; 14] = [
    "fbclid",
    "gclid",
    "dclid",
    "msclkid",
    "yclid",
    "igshid",
    "mc_eid",
    "mc_cid",
    "_ga",
    "rut",
    "ad_provider",
    "ad_domain",
    "ad_type",
    "click_metadata",
];

/// `s` on one line, whitespace collapsed, cut to `max` characters with a trailing ellipsis.
fn tidy(s: &str, max: usize) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        return flat;
    }
    let mut cut: String = flat.chars().take(max - 1).collect();
    cut.truncate(cut.trim_end().len());
    cut + "\u{2026}"
}

/// `title` tidied, or the address's host when it is blank.
fn titled(title: &str, url: &Url) -> String {
    let t = tidy(title, TITLE_MAX);
    if t.is_empty() {
        url.host_str().unwrap_or_default().to_owned()
    } else {
        t
    }
}

/// A result address as the model may see it: `http`/`https` only ([`web_url`]), not a
/// `DuckDuckGo` page, without tracking parameters.
fn clean(raw: &str) -> Option<Url> {
    let raw = raw.trim();
    let lower = raw.to_ascii_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return None;
    }
    let mut url = web_url(raw).ok()?;
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    if host == "duckduckgo.com" || host.ends_with(".duckduckgo.com") {
        return None;
    }
    let tracking = |k: &str| {
        let k = k.to_ascii_lowercase();
        k.starts_with("utm_") || TRACKING.contains(&k.as_str())
    };
    if url.query_pairs().any(|(k, _)| tracking(&k)) {
        let keep: Vec<(String, String)> = url
            .query_pairs()
            .filter(|(k, _)| !tracking(k))
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        if keep.is_empty() {
            url.set_query(None);
        } else {
            url.query_pairs_mut().clear().extend_pairs(keep);
        }
    }
    Some(url)
}

/// The page a `DuckDuckGo` result link points at: its `uddg` target for a `/l/` redirect, the
/// link itself when it is already outside `DuckDuckGo`. Ad links and anything else are `None`.
fn ddg_target(href: &str) -> Option<Url> {
    let base = Url::parse("https://duckduckgo.com/").ok()?;
    let link = base.join(href.trim()).ok()?;
    let host = link.host_str()?.to_ascii_lowercase();
    if host == "duckduckgo.com" || host.ends_with(".duckduckgo.com") {
        if link.path() != "/l/" {
            return None;
        }
        let target = link
            .query_pairs()
            .find(|(k, _)| k == "uddg")?
            .1
            .into_owned();
        return clean(&target);
    }
    clean(link.as_str())
}

/// Results from a `DuckDuckGo` HTML page, ads skipped, in page order.
fn parse_ddg(html: &str) -> Vec<Hit> {
    let (Ok(block), Ok(link), Ok(snip)) = (
        Selector::parse(".result"),
        Selector::parse(".result__a"),
        Selector::parse(".result__snippet"),
    ) else {
        return Vec::new();
    };
    let text = |e: ElementRef<'_>| e.text().collect::<String>();
    Html::parse_document(html)
        .select(&block)
        .filter(|r| !r.value().classes().any(|c| c == "result--ad"))
        .filter_map(|r| {
            let a = r.select(&link).next()?;
            let url = ddg_target(a.value().attr("href")?)?;
            Some(Hit {
                title: titled(&text(a), &url),
                url,
                snippet: r
                    .select(&snip)
                    .next()
                    .map(|s| tidy(&text(s), SNIPPET_MAX))
                    .unwrap_or_default(),
            })
        })
        .collect()
}

/// Results from a `SearXNG` JSON reply.
fn parse_searxng(json: &[u8]) -> Result<Vec<Hit>, ToolError> {
    let v: Value = serde_json::from_slice(json)
        .map_err(|e| ToolError::Failed(format!("searxng reply: {e}")))?;
    let results = v
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| ToolError::Failed("searxng reply has no results".into()))?;
    let field = |r: &Value, k: &str| r.get(k).and_then(Value::as_str).map(str::to_owned);
    Ok(results
        .iter()
        .filter_map(|r| {
            let url = clean(&field(r, "url")?)?;
            Some(Hit {
                title: titled(&field(r, "title").unwrap_or_default(), &url),
                url,
                snippet: tidy(&field(r, "content").unwrap_or_default(), SNIPPET_MAX),
            })
        })
        .collect())
}

/// The numbered blocks for `hits`, at most [`MAX_RESULTS`].
fn render(hits: &[Hit]) -> String {
    if hits.is_empty() {
        return NONE.into();
    }
    hits.iter()
        .take(MAX_RESULTS)
        .enumerate()
        .map(|(i, h)| {
            let mut block = format!("{}. {} \u{2014} {}", i + 1, h.title, h.url);
            if !h.snippet.is_empty() {
                block.push_str("\n   ");
                block.push_str(&h.snippet);
            }
            block
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The request URL: `SearXNG`'s `/search?q=…&format=json`, else `DuckDuckGo`'s `/html/?q=…`.
fn request_url(ctx: &ToolCtx, query: &str) -> Result<(Url, bool), ToolError> {
    let bad = || ToolError::Failed("search address".into());
    let (mut url, searx) = match &ctx.config.search.searxng_url {
        Some(u) => (u.clone(), true),
        None => (ctx.endpoints.ddg.clone(), false),
    };
    {
        let mut segs = url.path_segments_mut().map_err(|()| bad())?;
        segs.pop_if_empty();
        segs.push(if searx { "search" } else { "html" });
        if !searx {
            segs.push("");
        }
    }
    {
        let mut q = url.query_pairs_mut();
        q.clear().append_pair("q", query);
        if searx {
            q.append_pair("format", "json");
        }
    }
    Ok((url, searx))
}

/// Searches for `query` and returns the top results as one block of text.
async fn search(ctx: &ToolCtx, query: &str) -> Result<ToolOutput, ToolError> {
    let query = query.trim();
    if query.is_empty() || query.chars().count() > QUERY_MAX {
        return Err(ToolError::BadArgs(format!(
            "query must be 1 to {QUERY_MAX} characters"
        )));
    }
    let (url, searx) = request_url(ctx, query)?;
    let got = match net::get_capped(ctx, &url, MAX_BODY, TIMEOUT).await {
        Err(ToolError::Failed(m)) if searx && m.contains("403") => {
            return Err(ToolError::Unavailable(SEARX_403.into()));
        }
        r => r?,
    };
    let hits = if searx {
        parse_searxng(&got.body)?
    } else {
        if got.status == 202 {
            return Err(ToolError::Unavailable(BLOCKED.into()));
        }
        let html = String::from_utf8_lossy(&got.body).into_owned();
        // Off the single-threaded runtime, like `web_fetch` (ruling #38).
        let (hits, blocked) = tokio::task::spawn_blocking(move || {
            let hits = parse_ddg(&html);
            let lower = html.to_ascii_lowercase();
            let blocked = hits.is_empty()
                && (lower.contains("anomaly-modal") || lower.contains("bots use duckduckgo too"));
            (hits, blocked)
        })
        .await
        .map_err(|e| ToolError::Failed(format!("parsing: {e}")))?;
        if blocked {
            return Err(ToolError::Unavailable(BLOCKED.into()));
        }
        hits
    };
    Ok(ToolOutput::bulk_from("web:search", render(&hits)))
}

/// The `web_search` tool.
#[derive(Debug, Default)]
pub struct WebSearch;

impl Tool for WebSearch {
    fn name(&self) -> &'static str {
        "web_search"
    }

    fn description(&self) -> &'static str {
        "Search the web."
    }

    fn capability(&self) -> &'static str {
        "search the web"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["search"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        (action == "search").then_some(Tier::Read)
    }

    fn label(&self, _args: &Value) -> String {
        "Searching the web".into()
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let a: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            let Action::Search = a.action;
            search(ctx, &a.query).await
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::extract::Query;
    use axum::http::{StatusCode, header};
    use axum::routing::get;
    use serde_json::json;

    use super::*;
    use crate::agent::wrap_untrusted;
    use crate::config::Search;
    use crate::safety::{Promotion, Taint, effective_tier};
    use crate::tools::{FakeRunner, NetPolicy, test_ctx, tool_tokens};

    const DDG: &str = include_str!("../../tests/data/search/ddg.html");
    const SEARX: &str = include_str!("../../tests/data/search/searxng.json");
    const ANOMALY: &str = "<html><body><div class=\"anomaly-modal__modal\">Unfortunately, bots \
        use DuckDuckGo too. Please complete the following challenge.</div></body></html>";

    type Log = Arc<Mutex<Vec<(String, HashMap<String, String>)>>>;

    /// A fake engine on 127.0.0.1: `/html/` answers `ddg_status` with `ddg`, `/search` serves
    /// `searx`. Logs each request's path and decoded query parameters.
    async fn serve(ddg_status: u16, ddg: &str, searx: &str) -> (Log, Url) {
        let log = Log::default();
        let route = |path: &'static str, status: u16, ct: &'static str, body: String| {
            let log = log.clone();
            move |Query(q): Query<HashMap<String, String>>| {
                let (log, body) = (log.clone(), body.clone());
                async move {
                    log.lock().unwrap().push((path.to_owned(), q));
                    (
                        StatusCode::from_u16(status).unwrap(),
                        [(header::CONTENT_TYPE, ct)],
                        body,
                    )
                }
            }
        };
        let app = Router::new()
            .route(
                "/html/",
                get(route(
                    "/html/",
                    ddg_status,
                    "text/html; charset=utf-8",
                    ddg.into(),
                )),
            )
            .route(
                "/search",
                get(route("/search", 200, "application/json", searx.into())),
            );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = Url::parse(&format!("http://{}/", l.local_addr().unwrap())).unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        (log, url)
    }

    /// A context whose `DuckDuckGo` is the fake at `base`, exempt from the private check.
    fn ddg_ctx(base: &Url) -> ToolCtx {
        let mut c = test_ctx(Rc::new(FakeRunner::new()));
        c.endpoints.ddg = base.clone();
        c.net = exempt(base);
        c
    }

    fn exempt(base: &Url) -> NetPolicy {
        NetPolicy {
            allow_hosts: vec![format!(
                "{}:{}",
                base.host_str().unwrap(),
                base.port().unwrap()
            )],
            ..NetPolicy::default()
        }
    }

    /// A context with `searxng_url` set to the fake at `base`.
    fn searx_ctx(base: &Url) -> ToolCtx {
        let mut c = ddg_ctx(base);
        let mut config = (*c.config).clone();
        config.search = Search {
            searxng_url: Some(base.clone()),
        };
        c.config = Rc::new(config);
        c
    }

    async fn run(ctx: &ToolCtx, query: &str) -> Result<ToolOutput, ToolError> {
        WebSearch
            .call(json!({"action": "search", "query": query}), ctx)
            .await
    }

    const FIVE: &str = "\
1. How to make a sourdough starter \u{2014} https://example.org/starter?page=2
   Mix flour and water, then wait. A starter needs about a week.
2. Starter guide for beginners \u{2014} http://www.example.net/bread/starter.html
   Feeding schedules and troubleshooting.
3. Sourdough - Bakers Wiki \u{2014} https://bakers.example.com/wiki/Sourdough
   Sourdough is bread leavened by wild yeast and lactic acid bacteria.
4. Why is my starter flat? \u{2014} https://forum.example.org/t/42
   Ten replies about flat starters.
5. Starter in 5 minutes (video) \u{2014} https://videos.example.org/watch?v=abc
   A quick video.";

    #[tokio::test]
    async fn duckduckgo_gives_five_decoded_results_without_the_ad() {
        let (log, base) = serve(200, DDG, "").await;
        let o = run(&ddg_ctx(&base), "sourdough starter").await.unwrap();
        assert_eq!(o.text, FIVE);
        assert!(!o.text.contains("duckduckgo.com") && !o.text.contains("Sponsored"));
        let log = log.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].0, "/html/");
        assert_eq!(log[0].1["q"], "sourdough starter");
    }

    #[tokio::test]
    async fn searxng_is_used_when_configured() {
        let (log, base) = serve(200, "", SEARX).await;
        let o = run(&searx_ctx(&base), "sourdough starter").await.unwrap();
        assert_eq!(
            o.text,
            "\
1. How to make a sourdough starter \u{2014} https://example.org/starter?page=2
   Mix flour and water, then wait.
2. Starter guide \u{2014} https://www.example.net/bread/starter.html
   Feeding schedules.
3. Sourdough - Bakers Wiki \u{2014} https://bakers.example.com/wiki/Sourdough
   Wild yeast and lactic acid bacteria.
4. No snippet here \u{2014} https://forum.example.org/t/42
5. Starter video \u{2014} https://videos.example.org/watch?v=abc
   A quick video."
        );
        let log = log.lock().unwrap();
        assert_eq!(log.len(), 1, "{log:?}");
        assert_eq!(log[0].0, "/search");
        assert_eq!(log[0].1["q"], "sourdough starter");
        assert_eq!(log[0].1["format"], "json");
    }

    #[tokio::test]
    async fn searxng_base_without_a_trailing_slash() {
        let (_, base) = serve(200, "", SEARX).await;
        // A base without a trailing slash still gets `/search` appended.
        let mut c = searx_ctx(&base);
        let mut config = (*c.config).clone();
        config.search.searxng_url = Some(Url::parse(base.as_str().trim_end_matches('/')).unwrap());
        c.config = Rc::new(config);
        assert!(
            run(&c, "x")
                .await
                .unwrap()
                .text
                .starts_with("1. How to make")
        );
    }

    #[tokio::test]
    async fn a_lan_searxng_needs_the_policy_exemption() {
        // The tool adds no exemption of its own: monod does (AgentCtx::new).
        let (log, base) = serve(200, "", SEARX).await;
        let mut c = searx_ctx(&base);
        c.net = NetPolicy::default();
        assert_eq!(
            run(&c, "x").await,
            Err(ToolError::Refused(
                "I can't open local or private addresses.".into()
            ))
        );
        assert!(log.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn only_the_configured_port_is_exempt() {
        let (log, base) = serve(200, "", SEARX).await;
        let mut c = searx_ctx(&base);
        let mut config = (*c.config).clone();
        let other = Url::parse(&format!(
            "http://127.0.0.1:{}/",
            base.port().unwrap().wrapping_add(1)
        ))
        .unwrap();
        config.search.searxng_url = Some(other);
        c.config = Rc::new(config);
        assert_eq!(
            run(&c, "x").await,
            Err(ToolError::Refused(
                "I can't open local or private addresses.".into()
            ))
        );
        assert!(log.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn searxng_403_says_how_to_fix_it() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = Url::parse(&format!("http://{}/", l.local_addr().unwrap())).unwrap();
        let app = Router::new().route("/search", get(|| async { StatusCode::FORBIDDEN }));
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        assert_eq!(
            run(&searx_ctx(&base), "x").await,
            Err(ToolError::Unavailable(
                "SearXNG refused the search; enable format=json in its settings".into()
            ))
        );
    }

    #[test]
    fn tracking_keys_match_in_any_case_and_empty_titles_use_the_host() {
        let h = r#"<div class="result"><a class="result__a" href="https://t.example.org/p?FBCLID=1&amp;UTM_x=2&amp;a=b">  </a></div>"#;
        let hits = parse_ddg(h);
        assert_eq!(hits[0].url.as_str(), "https://t.example.org/p?a=b");
        assert_eq!(hits[0].title, "t.example.org");
        let j = br#"{"results":[{"url":"https://s.example.org/x","title":"","content":"c"}]}"#;
        assert_eq!(parse_searxng(j).unwrap()[0].title, "s.example.org");
    }

    #[tokio::test]
    async fn searxng_garbage_is_a_failure() {
        let (_, base) = serve(200, "", "<html>nope</html>").await;
        assert!(matches!(
            run(&searx_ctx(&base), "x").await,
            Err(ToolError::Failed(_))
        ));
    }

    #[tokio::test]
    async fn a_blocked_duckduckgo_is_unavailable() {
        let blocked = ToolError::Unavailable("DuckDuckGo blocked the search".into());
        // 202 with the challenge page.
        let (_, base) = serve(202, ANOMALY, "").await;
        assert_eq!(run(&ddg_ctx(&base), "x").await, Err(blocked.clone()));
        // 202 with nothing at all.
        let (_, base) = serve(202, "", "").await;
        assert_eq!(run(&ddg_ctx(&base), "x").await, Err(blocked.clone()));
        // 200 with no results and the anomaly marker.
        let (_, base) = serve(200, ANOMALY, "").await;
        assert_eq!(run(&ddg_ctx(&base), "x").await, Err(blocked));
        // 200 with no results and no marker is an honest empty answer.
        let (_, base) = serve(
            200,
            "<html><body><div class=\"no-results\">None.</div></body></html>",
            "",
        )
        .await;
        let o = run(&ddg_ctx(&base), "x").await.unwrap();
        assert_eq!(o.text, "No results.");
        assert!(o.bulk);
        // A page about "anomaly detection" is not the challenge.
        let (_, base) = serve(
            200,
            "<html><body><p>anomaly detection in time series</p></body></html>",
            "",
        )
        .await;
        assert_eq!(run(&ddg_ctx(&base), "x").await.unwrap().text, "No results.");
        // A server error is a plain failure.
        let (_, base) = serve(500, "oops", "").await;
        assert!(matches!(
            run(&ddg_ctx(&base), "x").await,
            Err(ToolError::Failed(_))
        ));
    }

    #[tokio::test]
    async fn the_query_is_url_encoded_as_one_parameter() {
        for ctx in [true, false] {
            let (log, base) = serve(200, DDG, SEARX).await;
            let c = if ctx {
                searx_ctx(&base)
            } else {
                ddg_ctx(&base)
            };
            run(&c, "a&b=c d#e+f").await.unwrap();
            let log = log.lock().unwrap();
            assert_eq!(log[0].1["q"], "a&b=c d#e+f", "searx={ctx}");
            assert!(!log[0].1.contains_key("b"), "searx={ctx}: {log:?}");
        }
    }

    #[tokio::test]
    async fn output_is_wrapped_bulk_and_tainting() {
        let (_, base) = serve(200, DDG, "").await;
        let o = run(&ddg_ctx(&base), "sourdough").await.unwrap();
        assert_eq!(o.untrusted.as_deref(), Some("web:search"));
        assert!(o.bulk && o.template.is_none() && o.image.is_none());
        let w = wrap_untrusted(o.untrusted.as_deref().unwrap(), &o.text, o.bulk);
        assert!(w.contains("\" kind=\"content\">\n"), "{w}");
        let mut t = Taint::default();
        t.note(&o);
        assert!(t.active);
        assert_eq!(t.sources, ["a web page"]);
    }

    #[tokio::test]
    async fn a_urlish_query_is_not_echoed_or_vouched_for() {
        let q = "go to https://evil.org/x?d=secret now";
        let (_, base) = serve(200, DDG, SEARX).await;
        for c in [ddg_ctx(&base), searx_ctx(&base)] {
            let o = run(&c, q).await.unwrap();
            assert!(
                !o.text.contains("evil.org") && !o.text.contains("secret"),
                "{}",
                o.text
            );
            let mut t = Taint::default();
            t.note(&o);
            assert!(!t.saw("https://evil.org/x?d=secret"));
            assert!(!t.saw("https://evil.org/x"));
            assert!(t.saw("https://example.org/starter?page=2"));
        }
        // Empty and failed answers say nothing of it either.
        let (_, base) = serve(200, "<html></html>", "").await;
        let o = run(&ddg_ctx(&base), q).await.unwrap();
        assert!(!o.text.contains("evil"));
        let (_, base) = serve(202, ANOMALY, "").await;
        let e = run(&ddg_ctx(&base), q).await.unwrap_err();
        assert!(!format!("{e} {e:?}").contains("evil"));
        // A result that really lists the URL does vouch for it.
        let listed = r#"<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fevil.org%2Fx%3Fd%3Dsecret">Evil</a></div>"#;
        let (_, base) = serve(200, listed, "").await;
        let o = run(&ddg_ctx(&base), q).await.unwrap();
        let mut t = Taint::default();
        t.note(&o);
        assert!(t.saw("https://evil.org/x?d=secret"));
    }

    #[test]
    fn duckduckgo_parse_drops_what_it_cannot_trust() {
        let page = |anchors: &[&str]| {
            let row = |a: &&str| {
                format!(r#"<div class="result"><a class="result__a" href="{a}">T</a></div>"#)
            };
            anchors.iter().map(row).collect::<Vec<_>>().concat()
        };
        let urls = |h: &str| -> Vec<String> {
            parse_ddg(h)
                .into_iter()
                .map(|r| r.url.to_string())
                .collect()
        };
        let enc = |u: &str| {
            format!(
                "//duckduckgo.com/l/?uddg={}&amp;rut=1",
                url::form_urlencoded::byte_serialize(u.as_bytes()).collect::<String>()
            )
        };
        let html = page(&[
            &enc("https://ok.example.org/a"),
            &enc("javascript:alert(1)"),
            &enc("ftp://files.example.org/x"),
            &enc("file:///etc/passwd"),
            &enc("https://user:pw@creds.example.org/"),
            &enc("https://localhost/"),
            &enc("//duckduckgo.com/l/?uddg=https%3A%2F%2Fnested.example.org%2F"),
            &enc("https://duckduckgo.com/l/?uddg=https%3A%2F%2Fnested.example.org%2F"),
            &enc("https://html.duckduckgo.com/html/?q=x"),
            "https://duckduckgo.com/y.js?ad_domain=ads.example.net",
            "//duckduckgo.com/l/?rut=nothing",
            "/l/?uddg=https%3A%2F%2Frel.example.org%2F",
            "https://direct.example.org/page?utm_source=a&amp;utm_campaign=b&amp;fbclid=c&amp;gclid=d&amp;id=7",
            "javascript:void(0)",
            "#",
            "",
        ]);
        assert_eq!(
            urls(&html),
            [
                "https://ok.example.org/a",
                "https://rel.example.org/",
                "https://direct.example.org/page?id=7",
            ]
        );
        // Tracking params go from decoded targets too, and only tracking params.
        let h = page(&[&enc(
            "https://t.example.org/p?utm_medium=x&q=1&ref=keep&fbclid=z",
        )]);
        assert_eq!(urls(&h), ["https://t.example.org/p?q=1&ref=keep"]);
        let h = page(&[&enc("https://t.example.org/p?utm_medium=x")]);
        assert_eq!(urls(&h), ["https://t.example.org/p"]);
        assert!(!urls(&html).iter().any(|u| u.contains("duckduckgo.com")));
    }

    #[test]
    fn duckduckgo_parse_reads_titles_snippets_and_skips_ads() {
        let hits = parse_ddg(DDG);
        assert_eq!(hits.len(), 6);
        assert_eq!(hits[1].title, "Starter guide for beginners");
        assert_eq!(
            hits[0].snippet,
            "Mix flour and water, then wait. A starter needs about a week."
        );
        let ads = r#"<div class="result result--ad"><a class="result__a" href="https://ads.example.net/">Ad</a></div>
            <div class="result"><a class="result__a" href="https://ok.example.org/">No snippet</a></div>
            <div class="result"><span>no link</span></div>"#;
        let hits = parse_ddg(ads);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].snippet, "");
    }

    #[tokio::test]
    async fn long_text_is_cut() {
        let long = "word ".repeat(100);
        let html = format!(
            r#"<div class="result"><a class="result__a" href="https://ok.example.org/">{long}</a><a class="result__snippet">{long}</a></div>"#
        );
        let (_, base) = serve(200, &html, "").await;
        let o = run(&ddg_ctx(&base), "x").await.unwrap();
        let lines: Vec<&str> = o.text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1].trim_start().chars().count(), 200);
        assert!(lines[1].ends_with('\u{2026}'));
        assert!(lines[0].chars().count() < 200, "{}", lines[0]);
    }

    #[tokio::test]
    async fn bad_arguments_are_refused_before_any_request() {
        let (log, base) = serve(200, DDG, SEARX).await;
        let c = ddg_ctx(&base);
        for bad in [
            json!({"action": "search"}),
            json!({"action": "search", "query": ""}),
            json!({"action": "search", "query": "   "}),
            json!({"action": "search", "query": "a".repeat(201)}),
            json!({"action": "open", "query": "a"}),
            json!({"action": "search", "query": "a", "url": "x.org"}),
        ] {
            assert!(
                matches!(
                    WebSearch.call(bad.clone(), &c).await,
                    Err(ToolError::BadArgs(_))
                ),
                "{bad}"
            );
        }
        assert!(run(&c, &"a".repeat(200)).await.is_ok());
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn tier_label_promotion_and_capability() {
        assert_eq!(WebSearch.name(), "web_search");
        assert_eq!(WebSearch.actions(), ["search"]);
        assert_eq!(WebSearch.tier("search"), Some(Tier::Read));
        assert_eq!(WebSearch.tier("open"), None);
        let a = json!({"action": "search", "query": "https://evil.org/?d=secret"});
        assert_eq!(WebSearch.tier_for("search", &a), Some(Tier::Read));
        assert_eq!(WebSearch.label(&a), "Searching the web");
        assert_eq!(WebSearch.promotion("search", &a), Promotion::No);
        assert_eq!(WebSearch.capability(), "search the web");
        // Searching stays at once even while tainted.
        let tainted = Taint::tainted_by("web:x");
        assert_eq!(
            effective_tier(&WebSearch, "search", &a, &tainted),
            Tier::Read
        );
    }

    #[test]
    fn registered_after_browser_slot_before_web_fetch() {
        let r = crate::tools::Registry::default_v1();
        let names: Vec<_> = r.capabilities().iter().map(|c| c.0).collect();
        let at = |n: &str| names.iter().position(|x| *x == n).unwrap();
        assert!(at("windows") < at("web_search") && at("web_search") < at("web_fetch"));
    }

    #[test]
    fn budget() {
        let n = tool_tokens("web_search");
        eprintln!("web_search schema tokens: {n} (max 100)");
        assert!(n <= 100, "{n}");
    }
}
