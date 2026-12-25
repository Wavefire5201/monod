//! Readable text from an HTML page: the article, else the main content, else the body, without
//! navigation, scripts and other chrome.

use std::time::{Duration, Instant};

use html5ever::tendril::{StrTendril, TendrilSink};
use html5ever::{ParseOpts, parse_document};
use scraper::{ElementRef, Html, HtmlTreeSink, Node};

/// A page's title and text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageText {
    /// The `<title>`, whitespace collapsed; `None` when missing or blank.
    pub title: Option<String>,
    /// Block texts, one per line, whitespace collapsed, no empty lines.
    pub text: String,
}

/// Elements whose whole subtree is chrome or code, never page text.
const DROPPED: [&str; 10] = [
    "script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe",
];
/// Elements whose text is page text, one line each.
const BLOCKS: [&str; 17] = [
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "pre",
    "blockquote",
    "td",
    "th",
    "dt",
    "dd",
    "figcaption",
    "caption",
    "br",
];
/// Inline elements: no line break around them when a page has no block elements.
const INLINE: [&str; 18] = [
    "a", "abbr", "b", "cite", "code", "em", "i", "kbd", "label", "mark", "q", "s", "small", "span",
    "strong", "sub", "sup", "u",
];
/// Longest title kept, in characters.
const TITLE_MAX: usize = 200;
/// Parse time after which the rest of the page is skipped; a parse runs for at most the
/// budget plus one chunk. Deep nesting makes the parser quadratic (20,000 nested `div`s take
/// 2.4 s in release, and a stray `</p>` scans the whole stack); a real 2 MiB page takes ~65 ms.
pub const PARSE_BUDGET: Duration = Duration::from_secs(1);
/// Bytes fed to the parser between budget checks. Small, because one chunk's work grows with
/// the nesting depth so far.
const CHUNK: usize = 512;

/// Extracts `html`'s title and readable text within [`PARSE_BUDGET`]. The text root is the
/// first `article`, else the first `main`, else `body`; only text inside block elements counts,
/// unless there is none, when any text in the root does (a page built from `div`s).
#[must_use]
pub fn extract(html: &str) -> PageText {
    extract_within(html, PARSE_BUDGET)
}

/// [`extract`] with its own parse budget (plus one chunk); what was parsed when it ran out is
/// read.
#[must_use]
pub fn extract_within(html: &str, budget: Duration) -> PageText {
    let doc = parse(html, budget);
    let top = doc.root_element();
    let first = |name: &str| {
        top.descendants()
            .filter_map(ElementRef::wrap)
            .find(|e| e.value().name() == name)
    };
    let title = first("title")
        .map(|t| {
            collapse(&t.text().collect::<String>())
                .chars()
                .take(TITLE_MAX)
                .collect()
        })
        .filter(|t: &String| !t.is_empty());
    let (article, main) = content_roots(top);
    let root = article.or(main).or_else(|| first("body")).unwrap_or(top);
    // An article's or main's own header holds its headline; the body's is the site's.
    let keep_header = root.value().name() != "body";
    let mut text = lines(root, false, keep_header);
    if text.is_empty() {
        text = lines(root, true, keep_header);
    }
    PageText { title, text }
}

/// Parses `html` chunk by chunk, stopping at the first chunk boundary after `budget`.
fn parse(html: &str, budget: Duration) -> Html {
    let t0 = Instant::now();
    let mut parser = parse_document(
        HtmlTreeSink::new(Html::new_document()),
        ParseOpts::default(),
    );
    let mut rest = html;
    while !rest.is_empty() && t0.elapsed() < budget {
        let (chunk, tail) = rest.split_at(rest.floor_char_boundary(CHUNK));
        parser.process(StrTendril::from_slice(chunk));
        rest = tail;
    }
    parser.finish()
}

/// The first `article` and the first `main` under `top` that are not inside a dropped element
/// (a promo `article` in a `header`, a `main` in an `aside`), in one pass.
fn content_roots(top: ElementRef<'_>) -> (Option<ElementRef<'_>>, Option<ElementRef<'_>>) {
    let (mut article, mut main) = (None, None);
    let mut next = top.first_child();
    while let Some(node) = next {
        let mut descend = node.has_children();
        if let Some(e) = ElementRef::wrap(node) {
            match e.value().name() {
                n if DROPPED.contains(&n) => descend = false,
                "article" => {
                    article = Some(e);
                    break;
                }
                "main" if main.is_none() => main = Some(e),
                _ => {}
            }
        }
        next = if descend { node.first_child() } else { None };
        let mut up = node;
        while next.is_none() {
            next = up.next_sibling();
            match up.parent() {
                Some(p) if next.is_none() && p.id() != top.id() => up = p,
                _ => break,
            }
        }
    }
    (article, main)
}

/// The text under `root`, a line per block. With `loose`, text outside blocks counts too and
/// every non-inline element is a block. Walks by parent links, so deep nesting can't overflow
/// the stack. With `keep_header`, a `header` is read rather than dropped.
fn lines(root: ElementRef<'_>, loose: bool, keep_header: bool) -> String {
    let mut out = Lines::default();
    let is_block = |name: &str| {
        if loose {
            !INLINE.contains(&name)
        } else {
            BLOCKS.contains(&name)
        }
    };
    let mut next = root.first_child();
    while let Some(node) = next {
        let mut descend = false;
        match node.value() {
            Node::Element(e)
                if !DROPPED.contains(&e.name()) || (keep_header && e.name() == "header") =>
            {
                if is_block(e.name()) {
                    out.open(e.name() == "pre");
                }
                descend = true;
            }
            Node::Text(t) if loose || out.depth > 0 => out.push(t),
            _ => {}
        }
        if descend && let Some(child) = node.first_child() {
            next = Some(child);
            continue;
        }
        // Close `node` and every ancestor left without a next sibling, up to the root.
        let mut done = node;
        next = loop {
            if let Node::Element(e) = done.value()
                && is_block(e.name())
                && (descend || done.id() != node.id())
            {
                out.close(e.name() == "pre");
            }
            if let Some(s) = done.next_sibling() {
                break Some(s);
            }
            match done.parent() {
                Some(p) if p.id() != root.id() => done = p,
                _ => break None,
            }
        };
    }
    out.flush();
    out.done.join("\n")
}

/// Lines being built.
#[derive(Default)]
struct Lines {
    done: Vec<String>,
    line: String,
    /// Open blocks around the current node.
    depth: usize,
    /// Open `pre` blocks; their newlines end lines.
    pre: usize,
}

impl Lines {
    fn open(&mut self, pre: bool) {
        self.flush();
        self.depth += 1;
        self.pre += usize::from(pre);
    }

    fn close(&mut self, pre: bool) {
        self.flush();
        self.depth = self.depth.saturating_sub(1);
        self.pre = self.pre.saturating_sub(usize::from(pre));
    }

    fn push(&mut self, text: &str) {
        if self.pre == 0 {
            self.line.push_str(text);
            return;
        }
        let mut parts = text.split('\n');
        if let Some(head) = parts.next() {
            self.line.push_str(head);
        }
        for part in parts {
            self.flush();
            self.line.push_str(part);
        }
    }

    fn flush(&mut self) {
        let line = collapse(&self.line);
        if !line.is_empty() {
            self.done.push(line);
        }
        self.line.clear();
    }
}

/// `s` with every whitespace run (including no-break spaces) as one space, trimmed.
fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARTICLE: &str = include_str!("../../tests/data/html/article.html");
    const NAV_HEAVY: &str = include_str!("../../tests/data/html/nav_heavy.html");
    const IN_CHROME: &str = include_str!("../../tests/data/html/article_in_chrome.html");

    #[test]
    fn article_keeps_paragraphs_and_drops_chrome() {
        let p = extract(ARTICLE);
        assert_eq!(
            p.title.as_deref(),
            Some("How Sourdough Rises | The Example Kitchen")
        );
        assert_eq!(
            p.text,
            "How sourdough rises\n\
             A starter is a culture of wild yeast and lactic acid bacteria.\n\
             The yeast makes carbon dioxide, which the gluten traps.\n\
             Feed the starter daily.\n\
             Keep it warm.\n\
             Patience is the main ingredient.\n\
             flour 100 g\n\
             water 75 g"
        );
        for gone in [
            "NAV_",
            "SCRIPT_TEXT",
            "FOOTER_",
            "ASIDE_",
            "FORM_",
            "MAIN_OUTSIDE",
            "font-family",
        ] {
            assert!(!p.text.contains(gone), "{gone}: {:?}", p.text);
        }
    }

    #[test]
    fn root_skips_articles_in_chrome_and_keeps_its_header() {
        let p = extract(IN_CHROME);
        assert_eq!(
            p.text,
            "Real headline\nBy A. Writer\nBody paragraph.\nA caption.\nPrices\nItem\nTea\n\
             Term\nDefinition"
        );
        for gone in ["_ARTICLE", "NAV_MAIN", "_IN_ROOT", "color"] {
            assert!(!p.text.contains(gone), "{gone}: {:?}", p.text);
        }
        // A main inside chrome is skipped too; with no other candidate the root is body,
        // whose header is the site's and is dropped.
        let p = extract(
            "<body><header><p>SITE_HEADER</p></header><aside><main><p>ASIDE_MAIN</p></main>\
             </aside><p>body text</p></body>",
        );
        assert_eq!(p.text, "body text");
        // Under main, a header is the content's own.
        let p = extract("<main><header><h1>Title</h1></header><p>text</p></main>");
        assert_eq!(p.text, "Title\ntext");
    }

    #[test]
    fn nav_heavy_falls_back_to_body() {
        let p = extract(NAV_HEAVY);
        assert_eq!(p.title.as_deref(), Some("Station Times"));
        assert_eq!(
            p.text,
            "Departures\nThe 8:15 train leaves from platform 2.\nNorthbound\n8:15"
        );
        for gone in ["NAV_", "IFRAME_", "NOSCRIPT_", "SVG_", "FOOTER_"] {
            assert!(!p.text.contains(gone), "{gone}: {:?}", p.text);
        }
    }

    #[test]
    fn main_is_the_root_without_an_article() {
        let p =
            extract("<body><p>BODY_ONLY</p><main><h2>Inside</h2><p>main text</p></main></body>");
        assert_eq!(p.text, "Inside\nmain text");
        assert_eq!(p.title, None);
    }

    #[test]
    fn nested_blocks_and_breaks_split_lines() {
        let p = extract(
            "<article><li>intro <p>inner</p> tail</li><p>one<br>two</p>\
             <dd> a\u{a0} b </dd><h6>end</h6></article>",
        );
        assert_eq!(p.text, "intro\ninner\ntail\none\ntwo\na b\nend");
    }

    #[test]
    fn divs_only_page_still_reads() {
        // No block elements at all: text anywhere in the root, split at element boundaries.
        let p = extract(
            "<html><head><title> </title></head><body><nav>NAV_X</nav>\
             <div>First <b>bold</b> line</div><div>Second</div><script>S</script></body></html>",
        );
        assert_eq!(p.text, "First bold line\nSecond");
        assert_eq!(p.title, None);
    }

    #[test]
    fn deep_nesting_is_cut_off_by_the_budget() {
        // Quadratic for the parser: without the budget this runs for minutes.
        let depth = 100_000;
        let html = format!(
            "<body><p>shallow</p>{}<p>deep</p>{}</body>",
            "<div>".repeat(depth),
            "</div>".repeat(depth)
        );
        let t0 = Instant::now();
        let p = extract_within(&html, Duration::from_millis(300));
        let took = t0.elapsed();
        eprintln!("100k nested divs: {took:?}");
        assert!(took < Duration::from_secs(5), "{took:?}");
        assert_eq!(p.text, "shallow");
    }

    #[test]
    fn end_tag_flood_stops_near_the_budget() {
        // `<b>` nests cheaply, but each stray `</p>` then scans the whole stack: work per byte
        // grows with depth, so one big chunk could run far past the budget.
        let html = format!(
            "<body><p>first</p>{}{}</body>",
            "<b>".repeat(20_000),
            "</p>".repeat(200_000)
        );
        let budget = Duration::from_millis(150);
        let t0 = Instant::now();
        let p = extract_within(&html, budget);
        let took = t0.elapsed();
        eprintln!("</p> flood: {took:?} (budget {budget:?})");
        // Slack for a loaded machine (424 ms seen against a 400 ms cap).
        assert!(took < budget + Duration::from_millis(500), "{took:?}");
        assert!(p.text.starts_with("first"), "{:?}", p.text);
    }

    #[test]
    fn chunked_parse_matches_whole_parse() {
        // Multi-byte text and tags straddle chunk boundaries.
        let html = format!(
            "<title>T</title><article>{}</article>",
            "<p>né <b>ü</b> 😀 word</p>".repeat(2000)
        );
        assert!(html.len() > 4 * CHUNK);
        let p = extract_within(&html, Duration::from_secs(60));
        let want = vec!["né ü 😀 word"; 2000].join("\n");
        assert_eq!(p.text, want);
        assert_eq!(p.title.as_deref(), Some("T"));
        assert_eq!(PARSE_BUDGET, Duration::from_secs(1));
    }

    #[test]
    fn junk_input() {
        assert_eq!(extract(""), PageText::default());
        let p = extract("not html at all <<>> &amp;");
        assert_eq!(p.text, "not html at all <<>> &");
    }

    #[test]
    fn long_title_is_capped() {
        let p = extract(&format!("<title>{}</title><p>x</p>", "t".repeat(500)));
        assert_eq!(p.title.map(|t| t.chars().count()), Some(200));
    }

    /// A `/proc/self/status` field in KiB.
    fn status_kib(field: &str) -> usize {
        let s = std::fs::read_to_string("/proc/self/status").unwrap();
        s.lines()
            .find_map(|l| l.strip_prefix(field))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
            .unwrap()
    }

    /// A page like a long article, `bytes` long.
    fn big_page(bytes: usize) -> String {
        let para = "<p>Some <a href=\"/x\">linked</a> words in a <em>paragraph</em> of text.</p>\n";
        let mut html = String::from("<html><head><title>Big</title></head><body><article>");
        while html.len() < bytes {
            html.push_str("<div class=\"c\">");
            html.push_str(&para.repeat(8));
            html.push_str("</div>\n");
        }
        html.push_str("</article></body></html>");
        html
    }

    /// RSS kept after and the peak above the start, in MB, of extracting `html`. Resets the
    /// high-water mark first (`clear_refs` 5); nextest runs each test in its own process.
    fn rss_cost(html: &str) -> (usize, usize) {
        std::fs::write("/proc/self/clear_refs", "5").unwrap();
        let before = status_kib("VmRSS:");
        let p = extract_within(html, Duration::from_secs(60));
        let after = status_kib("VmRSS:");
        let peak = status_kib("VmHWM:");
        assert!(p.text.len() > html.len() / 2);
        drop(p);
        (
            after.saturating_sub(before) / 1024,
            peak.saturating_sub(before) / 1024,
        )
    }

    /// Ruling #38: what a parse costs in memory, on a dense worst case (a node every ~16
    /// bytes). Measured 2026-12-10: 1 MiB kept +6 MB, peak +20-22 MB; 2 MiB kept +9-17 MB,
    /// peak +44-47 MB. The 2 MiB peak is over 20 MB, so `web_fetch` parses at most 1 MiB; the
    /// bounds here guard that against regressions.
    ///
    /// RSS and the high-water mark are per process, so the numbers mean something only when
    /// this test has the process to itself: under nextest (`NEXTEST_EXECUTION_MODE` is
    /// `process-per-test`). Under `cargo test` other tests' threads allocate at the same time,
    /// so it skips.
    #[test]
    #[cfg_attr(not(target_os = "linux"), ignore = "needs Linux")]
    fn parse_rss_delta() {
        let alone = std::env::var("NEXTEST").as_deref() == Ok("1")
            && std::env::var("NEXTEST_EXECUTION_MODE").as_deref() == Ok("process-per-test");
        if !alone {
            eprintln!("parse_rss_delta skipped: needs a process of its own (cargo nextest)");
            return;
        }
        let one = big_page(1 << 20);
        let two = big_page(2 << 20);
        let (kept1, peak1) = rss_cost(&one);
        let (kept2, peak2) = rss_cost(&two);
        eprintln!(
            "parse RSS: 1 MiB kept +{kept1} MB, peak +{peak1} MB; \
             2 MiB kept +{kept2} MB, peak +{peak2} MB"
        );
        assert!(peak1 <= 30, "1 MiB peak {peak1} MB");
        assert!(kept1 <= 20, "1 MiB kept {kept1} MB");
    }
}
