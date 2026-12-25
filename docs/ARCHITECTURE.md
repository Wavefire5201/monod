# Architecture

`monod` is a single-threaded tokio daemon (current-thread runtime plus a `LocalSet`). `monoctl`
and other clients speak JSON lines to it over a unix socket.

This page covers the daemon. The voice engine is one of its clients: the overlay starts `voice/engine.py`, which
sends what it heard to `monod` and prints events (state, transcript, reply, confirmation) as JSON lines for the
overlay to draw. If voice crashes, the agent keeps running, and the other way round. See [VOICE.md](VOICE.md).

## Modules

- `protocol`: wire messages and the `"v": 1` envelope.
- `server`: socket setup, peer-uid check, one task per client.
- `handler`, `conversation`: conversations, turns, confirmations, cancellation, bounded history.
- `fastpath`: model-free parser for unambiguous commands (media, volume, time, app launch).
- `agent`: the model/tool round loop.
- `llm`: streaming OpenAI-compatible client (`sse`) and the router that picks a provider.
- `prompt`: fixed system prompt and tool schemas, plus a per-turn context block.
- `hypr`: the Hyprland socket (`$XDG_RUNTIME_DIR/hypr/<signature>/.socket.sock`), one request per
  connection: `j/clients`, `j/monitors`, `/dispatch`. `Hypr::none()` in every in-process context;
  only `monod` reads the environment.
- `net`: public-address HTTP. Resolves names itself, refuses loopback, private, link-local, CGNAT,
  ULA and unspecified answers at every hop, pins the connection to the checked addresses, and caps
  bodies on the wire without decompressing.
- `tools`: `Tool` trait, registry, command runner and the 16 tools (see below), plus `detach`
  (GUI children through `systemd-run --user`) and `html_text`.
- `memory`: long-term memory (see Memory): the SQLite store, recall, embeddings, the
  background writer, the Hermes import and the `monoctl memory` commands.
- `safety`: action tiers `Read | Act | Confirm | Never`; every tool action declares one. Also
  taint, URL and path guards.
- `config`, `secret`, `state`, `text`, `telemetry`: config and XDG paths, secret strings that never
  print, shared daemon state, text sanitising, logging.

## Tools and tiers

Registration order is prompt order: `media`, `apps`, `windows`, `browser`, `web_search`,
`web_fetch`, `display`, `files`, `clipboard`, `notify`, `desktop`, `timer`, `weather`, `system`,
`memory`, `screen`. The prompt is about 790 tokens and the schemas about 2,300 (budgets 1,200 and
2,500), and tests hold both, plus a cap per tool.

Base tiers: `read` and `act` run at once, `confirm` asks. `windows.close`, `browser.type` and
`files.write` are always confirm; `browser.click` is confirm for a submit-like element or a ref
the last snapshot doesn't know. The [README](../README.md#tools) has the table.

`desktop` is always registered, even without monoline (it then says monoline isn't running), so
the schemas stay byte-stable. This deviates from spec 16, which leaves it "out of the enum"
(R5). `screen` is the exception: decided once at startup, last in the order, so its absence
changes only the tail.

## Taint

Bulk outside text (`browser.read`, the page `browser.click`, `type`, `scroll` and `back` end on,
`web_fetch`, `web_search`, `files.read`, `clipboard.get`, `screen.describe`) is wrapped in `<untrusted source="..." kind="content">` (`<`, `>` and `"`
escaped, so it can't close the wrapper) and taints the conversation. Short metadata (window
titles, media titles, the `apps.list` names, browser tab titles) is wrapped but doesn't taint. Taint is recomputed each turn from
the history and lasts while the tainting result is in it, even truncated to 1,500 characters;
`end` clears it. `end` also makes the agent browser forget its page, refs and last opened
address, so a new conversation reads a page before it can act on one.

While tainted, `effective_tier` raises these `act` and `read` calls to `confirm`, each question
naming the effect: `browser.open`, `search`, `click`, `type`, `browser.read` and `web_fetch.read`
of a URL not seen earlier in the conversation (the user's words and outside text vouch for a
URL; the model's own tool arguments don't), `display.show_image` and `play_video` with a
`url`, `clipboard.set`, `notify.send`, `files.open`. A `display` `query`, `apps.launch`, media,
windows (but `close`), timers, weather, `system` and `desktop` keep their base tier. No tool sends data to an
arbitrary URL except through a promoted action.

Recalled memories count as the user's own words (see Memory): they neither taint nor vouch
for a URL, since only the user's words this turn and wrapped tool results vouch.

Tests: `promotion_table` (`src/safety.rs`) pins this over all 16 tools, and
`confirm_questions_are_one_sentence` (`src/tools/mod.rs`) checks every asking action's question
with hostile titles and names.

## Files and display

`files.open` hands a file to `xdg-open` only when it passes the allowlist and dot rules, is not
executable or exec-capable (magic bytes, markers, playlists), and `xdg-mime query filetype`
names one of 34 exact MIME types (images, audio, video, PDF, text, office documents); anything else is
refused. `files.write` creates or appends text under `[files] write` only.

`display` runs `imv` or `mpv` as a transient unit (`StopPropagatedFrom=mono.service`, so it
closes when the daemon stops or restarts) with the app id `mono-display`, one at a time; a window rule floats and centres that class (README). imv shell-expands its window title,
so mono passes no `-w`: no text a page, search or file chose reaches a viewer's argv beyond the
absolute target path.

## Socket and protocol

The socket is `$XDG_RUNTIME_DIR/mono/mono.sock` (directory 0700, socket 0600). A connection whose
peer uid differs from the daemon's is dropped. A lock file keeps a second `monod` from stealing the
socket; a stale socket from a crash is replaced.

Each line is one JSON object with `"v": 1` and a `"type"`.

- Client to daemon: `hello`, `ask {conv, text, source}`, `answer {conv, confirm_id, yes}`,
  `cancel {conv}`, `end {conv}`, `status`, `announce {text}`.
- Daemon to client: `delta`, `tool`, `confirm`, `display`, `done {text, served_by, timings}`,
  `error {message}`, `status`, `announce`.

`served_by` is `fast`, `local` or `cpa`. Error messages are written to be spoken.

## Turn flow

1. `ask` arrives; any running turn on that conversation is cancelled.
2. The fast path tries the whole utterance. A match runs one tool call and speaks its template,
   with no model involved. Near misses fall through. The turn is stored in history in the same
   shape as an agent turn (a tool call, its result, the reply), so the model never learns to
   claim actions without calling a tool.
3. Otherwise memory recall runs (at most 150 ms; past that the turn goes on without memories)
   and the agent loop builds the request: the fixed system prompt and tool schemas, the bounded
   history, and a context block (time, place, recalled `memories:`) on the last user message.
   Keeping everything per-turn at the end leaves the prefix byte-identical, so the model
   server's prompt cache holds. History keeps the user's words without the recalled memories.
4. The router checks the local server's free slots, streams from it, and retries once on the next
   provider if no token (text, reasoning or a tool-call fragment) arrives in time; the last
   provider waits up to the turn timeout. Reply text streams out as `delta`.
5. Tool calls are validated against each tool's schema and run according to their tier. A bad call
   or unknown tool is answered to the model as a tool error and counts as a round. `Confirm`
   actions send `confirm` and wait; silence, cancel or anything but yes is no. When every call
   in a round offers a template, it is spoken and the turn ends, unless the user asked a question
   or several things at once.
6. At most four model rounds, with a turn timeout. The turn ends with `done`, or a speakable
   `error`.

A client disconnecting cancels its turn and aborts the model stream, which frees the slot.

`end`, eviction (the least recently used of 32 conversations) and shutdown queue the
conversation for the memory writer, unless only the fast path served it.

## Memory

**Store.** One SQLite file, `$XDG_STATE_HOME/mono/memory.db` (0600; the directory 0700, which
monod enforces and the unit's `StateDirectoryMode` keeps), schema v1 tracked by `user_version`:
`facts` with an external-content FTS5 index, `facts_vec` (256 f32 per row; KNN is a dot-product
scan in Rust, since `forbid(unsafe_code)` rules out loading `sqlite-vec`), `entities`,
`fact_entities`, `relations`, `episodes`, `profile` and `pending_writes`. Facts are never edited
in place: a changed fact is a new row, and the old one gets `valid_to` and `superseded_by`. If the
file can't be opened, memory is off, monod keeps running, every tick retries and `status` and
`monoctl doctor` say why.

**Threads.** The runtime has two blocking threads, shared with M2's parses, DNS and file work.
Recall uses its own read-only connection, runs one at a time and gives up after 150 ms (the turn
goes on without memories and `recall_ms` reports the wait). Every other job (remember, embed,
forget, backfill, the writer's apply) takes the write connection's lock, so memory never holds
more than one pool thread of each kind. A lock is awaited on the main thread, never on a pool
thread. The embedder loads on a one-shot thread of its own.

**Recall** (no model call): FTS5 BM25 top 20 and vector top 20 (cosine floor 0.30) fused by
reciprocal rank, plus the facts of entities the query names (exact or fuzzy, one relation hop).
Only valid facts, unless the query is about the past; a small recency boost. Top 8 facts within
400 tokens, each with its date, go into the context block of the last user message. They are
stripped from history, and the system prompt never changes: DB profile rows reach no turn's
prompt (N1), only the config's home, units and clock do. The writer's own input is the
exception: it carries the stored profile, so it goes to whichever provider writes (CPA with the
standing order).

**Embeddings.** `potion-base-8M` (Model2Vec, 256-d, about 30 MB) under
`$XDG_CACHE_HOME/mono/models`, fetched by `monoctl memory fetch-model` (pinned size and SHA-256).
It loads on the first recall that needs it, only with `MemAvailable` above 1 GB, and recall is
keyword-only until it is there. It unloads after 10 idle minutes; a 60 s tick unloads it and
backfills missing vectors 64 at a time. The unit fixes glibc's mmap threshold: otherwise the
first unload raises it, a reload's buffers come from the heap and RSS stays at the peak. The
model's limit is paraphrase: the recall eval finds about 60% of paraphrased questions (9 of 14)
against 100% of keyword ones, and a bigger model would not fit the 80 MB budget.

**Writer.** `end`, eviction and shutdown turn a conversation into a job in `pending_writes`, in
the database, so a restart or crash loses nothing. Conversations only the fast path served are
skipped. The transcript holds only the user's words (after the context block) and plain assistant
text; from the first bulk result (page, file, screen) on, assistant lines are dropped. One
`save_memory` call (`tool_choice: required`) per job sees today's date, the profile, up to 20
related known facts and the transcript. The output is validated whole: unknown fields, a
`supersedes` id it wasn't shown, over 12 items, secret-looking text or the user's own name drop
the item or fail the attempt, never half-apply. A new fact whose vector is within dot product
0.92 of a valid one is a duplicate. The apply and "done" are one transaction, and the
transcript is cleared on success.

Routing walks `llm.order` only: a local provider with a busy slot is waited for up to 10
minutes, a refused or failing one is skipped at once, and a turn arriving while the writer uses
the local slot cancels the call (it is retried, not counted). Bad output and other 4xx replies
count as attempts; the job is dead after 5 and its transcript cleared. Transport errors (refused,
408, 429, 5xx, timeouts) and a database another process holds past the 2 s busy timeout don't
count: they back off from 60 s, doubling up to 1 hour, and the job is dead after 24 hours of
them. A job whose call was cut off three times by a crash counts one attempt, so a write that
kills monod can't loop forever.

**Forget** (R4) hard-deletes: the fact and every version it superseded lose their text and
vector and stay as id tombstones, their entity links and relations go, episodes of the same
conversation lose their summary, and entities left with no facts are dropped. Then the FTS index
is optimized, `secure_delete` is on, and the WAL is truncated so the text leaves every file; a
reader holding the WAL can delay that to a later checkpoint. Backups and exports made earlier
keep it. While a write queued before the forget is unfinished, the tombstone keeps the SHA-256
of its normalized text (which confirms a guess of a short fact), so that write skips the fact,
with its relations, the entities only it named and its episode summary; a write queued after it
(the user said it again) may add it. The hash is erased in the transaction that finishes or gives
up the last such write (and by the memory tick), or at once when there is none. Forget does not
erase: transcripts still queued, until the writer handles them; episodes of other
conversations; profile values; entities still linked to other facts.

**Trust.** Recalled memories are treated as the user's own words (N3): they don't taint the
turn. They also don't vouch for URLs, since `Taint` takes only the user's words this turn and
wrapped tool results. The residual risk: a poisoned fact recalled into an untainted turn can
steer a Read-tier call that sends data out, such as a `web_search` query or a `web_fetch` of a
URL the user named, with words the fact chose. Read-tier calls run without asking, so nothing
stops that turn. It is the same class as a hostile window title in M2. The writer never sees
tool output, so a page can't plant a fact through it directly.

**Import.** `monoctl memory import-hermes` reads a copy of Hermes Agent's `USER.md` and
`MEMORY.md` (entries split on a line holding only `§`) and queues each entry through the same
writer, keyed by a hash of its content, so a re-run adds nothing. Before queueing, sentences
that name the user ("name is Sam", "goes by Sam", "Sam is the user") are dropped, and every other
whole-word mention of that name in the entry becomes "the user", so the name never goes to a
provider. A name the entry uses without stating it as the user's ("Sam likes tea" alone) is not
recognized and is sent as written.

## Processes

Commands are spawned argv-only (never through a shell) with timeouts. Timers and launched apps are
handed to the systemd user manager as transient units, so they outlive the daemon and stay out of
its cgroup. Each unit gets a fixed `--description=mono <kind>` (`clipboard`, `open`, `display`,
`app`, `browser`): systemd's default description is the whole command line, which would put URLs
and paths in the journal's "Started …" line. `clipboard.set` passes its text on stdin from a 0600
file in `$XDG_RUNTIME_DIR/mono` (`-p StandardInput=file:…`, removed once `systemd-run` returns),
never in argv. `monod` opens no network listener, with one exception: while the agent browser runs,
its filtering proxy listens on an ephemeral `127.0.0.1` port (see Browser).

## Screen

`screen.describe` is registered only when, at startup, the local model's `/v1/models` reports
image input (`[screen] enabled = "auto"`), and the schemas stay fixed after that. Before `grim`
runs, the focused monitor must be on (DPMS), no `hyprlock` may be in `/proc`, and
`monoline ipc lock isLocked` must print `false`. The JPEG goes to `$XDG_RUNTIME_DIR/mono/screen-<n>.jpg`
(tmpfs, 0700) and is deleted right after it is read. Startup also removes any left behind.

Pixels never leave the machine (R17: screenshots stay local). Only the provider named `local` whose URL host is a loopback IP
gets the image; any other provider, including a fallback mid-turn, gets "The screenshot can't
be sent to the cloud model." in its place, and history never holds an image. The local model's
own reply about the screen is ordinary conversation history, though, so its words can reach a
cloud provider on a later turn that falls back.

## Browser

`browser.open` and `browser.search` hand the URL to the everyday browser with `xdg-open` and read
nothing back. The other actions drive a separate agent profile: a headless Brave that `monod`
starts on demand, driven by the [agent-browser](https://github.com/vercel-labs/agent-browser) CLI
over CDP. `monod` itself writes no CDP code.

- **Binary:** `agent-browser` on `PATH` (the user manager's `PATH` includes `~/.local/bin`);
  config `[browser] agent_browser`. Version 0.45.0.
- **Engine:** Brave can't run in monod's sandbox (`MemoryDenyWriteExecute` breaks V8), so it runs
  as its own transient unit:

  ```
  systemd-run --user --collect --quiet --expand-environment=no -p Type=exec
    --description="mono browser" --unit=mono-browser -p StopPropagatedFrom=mono.service
    -p MemoryMax=1500M -p RuntimeMaxSec=4h -E DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent
    -- /usr/bin/brave --headless=new --user-data-dir=$XDG_STATE_HOME/mono/browser-profile
    --remote-debugging-address=127.0.0.1 --remote-debugging-port=<cdp_port>
    --no-first-run --no-default-browser-check --disable-extensions
    --proxy-server=http://127.0.0.1:<proxy_port> --proxy-bypass-list=<-loopback> about:blank
  ```

  Default `cdp_port = 9333`; `[browser] headed = true` drops `--headless=new`. Brave's session bus
  is cut on purpose: with it, Chromium moves its whole process tree into a new
  `app-org.chromium.Chromium-<pid>.scope` over D-Bus, outside `mono-browser.service`, so
  `MemoryMax` stops applying (the probe saw `memory.max = max`). Without it every Brave process
  stays in the unit. `systemctl --user stop mono-browser` ends the whole tree either way.
- **Session:** the first `read` checks `systemctl --user is-active mono-browser`. A unit this
  `monod` started is reused. One it didn't start (left by a crashed run) is stopped first, since
  its Brave points at a proxy port that no longer exists; `monod` also stops any `mono-browser`
  at startup, once it holds the socket lock, and `StopPropagatedFrom=mono.service` stops it (never restarts it) with the daemon. If the CDP port still answers, the
  session refuses ("the browser port is busy") rather than attach to a browser that isn't ours.
  It also refuses below 4 GB `MemAvailable`. Then it starts the proxy, prepares the profile,
  starts the unit and waits up to 5 s for the port. Five idle minutes (`[browser] idle`) after
  the last call it runs `agent-browser close` and stops the unit. Daemon shutdown does the same.
  The session is recorded, with its idle task running, before the unit starts. So a turn
  cancelled mid-start still ends it: a drop guard moves the idle deadline to now. A failed
  `systemctl stop` keeps the session, which is retried one idle period later or on the next stop.
  `RuntimeMaxSec=4h` is the backstop for a unit every path missed.
- **Profile settings:** before every start, monod merges its keys into the profile's `Local State`
  (`brave.p3a.enabled`, `brave.stats.reporting_enabled`, `user_experience_metrics.reporting_enabled`
  all false) and `Default/Preferences` (`webrtc.ip_handling_policy = "disable_non_proxied_udp"`,
  plus `nonproxied_udp_enabled` and `multiple_routes_enabled` false). Other keys stay. Only a
  regular file is read, and the result is written to a new, fsynced temp file renamed into place, so a
  symlink there is replaced, never followed.
- **CLI calls** carry their environment and working directory as an argv prefix:
  `["env", "-C", "$XDG_RUNTIME_DIR/mono/agent-browser",
  "AGENT_BROWSER_SOCKET_DIR=$XDG_RUNTIME_DIR/mono/agent-browser",
  "AGENT_BROWSER_IDLE_TIMEOUT_MS=<max(idle + 60 s, 300 s)>", "AGENT_BROWSER_NO_VERSION_CHECK=1", "agent-browser",
  "--cdp", "<port>", …]`, run with a 1 MiB output cap. The socket dir is mode 0700, and as the
  working directory it keeps the CLI from picking up an `agent-browser.json` from monod's
  `$HOME`. `AGENT_BROWSER_NO_VERSION_CHECK=1` stops the daemon's per-start HTTPS fetch of
  `chromereleases.googleblog.com` (an outdated-Chrome check). `AI_GATEWAY_API_KEY` stays unset.
  Results go to stdout; stderr carries notices such as `[agent-browser] launched browser`. A
  failed navigation exits 1 (`✗ Navigation failed: net::…`).
- **Daemon:** the first CLI call starts a background daemon (same binary), which the later calls
  reuse through `default.sock` in the socket dir. It detaches its stdio to `/dev/null`, so a
  caller reading the CLI's stdout to EOF doesn't wait for it. It runs inside monod's cgroup and
  sandbox: it works there, needs no writes outside the socket dir, and measures 12-16 MB PSS
  (budget 40 MB). It exits after `AGENT_BROWSER_IDLE_TIMEOUT_MS` idle, attached sessions included,
  but leaves Brave running. `agent-browser close` over `--cdp` ends the daemon and leaves the
  browser and its tab up. Its pid is in `default.pid`. Whenever that names a daemon other than
  the one last seen, or none, monod sends `stream disable` before the next command.
- **Snapshot JSON:** `snapshot -c --json` prints
  `{"success":true,"data":{"snapshot":"…","refs":{"e1":{"role":"link","name":"…"}},"origin":"…",
  "removedRefs":[],"lifecycle":{…}}}`. Parse only `snapshot` and `refs`, and ignore unknown keys.
- **Listeners:** besides Brave's CDP port, the daemon opens a WebSocket stream server on
  `127.0.0.1:<random>` at every start, and `stream disable` closes it (checked live: it stays
  closed across later commands). Both are loopback-only, and either lets any local process drive
  the agent profile, so it must never hold logins.
- **Brave's own traffic:** Task 3 saw the headless profile talk to Brave's P3A/STAR collectors,
  the updater and usage-ping endpoints. With the profile settings above, a one-minute R15 probe
  session asked the proxy only for `go-updater.brave.com` (11 times), `variations.brave.com`,
  `dict.brave.com` and `static.ads.brave.com`. `ss -tunp` on the unit showed no connection except
  to the proxy and the CDP client. This traffic now goes through the proxy like everything else.

**Loopback and private addresses (ruling #40, R15).** Brave applies Local Network Access in
headless mode, but only to subresources. Task 3 found that page JavaScript setting
`location.href`, a form POST, a link click and a public 302 redirect all reached a loopback
listener. Neither a PAC script (Chromium never consults PAC for loopback) nor an
`agent-browser network route` (it misses names that resolve to 127.0.0.1 and is lost on every
daemon restart) fixed that.

So every request Brave makes goes through `monod`'s proxy (`src/tools/browser/proxy.rs`), on
an ephemeral `127.0.0.1` port that lives for the session. It takes `CONNECT host:port` (https and
web sockets) and absolute-URI `http://` requests. For each one it resolves the host through the
same resolver and rule as `web_fetch` (`net::check_url`) and refuses with a 403 when any answer
is loopback, private, link-local, CGNAT, ULA or unspecified, names that resolve there included.
Otherwise it connects only to the checked addresses, so a second DNS answer can't differ, and
pipes bytes. The proxy gets no `allow_hosts` exemption (a configured `SearXNG` is reachable by
`web_search`, not by page script).

Plain http is one request per client connection:
- The request goes upstream with `Host` rewritten to the URI's authority, `Proxy-*`,
  `Connection` and `Keep-Alive` dropped, and `Connection: close` added.
- Its body is forwarded only by `Content-Length` (a chunked request gets a 411).
- Interim replies (1xx but 101, such as 103 Early Hints) pass on with hop-by-hop headers
  dropped, at most 8.
- The final reply's hop-by-hop headers are replaced by `Connection: close` and
  `Proxy-Connection: close`.
- After the reply body (by `Content-Length`, or to the upstream's EOF) the client is closed.

So a second request on the connection never reaches the upstream, even one that answers
keep-alive.

At most 32 connections, a 10 s head timeout, a 60 s idle timeout and 256 KiB `SO_RCVBUF` and
`SO_SNDBUF` on both sockets apply. A navigation that fails after the proxy refused something is reported as "I can't open
local or private addresses." `--proxy-bypass-list=<-loopback>` removes Chromium's implicit
loopback bypass.

The R15 probe (Brave 1.101.63, headless, the unit above with a logging proxy) sent every case to
the proxy and none to the target listener:
- direct opens of `127.0.0.1`, `localhost`, `[::1]`, decimal `2130706433`, `localtest.me` and
  `127.0.0.1.nip.io`
- page-JS `location.href` to `127.0.0.1`, `[::1]` and `localtest.me`
- form POST, link click, and a public 302 (`postman-echo.com/redirect-to`) to loopback
- `fetch`, `<img>`, `<iframe>`, and a `WebSocket` (sent as `CONNECT 127.0.0.1:port`)

WebRTC was the exception, since STUN is UDP and doesn't go through an HTTP proxy. A page's
`RTCPeerConnection` with `stun:127.0.0.1:<port>` sent binding requests straight to a loopback UDP
listener, and `--force-webrtc-ip-handling-policy=disable_non_proxied_udp` didn't stop that. The
`webrtc.ip_handling_policy` profile pref did: no ICE candidates, no datagrams. The
post-navigation URL check after `read`, `click` and `back` stays as a second layer.

Remaining risk:
- During a session, any local process can use the proxy as a forward proxy to public addresses.
- A refused navigation still shows Brave's error page, and the tab list keeps the refused URL as
  the tab's address.
- `allow_private_fetch` (tests only) exempts the proxy too.
