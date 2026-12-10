# Architecture

`monod` is a single-threaded tokio daemon (current-thread runtime plus a `LocalSet`). `monoctl`
and other clients speak JSON lines to it over a unix socket.

## Modules

- `protocol`: wire messages and the `"v": 1` envelope.
- `server`: socket setup, peer-uid check, one task per client.
- `handler`, `conversation`: conversations, turns, confirmations, cancellation, bounded history.
- `fastpath`: model-free parser for unambiguous commands (media, volume, time, app launch).
- `agent`: the model/tool round loop.
- `llm`: streaming OpenAI-compatible client (`sse`) and the router that picks a provider.
- `prompt`: fixed system prompt and tool schemas, plus a per-turn context block.
- `tools`: `Tool` trait, registry, command runner and the tools themselves (`media`, `apps`,
  `weather`, `timer`).
- `safety`: action tiers `Read | Act | Confirm | Never`; every tool action declares one.
- `config`, `secret`, `state`, `text`, `telemetry`: config and XDG paths, secret strings that never
  print, shared daemon state, text sanitising, logging.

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
3. Otherwise the agent loop builds the request: the fixed system prompt and tool schemas, the
   bounded history, and a context block (time, place) on the last user message. Keeping everything
   per-turn at the end leaves the prefix byte-identical, so the model server's prompt cache holds.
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

## Processes

Commands are spawned argv-only (never through a shell) with timeouts. Timers and launched apps are
handed to the systemd user manager as transient units, so they outlive the daemon and stay out of
its cgroup. `monod` opens no network listener.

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
  systemd-run --user --unit=mono-browser --collect --quiet -p MemoryMax=1500M
    -E DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent
    -- /usr/bin/brave --headless=new --user-data-dir=$XDG_STATE_HOME/mono/browser-profile
    --remote-debugging-address=127.0.0.1 --remote-debugging-port=<cdp_port>
    --no-first-run --no-default-browser-check --disable-extensions about:blank
  ```

  Default `cdp_port = 9333`. Brave's session bus is cut on purpose: with it, Chromium moves its
  whole process tree into a new `app-org.chromium.Chromium-<pid>.scope` over D-Bus, outside
  `mono-browser.service`, so `MemoryMax` stops applying (the probe saw `memory.max = max`). Without
  it every Brave process stays in the unit. `systemctl --user stop mono-browser` ends the whole
  tree either way.
- **CLI calls** carry their environment as an argv prefix:
  `["env", "AGENT_BROWSER_SOCKET_DIR=$XDG_RUNTIME_DIR/mono/agent-browser",
  "AGENT_BROWSER_IDLE_TIMEOUT_MS=300000", "AGENT_BROWSER_NO_VERSION_CHECK=1", "agent-browser",
  "--cdp", "<port>", …]`. `AGENT_BROWSER_NO_VERSION_CHECK=1` stops the daemon's per-start HTTPS
  fetch of `chromereleases.googleblog.com` (an outdated-Chrome check). `AI_GATEWAY_API_KEY` stays
  unset. Results go to stdout; stderr carries notices such as `[agent-browser] launched browser`.
- **Daemon:** the first CLI call starts a background daemon (same binary), which the later calls
  reuse through `default.sock` in the socket dir. It detaches its stdio to `/dev/null`, so a
  caller reading the CLI's stdout to EOF doesn't wait for it. It runs inside monod's cgroup and
  sandbox: it works there, needs no writes outside the socket dir, and measures 12-16 MB PSS
  (budget 40 MB). It exits after `AGENT_BROWSER_IDLE_TIMEOUT_MS` idle, attached sessions included,
  but leaves Brave running. Stopping `mono-browser` after five idle minutes is monod's job.
  `agent-browser close` over `--cdp` ends the daemon and leaves the browser and its tab up.
- **Snapshot JSON:** `snapshot -c --json` prints
  `{"success":true,"data":{"snapshot":"…","refs":{"e1":{"role":"link","name":"…"}},"origin":"…",
  "removedRefs":[],"lifecycle":{…}}}`. Parse only `snapshot` and `refs`, and ignore unknown keys.
- **Listeners:** besides Brave's CDP port, the daemon always opens a WebSocket stream server on
  `127.0.0.1:<random>`. `stream disable` closes it for the session. Both are loopback-only, and
  either lets any local process drive the agent profile, so it must never hold logins.
- **Brave's own traffic:** the headless profile still talks to Brave's services (P3A/STAR
  collectors, updater and usage-ping endpoints). This is not agent-browser telemetry.

**Residual risk: loopback (ruling #40).** Brave 1.101 (Chromium 159) applies Local Network Access
in headless mode. On a public page (`https://example.com`), `fetch`, `no-cors` fetch, `<img>` and
`<iframe>` to `http://127.0.0.1:<port>/` were blocked before any request went out
(`local-network-access` and `loopback-network` permissions read `denied`). Top-level navigations
were not blocked: page JavaScript setting `location.href`, a form POST, a link click and a public
302 redirect all reached the loopback listener. A hostile page can therefore send a GET or POST to
any loopback service, Qwen on `127.0.0.1:8095` included (no auth), while it is merely being read.
The post-navigation URL check in `browser.read`, `click` and `back` refuses the page it ends on,
but by then the request has already been sent. Two mitigations were tried and not adopted:
- A PAC script with `<-loopback>`: Chromium never consults PAC for loopback.
- `agent-browser network route 'http://127.0.0.1*' --abort`: blocks direct, decimal-IP and
  redirect hops, but not a public name that resolves to 127.0.0.1, and the route is lost every
  time the daemon restarts.
