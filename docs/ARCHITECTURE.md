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
