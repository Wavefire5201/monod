"""Hermes Agent as the brain: the full agent on davinci (tools, memory, skills) through its API server.

Each conversation is one Hermes session (session_id "hermes-wake-<uuid>"), so Hermes keeps the history.
A turn is a run: POST /v1/runs, then the run's SSE events stream text deltas, tool starts and ends,
approval requests and the terminal event. Config comes from ~/.config/hermes-wake/hermes.env
(HERMES_API_URL, HERMES_API_KEY, optional HERMES_MODEL/HERMES_PROVIDER) or the same names in the environment.
Voice turns default to gpt-5.6-luna on opencode-go: through Hermes (its ~13k-token prompt and tools) it starts
answering in ~0.9-1.3 s, against 2.4-4 s for glm-5.3-flash and 5 s for Hermes's own default (2026-12-08).
HERMES_MODEL= (empty) keeps Hermes's own default. HERMES_REASONING (default low) sets the reasoning effort: at
the model's default effort luna's first words wander between 0.8 and 2.8 s; at low they come in 0.8-1.2 s.
"""

import json
import os
import threading
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from chat import plain

CONFIG = Path.home() / ".config/hermes-wake/hermes.env"

INSTRUCTIONS = """The user is talking to you out loud through hermes-wake, a voice overlay on their desktop (galileo).
Their words reach you through speech-to-text, so expect small transcription errors and read for intent.
Your reply is shown as text in a small glass card, so answer in plain conversational sentences: no markdown,
lists, headings, emoji or code blocks. Usually one to three sentences; longer only when asked for detail.
Your tools run on davinci, not on the desktop in front of them; say so if that matters for the request.
They are waiting on you in real time: answer from what you already know whenever you can, and use a tool only
for what you can't know without one (anything current, their files, messages, schedules, your memory)."""

# What the card says while a tool runs: first matching prefix wins.
TOOL_LABELS = [
    ("web_search", "Searching the web"), ("web", "Reading the web"), ("browser", "Browsing"),
    ("terminal", "Running a command"), ("execute_code", "Running code"), ("read_file", "Reading files"),
    ("search_files", "Searching files"), ("write_file", "Writing a file"), ("patch", "Editing a file"),
    ("memory", "Checking memory"), ("session_search", "Searching past chats"), ("skill", "Using a skill"),
    ("cron", "Scheduling"), ("send_message", "Sending a message"), ("delegate", "Asking a helper"),
    ("image", "Making an image"), ("vision", "Looking at an image"), ("todo", "Planning"),
    ("clarify", "Asking you"),
]


def tool_label(name):
    n = (name or "").lower()
    for prefix, label in TOOL_LABELS:
        if n.startswith(prefix):
            return label
    return "Working"


def load_config():
    cfg = {}
    try:
        for line in CONFIG.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    except OSError:
        pass
    for k in ("HERMES_API_URL", "HERMES_API_KEY", "HERMES_MODEL", "HERMES_PROVIDER", "HERMES_REASONING"):
        if k in os.environ:
            cfg[k] = os.environ[k]
    cfg.setdefault("HERMES_MODEL", "gpt-5.6-luna")
    cfg.setdefault("HERMES_PROVIDER", "opencode-go")
    cfg.setdefault("HERMES_REASONING", "low")  # none/minimal/low/medium/high; empty keeps the model's default
    return cfg if cfg.get("HERMES_API_URL") and cfg.get("HERMES_API_KEY") else None


class HermesAgent:
    """Same shape as chat.Chat (reset/ask/stop/history), plus tool and approval callbacks."""

    label = "davinci"

    def __init__(self, cfg=None):
        cfg = cfg or load_config()
        if not cfg:
            raise RuntimeError(f"no Hermes API config: put HERMES_API_URL and HERMES_API_KEY in {CONFIG}")
        self.base = cfg["HERMES_API_URL"].rstrip("/")
        self.key = cfg["HERMES_API_KEY"]
        self.model = {"model": cfg["HERMES_MODEL"], "provider": cfg["HERMES_PROVIDER"]} if cfg.get("HERMES_MODEL") else {}
        if cfg.get("HERMES_REASONING"):
            self.model["model_options"] = {"reasoning": {"effort": cfg["HERMES_REASONING"]}}
        self.history = []  # only for the engine's "has this conversation started" check; Hermes holds the real one
        self.session = None
        self.run_id = None
        self.pending = None  # approval.request event waiting for a yes/no
        self.cancel = threading.Event()
        self.on_tool = lambda label, detail: None
        self.on_approval = lambda question, event: None

    def _req(self, path, body=None, timeout=15):
        req = urllib.request.Request(self.base + path, json.dumps(body).encode() if body is not None else None, {
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
            "User-Agent": "hermes-wake/0.1",
        })
        return urllib.request.urlopen(req, timeout=timeout)

    def reset(self):
        self.stop()
        self.history = []
        self.session = f"hermes-wake-{uuid.uuid4()}"

    def stop(self, wait=False):
        self.cancel.set()
        self.pending = None
        rid, self.run_id = self.run_id, None
        if rid and wait:
            self._stop_run(rid)
        elif rid:
            threading.Thread(target=self._stop_run, args=(rid,), daemon=True).start()

    def _stop_run(self, rid):
        try:
            self._req(f"/runs/{rid}/stop", {}).read()
        except (urllib.error.URLError, OSError):
            pass

    def ask(self, text, on_delta, on_done, on_error, context=""):
        """context: turns of this conversation Hermes didn't handle (the fast lane's), as plain lines."""
        self.cancel = threading.Event()
        self.history.append({"role": "user", "content": text})
        instructions = INSTRUCTIONS
        if context:
            instructions += "\n\nEarlier in this conversation, answered on the desktop without you:\n" + context
        threading.Thread(target=self._run, args=(text, instructions, self.cancel, on_delta, on_done, on_error),
                         daemon=True).start()

    def answer(self, choice):
        """Resolve the pending approval with "once" or "deny"; the run's event stream carries on."""
        ev, self.pending = self.pending, None
        if not ev or not self.run_id:
            return False
        body = {"choice": choice}
        try:  # canonical gateways want the exact prompt identity from the run's pending controls
            status = json.load(self._req(f"/runs/{self.run_id}"))
            pc = status.get("pending_controls") or {}
            pc = pc[0] if isinstance(pc, list) and pc else pc if isinstance(pc, dict) else {}
        except (urllib.error.URLError, OSError, ValueError):
            pc = {}
        rid = pc.get("prompt_id") or pc.get("request_id") or ev.get("prompt_id") or ev.get("request_id")
        gen = pc.get("execution_generation", ev.get("execution_generation"))
        if rid is not None:
            body["request_id"] = rid
        if gen is not None:
            body["execution_generation"] = gen
        try:
            self._req(f"/runs/{self.run_id}/approval", body).read()
            return True
        except (urllib.error.URLError, OSError):
            return False

    def _run(self, text, instructions, cancel, on_delta, on_done, on_error):
        try:
            run = json.load(self._req("/runs", {"input": text, "session_id": self.session,
                                                "instructions": instructions, **self.model}))
            self.run_id = run["run_id"]
            raw = ""
            # keepalive comments arrive every 10 s, so a long tool call never trips this timeout
            with self._req(f"/runs/{self.run_id}/events", timeout=60) as r:
                for line in r:
                    if cancel.is_set():
                        return
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:])
                    except ValueError:
                        continue
                    kind = ev.get("event")
                    if kind == "message.delta":
                        raw += ev.get("delta") or ""
                        if plain(raw).strip():
                            on_delta(plain(raw).strip())
                    elif kind == "tool.started":
                        self.on_tool(tool_label(ev.get("tool")), ev.get("preview") or "")
                        raw = ""  # text before a tool call was commentary; the answer comes after
                    elif kind == "approval.request":
                        self.pending = ev
                        what = ev.get("description") or ev.get("command") or "do that"
                        self.on_approval(f"May I {what.rstrip('.')}? Say yes or no.", ev)
                        raw = ""
                    elif kind == "run.completed":
                        out = plain(ev.get("output") or raw).strip()
                        self.history.append({"role": "assistant", "content": out})
                        self.run_id = None
                        on_done(out)
                        return
                    elif kind in ("run.failed", "run.cancelled", "run.interrupted"):
                        self.run_id = None
                        if not cancel.is_set():
                            on_error(f"Hermes: {ev.get('error') or kind.split('.')[1]}")
                        return
            if not cancel.is_set():
                on_error("Hermes closed the stream early")
        except urllib.error.HTTPError as e:
            detail = e.read(300).decode("utf-8", "replace")
            try:
                detail = json.loads(detail)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            if not cancel.is_set():
                on_error(f"Hermes {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if not cancel.is_set():
                on_error(f"Couldn't reach Hermes on davinci: {getattr(e, 'reason', e)}")


YES = {"yes", "yeah", "yep", "sure", "ok", "okay", "go", "do", "approve", "approved", "allow", "fine", "please", "affirmative"}
NO = {"no", "nope", "don't", "dont", "stop", "cancel", "deny", "nah", "never", "wait"}


def yes_or_no(text):
    """'once', 'deny', or None when the answer isn't clearly either."""
    words = [w.strip(".,!?").lower() for w in text.split()]
    no = any(w in NO for w in words) or "not" in words
    yes = any(w in YES for w in words) or "go ahead" in text.lower()
    if no:
        return "deny"
    return "once" if yes else None
