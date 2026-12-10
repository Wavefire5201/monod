"""Streaming chat against an OpenAI-compatible gateway: the local Qwen4 server (default), OpenCode Go, or CLIProxyAPI.

go:  the key comes from $OPENCODE_API_KEY or opencode's own auth.json ("opencode-go"). Go asks clients to send
     their own user agent and a stable x-opencode-session per conversation.
local: the Qwen4 Strata server on 127.0.0.1:8095 (~/development/qwen4-opt), thinking off: first token in
     0.13 s, every fast-lane tool right. It has one slot that other agents share, so a call goes to Go instead
     whenever that slot is busy or the server is down.
cpa: CLIProxyAPI on 127.0.0.1:8317 (the ChatGPT/Copilot logins in ~/.cli-proxy-api); the key comes from
     $CLIPROXY_API_KEY or the first `sk-cpa-` key in its config.yaml. About twice Go's time to first token
     (0.85-1 s vs 0.5 s, 2026-12-09), and no Claude models.
"""

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
AUTH = Path.home() / ".local/share/opencode/auth.json"
CPA_URL = os.environ.get("CLIPROXY_URL", "http://127.0.0.1:8317/v1") + "/chat/completions"
CPA_CONFIG = Path.home() / ".cli-proxy-api/config.yaml"
LOCAL_URL = os.environ.get("STRATA_URL", "http://127.0.0.1:8095/v1")
PROVIDERS = ("go", "local", "cpa")
NAMES = {"go": "OpenCode Go", "local": "the local Qwen4 server", "cpa": "CLIProxyAPI"}

SYSTEM = """You are Hermes, a voice assistant living on the user's Linux desktop (an Arch machine called galileo).
The user talks to you out loud; their words reach you through speech-to-text, so expect small transcription errors and read for intent.
Your reply is shown as text in a small glass bubble on screen, so:
- answer in plain conversational sentences: no markdown, no lists, no headings, no emoji, no code blocks
- usually one to three sentences; go longer only when the user asks for detail
- be warm and direct, never pad, never restate the question
You cannot run commands, set reminders, play media or see the screen yet, and you remember nothing beyond this conversation; if asked to do something like that, say briefly that you can't yet. Never pretend an action happened.
It is {now}."""


def load_key(provider="go"):
    if provider == "cpa":
        key = os.environ.get("CLIPROXY_API_KEY")
        if key:
            return key
        try:
            m = re.search(r"sk-cpa-[A-Za-z0-9_-]+", CPA_CONFIG.read_text())
            return m and m.group(0)
        except OSError:
            return None
    key = os.environ.get("OPENCODE_API_KEY")
    if key:
        return key
    try:
        return json.loads(AUTH.read_text())["opencode-go"]["key"]
    except (OSError, KeyError, ValueError):
        return None


def endpoint(provider):
    """(url, key, missing-key message) for a provider."""
    if provider == "cpa":
        return CPA_URL, load_key("cpa"), f"No CLIProxyAPI key: set CLIPROXY_API_KEY or add one to {CPA_CONFIG}."
    return URL, load_key("go"), "No OpenCode Go key: set OPENCODE_API_KEY or log in with `opencode auth login`."


def plain(text):
    """Models slip into markdown now and then; the bubble shows plain text."""
    text = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?m)^\s{0,3}(#+|[-*•]|\d+\.)\s+", "", text)
    return text.replace("`", "")


def local_free(timeout=0.3):
    """The Strata server is up and has an idle slot (checked per call: other agents share it)."""
    try:
        with urllib.request.urlopen(LOCAL_URL.removesuffix("/v1") + "/slots", timeout=timeout) as r:
            return any(not s.get("is_processing") for s in json.load(r))
    except (OSError, ValueError, AttributeError, TypeError):
        return False


class Gateway:
    """Where one model call goes. `model` is the name on Go/CLIProxyAPI; local calls use qwen4 and fall back to
    Go (with `model`) while the local slot is busy."""

    def __init__(self, provider, model):
        self.provider, self.model = provider, model
        self.fallback = Gateway("go", model) if provider == "local" else None
        if provider == "local":
            self.url, self.key, self.no_key = LOCAL_URL + "/chat/completions", "local", ""
        else:
            self.url, self.key, self.no_key = endpoint(provider)
        self.last = provider  # who served the last call

    def request(self, body, session):
        g = self if not self.fallback or local_free() else self.fallback
        self.last = g.provider
        body = {**body, "model": g.model}
        if g.provider == "local":
            body.update(model="qwen4", chat_template_kwargs={"enable_thinking": False})
        return urllib.request.Request(g.url, json.dumps(body).encode(), {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {g.key}",
            "User-Agent": "hermes-wake/0.1",
            "x-opencode-session": session or "",
        })


class Chat:
    def __init__(self, model, max_turns=12, provider="go"):
        self.model = model
        self.gw = Gateway(provider, model)
        self.max_turns = max_turns
        self.history = []
        self.session = None
        self.cancel = threading.Event()

    def reset(self):
        self.history = []
        self.session = f"hermes-wake-{uuid.uuid4()}"

    def ask(self, text, on_delta, on_done, on_error):
        """Stream a reply on a worker thread: on_delta(text_so_far), on_done(text), on_error(message)."""
        if not self.session:
            self.reset()
        self.cancel.clear()
        self.history.append({"role": "user", "content": text})
        self.history = self.history[-self.max_turns * 2:]
        threading.Thread(target=self._run, args=(on_delta, on_done, on_error), daemon=True).start()

    def stop(self, wait=False):
        self.cancel.set()

    def _run(self, on_delta, on_done, on_error):
        if not self.gw.key:
            on_error(self.gw.no_key)
            return
        now = time.strftime("%A, %B %-d %Y, %-I:%M %p")
        req = self.gw.request({
            "stream": True,
            "max_tokens": 600,
            "messages": [{"role": "system", "content": SYSTEM.format(now=now)}, *self.history],
        }, self.session)
        name = NAMES[self.gw.last]
        raw = ""
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                for line in r:
                    if self.cancel.is_set():
                        return
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    try:
                        d = json.loads(line[5:])
                    except ValueError:
                        continue
                    delta = ((d.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                    if delta:
                        raw += delta
                        on_delta(plain(raw).strip())
        except urllib.error.HTTPError as e:
            detail = e.read(400).decode("utf-8", "replace")
            try:
                detail = json.loads(detail)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            self.history.pop()
            on_error(f"{name} {e.code}: {detail}")
            return
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            self.history.pop()
            on_error(f"Couldn't reach {name}: {e}")
            return
        text = plain(raw).strip()
        self.history.append({"role": "assistant", "content": text})
        on_done(text)
