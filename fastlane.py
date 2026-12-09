"""Fast lane: desktop requests answered on this machine instead of by Hermes on davinci.

A turn that sounds like a desktop request (volume, media, RAM, timers, ...) goes to an OpenCode Go model
with a handful of local tools: one model call to pick the tool, a few ms to run it, one more to phrase
the answer. Anything the tools can't do is handed back with hand_to_hermes, so a wrong guess only costs
one fast model call.
"""

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

from chat import endpoint, plain

DESKTOP = re.compile(
    r"\b(volume|louder|quieter|softer|mute|unmute|pause|unpause|resume|skip|next (song|track)|previous (song|track)"
    r"|go back a (song|track)|playing|song|music|ram|memory|cpu|gpu|vram|disk|storage|uptime"
    r"|system status|how'?s my (computer|pc|machine|system)|timer|remind me in|what time)\b", re.I)

SYSTEM = """You are Hermes, a voice assistant, answering a desktop request on the user's Linux desktop (galileo).
Their words come through speech-to-text. Use your tools for anything about this computer: never guess numbers.
Reply in one short plain sentence: no markdown, no lists, no emoji. Round numbers the way a person would say them.
Call every tool you need in one go. If the tools can't do what was asked, or it isn't about this computer,
call hand_to_hermes instead of answering.
It is {now}.{earlier}"""


def fn(name, description, props=None, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props or {}, "required": list(required)}}}


TOOLS = [
    fn("system_status", "RAM, swap, CPU load, GPU use and VRAM, root disk space and uptime of this computer."),
    fn("set_volume", "Change the speaker volume. Give exactly one of percent (absolute, 0-100) or change (relative, e.g. -10).",
       {"percent": {"type": "integer"}, "change": {"type": "integer"}}),
    fn("mute", "Mute or unmute the speakers.", {"muted": {"type": "boolean"}}, ["muted"]),
    fn("media", "Control or inspect the media player: status (what's playing and the volume), play, pause, toggle, next, previous.",
       {"action": {"type": "string", "enum": ["status", "play", "pause", "toggle", "next", "previous"]}}, ["action"]),
    fn("set_timer", "Start a timer that pops up a desktop notification when it ends.",
       {"seconds": {"type": "integer"}, "label": {"type": "string"}}, ["seconds"]),
    fn("hand_to_hermes", "Pass the request to the full Hermes agent (web, files, memory, messages, anything else)."),
]

LABELS = {"system_status": "Checking the system", "set_volume": "Setting the volume", "mute": "Setting the volume",
          "media": "Checking the music", "set_timer": "Setting a timer"}


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gib(kb):
    return round(kb / 1048576, 1)


def system_status():
    mem = {k: int(v.split()[0]) for k, v in (l.split(":", 1) for l in open("/proc/meminfo"))}
    out = {"ram_total_gib": gib(mem["MemTotal"]), "ram_used_gib": gib(mem["MemTotal"] - mem["MemAvailable"]),
           "ram_available_gib": gib(mem["MemAvailable"]), "swap_used_gib": gib(mem["SwapTotal"] - mem["SwapFree"]),
           "cpu_load_1min": os.getloadavg()[0], "cpu_cores": os.cpu_count()}
    du = shutil.disk_usage("/")
    out["root_disk_free_gib"] = round(du.free / 2**30)
    out["root_disk_used_percent"] = round(100 * du.used / du.total)
    out["uptime_hours"] = round(float(open("/proc/uptime").read().split()[0]) / 3600, 1)
    for card in sorted(os.listdir("/sys/class/drm")):
        dev = f"/sys/class/drm/{card}/device"
        try:
            out["gpu_busy_percent"] = int(open(f"{dev}/gpu_busy_percent").read())
            used, total = (int(open(f"{dev}/mem_info_vram_{k}").read()) for k in ("used", "total"))
            out["vram_used_gib"], out["vram_total_gib"] = round(used / 2**30, 1), round(total / 2**30, 1)
            break
        except (OSError, ValueError):
            continue
    return out


def volume():
    v = sh("wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@")  # "Volume: 0.50 [MUTED]"
    m = re.search(r"([\d.]+)", v)
    return {"volume_percent": round(float(m.group(1)) * 100) if m else None, "muted": "MUTED" in v}


def set_volume(percent=None, change=None):
    if percent is not None:
        arg = f"{max(0, min(100, percent))}%"
    elif change:
        arg = f"{abs(change)}%{'+' if change > 0 else '-'}"
    else:
        return {"error": "give percent or change"}
    sh("wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", arg)
    return volume()


def mute(muted):
    sh("wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1" if muted else "0")
    return volume()


def media(action):
    verbs = {"play": "play", "pause": "pause", "toggle": "play-pause", "next": "next", "previous": "previous"}
    if action in verbs:
        sh("playerctl", verbs[action])
        time.sleep(0.15)  # let the player report its new state
    status = sh("playerctl", "status") or "nothing playing"
    meta = sh("playerctl", "metadata", "--format", "{{artist}}|{{title}}|{{playerName}}")
    artist, title, player = (meta.split("|") + ["", "", ""])[:3]
    return {"status": status, "artist": artist, "title": title, "player": player, **volume()}


def set_timer(seconds, label=""):
    label = (label or "Timer").strip()[:60]
    unit = f"hermes-timer-{time.time_ns()}"
    sh("systemd-run", "--user", f"--unit={unit}", f"--on-active={int(seconds)}", "--timer-property=AccuracySec=1s",
       "notify-send", "-u", "critical", "-a", "Hermes", label, "Time's up.")
    return {"started": True, "seconds": int(seconds), "label": label, "unit": unit}


def spoken_time(seconds):
    s = int(seconds)
    parts = [(s // 3600, "hour"), (s % 3600 // 60, "minute"), (s % 60, "second")]
    words = [f"{n} {unit}{'s' if n != 1 else ''}" for n, unit in parts if n]
    return " and ".join(words) or "0 seconds"


def said(name, args, result):
    """What an action tool did, in words: actions need no second model call to be phrased.
    None for anything whose answer depends on what was found (status, what's playing)."""
    if name == "set_volume" and result.get("volume_percent") is not None:
        return f"Volume's at {result['volume_percent']} percent."
    if name == "mute":
        return "Muted." if result.get("muted") else "Unmuted."
    if name == "set_timer" and result.get("started"):
        label = result.get("label") or "Timer"
        what = "Timer" if label.lower() == "timer" else f"Timer for {label}"
        return f"{what} set for {spoken_time(result['seconds'])}."
    if name == "media":
        action = args.get("action")
        song = f"{result['title']} by {result['artist']}" if result.get("title") and result.get("artist") else result.get("title")
        if action in ("next", "previous"):
            return f"Now playing {song}." if song else ("Skipped." if action == "next" else "Went back.")
        if action in ("play", "pause", "toggle"):
            return "Paused." if result.get("status") == "Paused" else "Playing." if result.get("status") == "Playing" else None
    return None


RUN = {"system_status": system_status, "set_volume": set_volume, "mute": mute, "media": media, "set_timer": set_timer}


class FastLane:
    def __init__(self, model, provider="go"):
        self.model = model
        self.url, self.key, _ = endpoint(provider)

    def _stream(self, messages, session, cancel, on_delta, must_use_tool=False):
        """One model call; returns (text, tool_calls)."""
        req = urllib.request.Request(self.url, json.dumps({
            "model": self.model, "stream": True, "max_tokens": 300, "tools": TOOLS, "messages": messages,
            "tool_choice": "required" if must_use_tool else "auto",
        }).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}",
                      "User-Agent": "hermes-wake/0.1", "x-opencode-session": session})
        raw, calls = "", {}
        with urllib.request.urlopen(req, timeout=30) as r:
            for line in r:
                if cancel.is_set():
                    return None, None
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                try:
                    delta = (json.loads(line[5:]).get("choices") or [{}])[0].get("delta") or {}
                except ValueError:
                    continue
                for tc in delta.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    c["id"] = tc.get("id") or c["id"]
                    c["name"] += (tc.get("function") or {}).get("name") or ""
                    c["args"] += (tc.get("function") or {}).get("arguments") or ""
                if delta.get("content") and not calls:
                    raw += delta["content"]
                    if plain(raw).strip():
                        on_delta(plain(raw).strip())
        return raw, [calls[i] for i in sorted(calls)]

    def run(self, text, history, session, cancel, on_delta, on_tool):
        """Blocking. Returns the answer, or None when the request belongs to Hermes. Raises on network errors."""
        if not self.key:
            return None
        now = time.strftime("%A, %B %-d %Y, %-I:%M %p")
        # Earlier turns go in as a transcript: replayed as chat turns without their tool calls, some models
        # decide those answers were made up and apologise for them, or go quiet.
        earlier = "".join(f"\n{t['role']}: {t['content']}" for t in history[-8:])
        if earlier:
            earlier = "\n\nThe conversation so far (already answered, with tools where needed):" + earlier
        messages = [{"role": "system", "content": SYSTEM.format(now=now, earlier=earlier)},
                    {"role": "user", "content": text}]
        acted = False
        raw = ""
        for round in range(3):
            # Round one must pick a tool or hand off: a desktop answer without a tool is a guess.
            raw, calls = self._stream(messages, session, cancel, on_delta, must_use_tool=round == 0)
            if raw is None:
                return ""
            if not calls:
                if plain(raw).strip():
                    return plain(raw).strip()
                if not acted:
                    return None
                if round < 2:
                    continue  # tools ran but the model went quiet: ask once more
                return "Done."  # never hand an action that already happened to Hermes to do again
            if any(c["name"] == "hand_to_hermes" or c["name"] not in RUN for c in calls):
                return None
            messages.append({"role": "assistant", "content": raw or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                for c in calls]})
            acted = True
            plain_words = []
            for c in calls:
                on_tool(LABELS.get(c["name"], "Working"), c["name"])
                try:
                    args = json.loads(c["args"] or "{}")
                    result = RUN[c["name"]](**args)
                except (TypeError, ValueError) as e:
                    args, result = {}, {"error": str(e)}
                plain_words.append(said(c["name"], args, result) if isinstance(result, dict) else None)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
            if all(plain_words):  # only actions, all done: say so without another model call
                text = " ".join(plain_words)
                on_delta(text)
                return text
        return plain(raw or "").strip() or None


class Router:
    """The engine's brain: desktop-sounding turns try the fast lane first, everything else goes to Hermes.
    Same shape as HermesAgent (reset/ask/stop/answer/history, on_tool/on_approval)."""

    def __init__(self, hermes, model, provider="go"):
        self.hermes = hermes
        self.fast = FastLane(model, provider)
        self.label = hermes.label
        self.turns = []  # the whole conversation, both lanes, for context
        self.unsynced = []  # fast-lane turns Hermes hasn't been told about
        self.cancel = threading.Event()
        self.on_tool = lambda label, detail: None
        self.on_approval = lambda question, event: None
        self.last_lane = None

    @property
    def history(self):
        return self.turns

    @property
    def pending(self):
        return self.hermes.pending

    def reset(self):
        self.stop()
        self.turns = []
        self.unsynced = []
        self.hermes.reset()

    def stop(self, wait=False):
        self.cancel.set()
        self.hermes.stop(wait)

    def answer(self, choice):
        return self.hermes.answer(choice)

    def ask(self, text, on_delta, on_done, on_error):
        self.cancel = threading.Event()
        self.hermes.on_tool, self.hermes.on_approval = self.on_tool, self.on_approval
        if DESKTOP.search(text) and self.fast.key:
            threading.Thread(target=self._fast, args=(text, self.cancel, on_delta, on_done, on_error), daemon=True).start()
        else:
            self._hermes(text, on_delta, on_done, on_error)

    def _fast(self, text, cancel, on_delta, on_done, on_error):
        try:
            out = self.fast.run(text, self.turns, self.hermes.session or "hermes-wake", cancel, on_delta, self.on_tool)
        except (urllib.error.URLError, TimeoutError, OSError):
            out = None  # the fast lane is an optimisation; Hermes still gets the turn
        if cancel.is_set():
            return
        if out is None:
            self._hermes(text, on_delta, on_done, on_error)
            return
        self.last_lane = "fast"
        turn = [{"role": "user", "content": text}, {"role": "assistant", "content": out}]
        self.turns += turn
        self.unsynced += turn
        on_done(out)

    def _hermes(self, text, on_delta, on_done, on_error):
        self.last_lane = "hermes"
        # Hermes didn't see the fast-lane turns; tell it what happened since its last turn.
        context = "\n".join(f"{t['role']}: {t['content']}" for t in self.unsynced[-8:])
        self.unsynced = []

        def done(out):
            self.turns += [{"role": "user", "content": text}, {"role": "assistant", "content": out}]
            on_done(out)

        self.hermes.ask(text, on_delta, done, on_error, context=context)
