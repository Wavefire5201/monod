"""TV mirror gating: with --mirror-when screen-off, a conversation reaches the TV only while every desktop
monitor is asleep. Run: .venv/bin/python tests/mirror_test.py"""

import contextlib
import io
import json
import queue
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import engine  # noqa: E402

real_screens_off = engine.screens_off
fails = 0


def run(screen_at, events, when="screen-off"):
    """Emit events; screen_at maps the n-th wake/listen to whether the screen is off then."""
    engine._mirror = queue.Queue()
    engine._mirror_when = when
    engine._mirror_live = False
    engine._mirror_level_at = 0.0
    turns = iter(screen_at)
    engine.screens_off = lambda: next(turns)
    with contextlib.redirect_stdout(io.StringIO()):
        for kind, data in events:
            engine.emit(kind, **data)
    out = []
    while not engine._mirror.empty():
        out.append(json.loads(engine._mirror.get())["type"])
    return out


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"\n     got  {got}\n     want {want}"))


convo = [
    ("ready", {}),
    ("wake", {"keyword": "hey_hermes"}),
    ("level", {"rms": 0.02}),
    ("level", {"rms": 0.03}),
    ("partial", {"text": "hi"}),
    ("final", {"text": "hi", "cancelled": False}),
    ("reply_end", {"text": "Hello."}),
    ("state", {"state": "followup", "window": 6}),
    ("end", {}),
    ("state", {"state": "idle"}),
]

check("screen on: nothing but ready", run([False], convo), ["ready"])
check(
    "screen off: the conversation, levels throttled, nothing after end",
    run([True], convo),
    ["ready", "wake", "level", "partial", "final", "reply_end", "state", "end"],
)
check("always: mirrors with the screen on", run([False], convo, when="always")[:3], ["ready", "wake", "level"])

turn2 = [
    ("wake", {"keyword": "hey_hermes"}),
    ("reply_end", {"text": "One."}),
    ("listen", {}),
    ("partial", {"text": "two"}),
    ("end", {}),
]
check("screen wakes mid-conversation: the TV is told it ended", run([True, False], turn2), ["wake", "reply_end", "end"])
check(
    "screen sleeps mid-conversation: the TV joins at that turn", run([False, True], turn2), ["listen", "partial", "end"]
)


engine.screens_off = real_screens_off
real_run = subprocess.run


def fake_run(json_out):
    return lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=json_out)


subprocess.run = fake_run('[{"name": "DP-1", "dpmsStatus": false}, {"name": "HDMI-A-1", "dpmsStatus": false}]')
check("every monitor asleep = off", engine.screens_off(), True)
subprocess.run = fake_run('[{"name": "DP-1", "dpmsStatus": false}, {"name": "HDMI-A-1", "dpmsStatus": true}]')
check("one monitor awake = on", engine.screens_off(), False)
subprocess.run = fake_run("not json")
check("unreadable hyprctl output counts as on", engine.screens_off(), False)


def boom(*a, **k):
    raise FileNotFoundError("hyprctl")


subprocess.run = boom
check("no hyprctl counts as on", engine.screens_off(), False)
subprocess.run = real_run

print("FAIL" if fails else "PASS", f"({fails} failed)" if fails else "")
sys.exit(1 if fails else 0)
