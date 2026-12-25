"""MonoBrain against a fake monod on a unix socket in a tempdir (no real monod, no audio).
Run: .venv/bin/python tests/monobrain_test.py"""

import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import monobrain  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))


def until(cond, t=2.0):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return bool(cond())


class Fake:
    """Accepts connections, records every message, and sends what the test tells it to."""

    def __init__(self, path):
        self.path = path
        self.got = []
        self.conns = []
        self.srv = socket.socket(socket.AF_UNIX)
        self.srv.bind(path)
        self.srv.listen(4)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            self.conns.append(c)
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        buf = b""
        while True:
            try:
                d = c.recv(65536)
            except OSError:
                return
            if not d:
                return
            buf += d
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.got.append(json.loads(line))

    def send(self, msg, v=1, raw=None):
        self.conns[-1].sendall(raw if raw is not None else (json.dumps({"v": v, **msg}) + "\n").encode())

    def drop(self):
        for c in self.conns:
            try:
                c.shutdown(socket.SHUT_RDWR)  # wakes a recv blocked in another thread, as a process exit would
            except OSError:
                pass
            c.close()
        self.conns.clear()

    def types(self):
        return [m["type"] for m in self.got]

    def close(self):
        self.srv.close()
        self.drop()


class Rec:
    def __init__(self, brain):
        self.deltas, self.dones, self.errors, self.tools, self.approvals = [], [], [], [], []
        self.displays, self.announces = [], []
        brain.on_tool = lambda label, detail: self.tools.append((label, detail))
        brain.on_approval = lambda q, ev: self.approvals.append(q)
        brain.on_display = lambda kind, ref: self.displays.append((kind, ref))
        brain.on_announce = self.announces.append
        self.args = (self.deltas.append, self.dones.append, self.errors.append)


tmp = tempfile.mkdtemp(prefix="monobrain-")
os.environ["MONO_SOCKET"] = os.path.join(tmp, "mono.sock")

# no socket: a speakable error
b = monobrain.MonoBrain()
r = Rec(b)
b.ask("hi", *r.args)
check("no socket -> on_error", r.errors == ["mono isn't running."], r.errors)
b.close()

fake = Fake(os.environ["MONO_SOCKET"])
b = monobrain.MonoBrain()
r = Rec(b)
check("connects at construction, before any ask", until(lambda: fake.types() == ["hello"]), fake.got)
check("history empty before a turn", not b.history)
b.ask("what time is it", *r.args)
check("history still empty while the first turn runs", until(lambda: len(fake.got) >= 2) and not b.history, b.history)
check(
    "hello is the first message",
    until(lambda: len(fake.got) >= 2)
    and fake.got[0]["type"] == "hello"
    and fake.got[0]["v"] == 1
    and fake.got[1]["type"] == "ask",
    fake.got,
)
ask = fake.got[1]
check(
    "ask fields",
    ask["text"] == "what time is it" and ask["source"] == "voice" and ask["conv"] == b.conv and ask["v"] == 1,
    ask,
)
conv = ask["conv"]
fake.send({"type": "delta", "conv": conv, "text": "It's"})
fake.send({"type": "delta", "conv": conv, "text": "It's three"})
fake.send({"type": "future_thing", "conv": conv, "x": 1})
fake.send({"type": "tool", "conv": conv, "label": "Checking", "detail": "clock"})
fake.send({"type": "display", "conv": conv, "kind": "image", "ref": "/tmp/x.png"})
fake.send({"type": "done", "conv": conv, "text": "It's three o'clock.", "served_by": "fast", "timings": {}})
check("done delivered", until(lambda: r.dones), r.dones)
check(
    "deltas arrive cumulative, unknown type ignored",
    r.deltas == ["It's", "It's three"] and not r.errors,
    (r.deltas, r.errors),
)
check("tool and display forwarded", r.tools == [("Checking", "clock")] and r.displays == [("image", "/tmp/x.png")])
check("done text and history", r.dones == ["It's three o'clock."] and len(b.history) == 2, b.history)

# reset after a turn sends end for the old conv, then uses a new one
b.reset()
check(
    "reset sends end for the old conv",
    until(lambda: "end" in fake.types()) and fake.got[-1] == {"v": 1, "type": "end", "conv": conv},
    fake.got[-1],
)
check("reset starts a fresh conv", b.conv != conv and not b.history)
n = len(fake.got)
b.reset()
time.sleep(0.05)
check("reset with no turns sends nothing", len(fake.got) == n)

# confirm and answer
b.ask("close the window", *r.args)
until(lambda: fake.got[-1]["type"] == "ask")
conv2 = b.conv
check("answer with nothing pending is False", b.answer(True) is False)
fake.send({"type": "confirm", "conv": conv2, "confirm_id": 7, "question": "Close it?"})
check("confirm -> on_approval", until(lambda: r.approvals) and r.approvals == ["Close it? Say yes or no."], r.approvals)
check(
    "answer(True) sends yes",
    b.answer(True) is True
    and until(lambda: fake.got[-1]["type"] == "answer")
    and fake.got[-1] == {"v": 1, "type": "answer", "conv": conv2, "confirm_id": 7, "yes": True},
    fake.got[-1],
)
check("answer clears pending", b.answer(True) is False)
fake.send({"type": "confirm", "conv": conv2, "confirm_id": 8, "question": "Quit it? Say yes or no."})
until(lambda: len(r.approvals) == 2)
check("suffix not doubled", r.approvals[1] == "Quit it? Say yes or no.", r.approvals)
n = len(fake.got)
check(
    "answer('deny') sends no",
    b.answer("deny")
    and until(lambda: len(fake.got) > n)
    and fake.got[-1]["yes"] is False
    and fake.got[-1]["confirm_id"] == 8,
    fake.got[-1],
)

# stop: cancel, and late events never reach the callbacks
r.deltas.clear(), r.dones.clear()
b.stop()
check(
    "stop sends cancel for the conv",
    until(lambda: fake.got[-1]["type"] == "cancel") and fake.got[-1]["conv"] == conv2,
    fake.got[-1],
)
fake.send({"type": "delta", "conv": conv2, "text": "late"})
fake.send({"type": "done", "conv": conv2, "text": "late", "served_by": "local", "timings": {}})
time.sleep(0.15)
check("late delta/done after stop suppressed", not r.deltas and not r.dones, (r.deltas, r.dones))
n = len(fake.got)
b.stop()
time.sleep(0.05)
check("stop while idle sends nothing", len(fake.got) == n)

# announce while idle
fake.send({"type": "announce", "text": "Timer is done."})
check("announce -> on_announce", until(lambda: r.announces == ["Timer is done."]), r.announces)

# error for the turn
b.ask("boom", *r.args)
until(lambda: fake.got[-1]["type"] == "ask")
fake.send({"type": "error", "conv": b.conv, "message": "Sorry, that failed."})
check("error -> on_error", until(lambda: "Sorry, that failed." in r.errors), r.errors)

# reconnect after the server drops (a mid-turn drop errors the turn, the next ask reconnects)
b.ask("again", *r.args)
until(lambda: fake.got[-1]["type"] == "ask")
r.errors.clear()
fake.drop()
check("drop mid-turn -> on_error", until(lambda: r.errors == ["mono went away."]), r.errors)
hellos = fake.types().count("hello")
r.dones.clear()
b.ask("back", *r.args)
check(
    "reconnects on the next ask with a new hello",
    until(
        lambda: (
            fake.types().count("hello") == hellos + 1
            and fake.got[-1]["type"] == "ask"
            and fake.got[-1]["text"] == "back"
        )
    ),
    fake.got[-3:],
)
fake.send({"type": "done", "conv": b.conv, "text": "ok", "served_by": "cpa", "timings": {}})
check("works after reconnect", until(lambda: r.dones == ["ok"]), r.dones)

# protocol version mismatch
b.ask("v2", *r.args)
until(lambda: fake.got[-1]["type"] == "ask")
r.errors.clear()
fake.send({"type": "delta", "conv": b.conv, "text": "x"}, v=2)
check("v mismatch -> newer protocol error", until(lambda: r.errors == ["mono speaks a newer protocol."]), r.errors)

# oversize line drops the connection
b2 = monobrain.MonoBrain()
r2 = Rec(b2)
b2.ask("big", *r2.args)
until(lambda: fake.got[-1]["type"] == "ask" and fake.got[-1]["text"] == "big")
fake.send(None, raw=b"x" * (monobrain.MAX_LINE + 10) + b"\n")
check(
    "oversize line drops the connection",
    until(lambda: r2.errors == ["mono went away."]) and b2._sock is None,
    r2.errors,
)

# a reader thread whose socket was already replaced must not touch the current turn
b2.close()
b.ask("current", *r.args)
until(lambda: fake.got[-1]["type"] == "ask" and fake.got[-1]["text"] == "current")
r.errors.clear()
stale, other = socket.socketpair()
other.close()
b._read(stale)  # EOF on a socket that is not b._sock
check("stale reader leaves the live turn alone", b._turn is not None and not r.errors and b._sock is not None, r.errors)
fake.send({"type": "done", "conv": b.conv, "text": "still here", "served_by": "local", "timings": {}})
check("live turn still completes", until(lambda: "still here" in r.dones), r.dones)

# announces reach an idle brain after monod restarts, with no ask in between
b.close()
b4 = monobrain.MonoBrain()
r4 = Rec(b4)
check("b4 connects on its own", until(lambda: fake.types().count("hello") >= 1 and len(fake.conns) >= 1))
path = os.environ["MONO_SOCKET"]
fake.close()
os.unlink(path)
time.sleep(0.2)
fake = Fake(path)
check(
    "reconnects within ~3 s of monod coming back", until(lambda: fake.types() == ["hello"], t=5), (fake.got, b4._sock)
)
fake.send({"type": "announce", "text": "Tea is done."})
check(
    "announce after restart -> on_announce without an ask",
    until(lambda: r4.announces == ["Tea is done."]),
    r4.announces,
)
b4.close()
check("close drops the socket and stops reconnecting", b4._sock is None)

# connect to a path that exists but nobody listens on
dead = os.path.join(tmp, "dead.sock")
socket.socket(socket.AF_UNIX).bind(dead)
os.environ["MONO_SOCKET"] = dead
b3 = monobrain.MonoBrain()
r3 = Rec(b3)
b3.ask("hi", *r3.args)
check("refused socket -> on_error", r3.errors == ["mono isn't running."], r3.errors)

# default path from XDG_RUNTIME_DIR
del os.environ["MONO_SOCKET"]
os.environ["XDG_RUNTIME_DIR"] = "/run/x"
check("default socket path", monobrain.socket_path() == "/run/x/mono/mono.sock")

# engine glue: an announce is spoken and shown when idle, and the latest waits for idle when busy
import io  # noqa: E402
from contextlib import redirect_stderr, redirect_stdout  # noqa: E402

import engine  # noqa: E402

eng = engine.Engine.__new__(engine.Engine)
eng.queued_announce, eng.reply_text, eng.mode = None, "", "idle"
said = []
eng.say = lambda text, final=False: said.append(text)
eng.cmds = __import__("queue").Queue()
eng.speaker = None
out = io.StringIO()
with redirect_stdout(out):
    eng.command("_announce Timer is done.")
    spoke = list(said)
    eng.mode = "thinking"
    eng.command("_announce first")
    eng.command("_announce second")
    held = (eng.queued_announce, list(said))
    eng.set_mode("idle")
check("idle announce is spoken", spoke == ["Timer is done."])
check("busy announce is held, latest wins", held == ("second", ["Timer is done."]), held)
check("queued announce re-queued on idle", eng.cmds.get_nowait() == "_announce second")
events = [json.loads(line) for line in out.getvalue().splitlines()]
check("announce event emitted", {"type": "announce", "text": "Timer is done."} in events, events)

from monobrain import yes_or_no  # noqa: E402

for text, want in [
    ("yes", "once"),
    ("go ahead", "once"),
    ("no", "deny"),
    ("wait", "deny"),
    ("yes but not that", "deny"),
    ("maybe", None),
    ("", None),
]:
    check(f"yes_or_no({text!r}) = {want}", yes_or_no(text) == want, yes_or_no(text))

for old in (["--brain", "mono"], ["--llm", "cpa"], ["--no-fast-lane"], ["--chat-model", "x"], ["--fast-model", "x"]):
    try:
        with redirect_stderr(io.StringIO()):
            engine.parse_args(old)
        check(f"{old[0]} is rejected", False)
    except SystemExit as e:
        check(f"{old[0]} is rejected", e.code == 2, e.code)

e2 = engine.Engine.__new__(engine.Engine)
e2.cmds = __import__("queue").Queue()
check("no chat -> no brain", e2.make_brain(engine.parse_args(["--no-chat"])) == (None, ""))
check("--file -> no brain", e2.make_brain(engine.parse_args(["--file", "x.wav"])) == (None, ""))
os.environ["MONO_SOCKET"] = dead
brain, label = e2.make_brain(engine.parse_args([]))
check("chat -> mono", isinstance(brain, monobrain.MonoBrain) and label == "mono", label)
brain.stop()
ROOT = Path(__file__).resolve().parent.parent
check("removed brains are gone", not any((ROOT / f).exists() for f in ("agent.py", "chat.py", "fast" + "lane.py")))

fake.close()
print("FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
