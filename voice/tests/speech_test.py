"""Spoken replies without speakers or network: sentence cutting, the Speaker's stop/restart handling, and the
engine flow around it (follow-up opens after the last word; "Hey Mono" over the reply cuts it off and starts a
new turn; the reply's own words don't). The barge-in clip goes through hex.
Run: .venv/bin/python tests/speech_test.py"""

import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine  # noqa: E402
import speech  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))


def stream(text, first=True):
    got, used = [], 0
    for i in range(1, len(text) + 1):
        s, u = speech.segments(text[used:i], False, first and not got)
        used += u
        got += s
    return got + speech.segments(text[used:], True, first and not got)[0]


check(
    "first segment ends at a comma",
    stream("Mount Everest is the tallest mountain, at about 8.8 km. Yes.")
    == ["Mount Everest is the tallest mountain,", "at about 8.8 km.", "Yes."],
)
check(
    "abbreviations and decimals stay whole",
    stream("Dr. Smith measured 3.5 metres. Done.", first=False) == ["Dr. Smith measured 3.5 metres.", "Done."],
)
check("short opener isn't cut", stream("Sure, done.") == ["Sure, done."])
check(
    "speakable",
    speech.speakable("**Timer** set for Dec 12, 50% & on.") == "Timer set for December 12, 50 percent and on.",
)


class Sink:
    """Plays at real-time pace into a list."""

    writes = []

    def __init__(self, rate, device):
        pass

    def write(self, x):
        Sink.writes.append((time.monotonic(), len(x)))
        time.sleep(len(x) / speech.RATE)

    def close(self, drop=False):
        pass


sp = speech.Speaker(sink=Sink)
sp._model()
done = threading.Event()
sp.on_done = done.set
sp.feed("Let me check that for you. ")
time.sleep(0.3)
sp.feed("**You have** three events today.")  # the answer replaced the commentary; markdown in it
sp.feed("You have three events today.", final=True)
check("restart and markdown cleanup finish", done.wait(20) and not sp.speaking, sp.error)
spoken = sum(n for _, n in Sink.writes) / speech.RATE
check("both parts spoken once", 2.0 < spoken < 5.0, f"{spoken:.1f} s")

Sink.writes.clear()
sp.feed("This answer goes on for a while. It has several sentences. Nobody needs all of them. ")
time.sleep(0.8)
t = time.monotonic()
sp.stop()
time.sleep(0.3)
late = [w for w in Sink.writes if w[0] > t + 0.03]
check("stop cuts it off", not late and not sp.speaking, f"{len(late)} writes after stop")


# Engine flow with a fake brain.
class FakeChat:
    def __init__(self, reply):
        self.reply, self.stopped = reply, False

    def reset(self):
        pass

    def stop(self, wait=False):
        self.stopped = True

    def ask(self, text, on_delta, on_done, on_error):
        def run():
            for i in range(6, len(self.reply) + 1, 6):
                if self.stopped:
                    return
                on_delta(self.reply[:i])
                time.sleep(0.03)
            on_done(self.reply)

        threading.Thread(target=run, daemon=True).start()


def load(name):
    with wave.open(str(ROOT / f"tests/wavs/{name}.wav")) as w:
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    return np.interp(np.arange(0, len(x), rate / engine.SR), np.arange(len(x)), x).astype(np.float32)


def run(reply, audio=None, seconds=20.0, until=None):
    events = []
    engine.emit = lambda kind, **d: events.append((time.monotonic(), kind, d))
    eng = engine.Engine(engine.parse_args(["--no-chat", "--speaker", "any"]))
    eng.chat = FakeChat(reply)
    eng.speaker = speech.Speaker(sink=Sink)
    eng.speaker.on_done = lambda: eng.cmds.put("_spoken")
    eng.speaker.on_start = lambda: engine.emit("speaking")
    eng.speaker._model()
    eng.wake("typed")
    eng.ask("question")
    silence = np.zeros(engine.BLOCK, np.float32)
    pos = None
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        block = silence
        if audio is not None and pos is None and any(k == "speaking" for _, k, _ in events):
            pos = 0
        if pos is not None and pos < len(audio):
            block, pos = audio[pos : pos + engine.BLOCK], pos + engine.BLOCK
        eng.feed(block)
        time.sleep(engine.BLOCK / engine.SR)
        if until and until(eng, events):
            break
    eng.speaker.stop()
    return eng, events


Sink.writes.clear()
eng, ev = run(
    "Mount Everest is the tallest mountain above sea level. It is on the border of Nepal and China.",
    until=lambda e, ev: e.mode == "followup",
)
last_audio = Sink.writes[-1][0] if Sink.writes else 0
opened = next((t for t, k, d in ev if k == "state" and d.get("state") == "followup"), None)
check(
    "follow-up opens after the last word",
    opened is not None and opened >= last_audio - 0.05,
    f"opened {opened and opened - last_audio:+.2f} s vs last audio",
)

states = [(k, d.get("state")) for _, k, d in ev if k in ("reply_end", "state")]
names = [x[1] or x[0] for x in states]
check(
    "ring is held while speaking, then counts down",
    "reply_end" in names
    and "followup_pending" in names
    and names.count("followup") == 1
    and names.index("reply_end") < names.index("followup_pending") < names.index("followup"),
    names,
)
pend = next((t for t, k, d in ev if k == "state" and d.get("state") == "followup_pending"), None)
check(
    "held ring appears before the voice ends",
    pend is not None and opened is not None and pend < opened - 0.5,
    f"pending {pend and opened and opened - pend:.2f} s before followup",
)

# Its own words through the mic (no echo cancellation) must not count as "Hey Mono".
mount = load("neg_chat")
eng, ev = run("Sure. " + "That's a fun question to think about. " * 4, audio=mount, seconds=10)
check("other speech while it talks doesn't interrupt", not eng.chat.stopped, f"mode {eng.mode}")

eng, ev = run(
    "Here is a long answer. " * 12,
    audio=load("pos_mono"),
    seconds=14,
    until=lambda e, ev: any(k == "final" for _, k, _ in ev),
)
kinds = [k for _, k, _ in ev]
final = next((d.get("text") for _, k, d in ev if k == "final"), None)
check(
    '"Hey Mono" over the reply interrupts',
    eng.chat.stopped and "listen" in kinds and final and "call mom" in final.lower(),
    f"kinds {kinds[-8:]}, final {final!r}",
)

print("PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
