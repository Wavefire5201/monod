"""Early end of turn: a finished sentence ends ~0.5 s after the speech instead of the full 1.2 s, and a
pause mid-sentence still waits for the rest, and a
request already under way when "Hey Mono" is confirmed isn't cut at its first gap. Needs the hex service. Run: .venv/bin/python tests/endpoint_test.py"""
import io
import json
import sys
import time
import wave
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine  # noqa: E402


def turn(name, early, wake="hermes", trigger=True):
    eng = engine.Engine(engine.parse_args(["--no-chat", "--speaker", "any", "--wake", wake,
                                           "--early-silence", str(early)]))
    with wave.open(str(ROOT / f"tests/wavs/{name}.wav")) as w:
        rate = w.getframerate()
        clip = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    clip = np.interp(np.arange(0, len(clip), rate / engine.SR), np.arange(len(clip)), clip).astype(np.float32)
    lead = np.zeros(engine.BLOCK * 3, np.float32)
    audio = np.concatenate([lead, clip, np.zeros(engine.SR * 3, np.float32)])
    buf = io.StringIO()
    if trigger:
        eng.cmds.put("trigger")
    t0 = time.time()
    with redirect_stdout(buf):
        for i in range(0, len(audio), engine.BLOCK):
            eng.feed(audio[i:i + engine.BLOCK])
            time.sleep(engine.BLOCK / engine.SR)
            if '"final"' in buf.getvalue():
                break
    final = next(json.loads(l) for l in buf.getvalue().splitlines() if '"final"' in l)
    return time.time() - t0 - (len(lead) + len(clip)) / engine.SR, final["text"]


fails = 0


def check(name, ok, detail):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + f"{name}  ({detail})")


slow, _ = turn("pos_ok", 0)
fast, text = turn("pos_ok", 0.2)
check("finished question ends early", fast < slow - 0.4 and "calendar" in text, f"{fast:+.2f}s vs {slow:+.2f}s, {text!r}")
_, text = turn("pause_mid", 0.2)
check("mid-sentence pause waits for the rest", "minutes" in text.lower(), repr(text))
_, text = turn("lat_fast_mono", 0.2, wake="mono", trigger=False)  # the wake is confirmed mid-request
check("request still being spoken at the wake is heard whole", "using" in text.lower(), repr(text))
print("FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
