"""End to end against OpenCode Go: a typed question, a streamed reply, then a spoken follow-up
(tests/wavs/pos.wav played into the follow-up window) and a second reply, then the window closing.
Needs the hex service and network. Run: .venv/bin/python tests/chat_test.py"""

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

buf = io.StringIO()
eng = engine.Engine(engine.parse_args([]))
with wave.open(str(ROOT / "tests/wavs/pos.wav")) as w:
    rate = w.getframerate()
    clip = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
clip = np.interp(np.arange(0, len(clip), rate / engine.SR), np.arange(len(clip)), clip).astype(np.float32)

eng.cmds.put("ask In one short sentence: what is the tallest mountain on Earth?")
silence = np.zeros(engine.BLOCK, np.float32)
played = False
pos = 0
t0 = time.time()
with redirect_stdout(buf):
    while time.time() - t0 < 60:
        block = silence
        if eng.mode == "followup" and not played:
            played = True
            pos = 0
        if played and pos < len(clip):
            block = clip[pos:pos + engine.BLOCK]
            pos += engine.BLOCK
        eng.feed(block)
        time.sleep(engine.BLOCK / engine.SR)
        if '"type": "end"' in buf.getvalue():
            break

events = [json.loads(l) for l in buf.getvalue().splitlines()]
kinds = [e["type"] if e["type"] != "state" else "state:" + e["state"] for e in events if e["type"] not in ("level", "reply", "partial")]
print(" → ".join(kinds))
for e in events:
    if e["type"] in ("final", "reply_end", "reply_error"):
        print(f'  {e["type"]}: {e.get("text") or e.get("message")!r}')
replies = [e for e in events if e["type"] == "reply"]
print(f"  streamed updates: {len(replies)}")
ok = sum(e["type"] == "reply_end" for e in events) == 2 and events[-1]["type"] in ("end", "state")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
