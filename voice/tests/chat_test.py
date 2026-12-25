"""End to end against mono (monod over $MONO_SOCKET): a typed question, a streamed reply, then a spoken follow-up
clip played into the follow-up window and a second reply, then the window closing. Needs the hex service and a monod.
Point MONO_SOCKET at a throwaway monod, never the live one.
Run: .venv/bin/python tests/chat_test.py [--clip pos|neg_chat|...]
The clip "pos" asks for a reminder, a local timer (a mono-timer-* systemd user unit), which the test stops
afterwards without asking the model."""

import io
import json
import subprocess
import sys
import time
import wave
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine  # noqa: E402

argv = sys.argv[1:]
if "--voice-device" not in argv:  # the spoken reply goes to WAVs, not the speakers
    import tempfile

    VOICE_DIR = tempfile.mkdtemp(prefix="mono-voice-")
    argv += ["--voice-device", f"file:{VOICE_DIR}/reply"]
clip_name = None
if "--clip" in argv:
    i = argv.index("--clip")
    clip_name = argv[i + 1]
    del argv[i : i + 2]
buf = io.StringIO()
eng = engine.Engine(engine.parse_args(["--speaker", "any", *argv]))
clip_name = clip_name or ("pos_mono" if eng.tx.phrase.name == "mono" else "pos")
print(f"brain: {eng.brain_label}, follow-up clip: {clip_name}")
with wave.open(str(ROOT / f"tests/wavs/{clip_name}.wav")) as w:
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
            block = clip[pos : pos + engine.BLOCK]
            pos += engine.BLOCK
        eng.feed(block)
        time.sleep(engine.BLOCK / engine.SR)
        if '"type": "end"' in buf.getvalue():
            break

if eng.chat:
    eng.chat.stop(wait=True)  # never leave a mono run going after the test
if clip_name.startswith("pos"):  # the clip may have set a timer: stop it so it never announces
    listed = subprocess.run(
        ["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend", "mono-timer-*"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    ).stdout
    for unit in [line.split()[0] for line in listed.splitlines() if line.strip()]:
        subprocess.run(["systemctl", "--user", "stop", unit], timeout=10, check=False)
        print(f"  stopped {unit}")
events = [json.loads(l) for l in buf.getvalue().splitlines()]
kinds = [
    e["type"] if e["type"] != "state" else "state:" + e["state"]
    for e in events
    if e["type"] not in ("level", "reply", "partial")
]
print(" → ".join(kinds))
for e in events:
    if e["type"] in ("final", "reply_end", "reply_error", "tool", "approval"):
        print(f"  {e['type']}: {e.get('text') or e.get('message') or e.get('label')!r}")
replies = [e for e in events if e["type"] == "reply"]
print(f"  streamed updates: {len(replies)}")
if "VOICE_DIR" in globals():
    for f in sorted(Path(VOICE_DIR).glob("*.wav")):
        with wave.open(str(f)) as w:
            print(f"  voice: {f} ({w.getnframes() / w.getframerate():.1f} s)")
ok = sum(e["type"] == "reply_end" for e in events) == 2 and events[-1]["type"] in ("end", "state")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
