"""Where the time goes in a voice turn: a clip with the wake phrase (default "Hey Mono") and a question is played in real time,
and every engine event is stamped relative to the moment the speech ended. Needs hex and the network.
Run: .venv/bin/python tests/latency.py [--brain hermes|opencode|mono] [clip ...]   (clips: lat_ask_mono lat_fast_mono; with --wake hermes: lat_ask lat_fast)"""
import io
import json
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine  # noqa: E402


class Stamp(io.TextIOBase):
    """stdout that keeps (time, event) for every JSON line the engine emits."""

    def __init__(self):
        self.events, self.part = [], ""

    def write(self, s):
        self.part += s
        while "\n" in self.part:
            line, self.part = self.part.split("\n", 1)
            try:
                self.events.append((time.monotonic(), json.loads(line)))
            except ValueError:
                pass
        return len(s)


def load(name):
    with wave.open(str(ROOT / f"tests/wavs/{name}.wav")) as w:
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    return np.interp(np.arange(0, len(x), rate / engine.SR), np.arange(len(x)), x).astype(np.float32)


def run(argv, name):
    clip = load(name)
    loud = np.flatnonzero(np.abs(clip) > 0.02)
    lead = np.zeros(engine.SR // 2, np.float32)
    audio = np.concatenate([lead, clip, np.zeros(engine.SR * 12, np.float32)])
    speech_end = (len(lead) + loud[-1]) / engine.SR
    out = Stamp()
    real = sys.stdout
    sys.stdout = out
    eng = engine.Engine(engine.parse_args(["--speaker", "any", *argv]))
    t0 = time.monotonic()
    try:
        for i in range(0, len(audio), engine.BLOCK):
            eng.feed(audio[i:i + engine.BLOCK])
            time.sleep(max(0, t0 + (i + engine.BLOCK) / engine.SR - time.monotonic()))
            ended = [t for t, e in out.events if e["type"] in ("reply_end", "reply_error")]
            spoke = not eng.speaker or any(e["type"] == "speaking" for _, e in out.events)
            if ended and (spoke or time.monotonic() - ended[0] > 3):
                break
    finally:
        if eng.chat:
            eng.chat.stop(wait=True)
        sys.stdout = real
    end = t0 + speech_end
    seen = set()
    print(f"{name}  (brain {eng.brain_label})" + (f"  voice error: {eng.speaker.error}" if eng.speaker and eng.speaker.error else ""))
    for t, e in out.events:
        k = e["type"] if e["type"] != "state" else "state:" + e["state"]
        if k in seen or k in ("level", "partial"):
            continue
        seen.add(k)
        detail = e.get("text") or e.get("keyword") or e.get("label") or e.get("message") or ""
        print(f"  {t - end:+6.2f}s  {k:18} {str(detail)[:70]}")


if __name__ == "__main__":
    args = sys.argv[1:]
    sfx = "" if "--wake" in args and args[args.index("--wake") + 1] == "hermes" else "_mono"  # "Hey Hermes" clips: --wake hermes
    clips = [a for a in args if a.startswith("lat_")] or [f"lat_ask{sfx}", f"lat_fast{sfx}"]
    flags = [a for a in args if not a.startswith("lat_")]
    if "--voice-device" not in flags:  # time the voice without playing it
        import tempfile
        flags += ["--voice-device", f"file:{tempfile.mkdtemp(prefix='hermes-voice-')}/reply"]
    for c in clips:
        run(flags, c)
