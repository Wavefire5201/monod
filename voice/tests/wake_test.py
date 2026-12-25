"""Wake phrases as data: the mono phrase's regex, label and stripping, and the hermes phrase unchanged.
Run: .venv/bin/python tests/wake_test.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine  # noqa: E402
import wake  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))


M, H = wake.PHRASES["mono"], wake.PHRASES["hermes"]
check("hey mono wakes", wake.find_wake("Hey Mono, what time is it?", M) is not None)
check("request kept", wake.strip_wake("Hey Mono, what time is it?", M) == "what time is it?")
check("okay. mono wakes", wake.find_wake("Okay. Mono, pause.", M) is not None)
check("bare mono doesn't", wake.find_wake("Mono, pause the music.", M) is None)
for s in [
    "I use a monospace font.",
    "Hey, monopoly night?",
    "Turn on mono audio.",
    "No no no.",
    "Hey man, oh",
    "Hey Manuel",
    "hey, manual",
    "Hey Manu's car",
    "Hey, mano a mano",
    "Hey, mono tasking is hard",
]:
    check(f"no wake: {s}", wake.find_wake(s, M) is None)
for w in ["mano", "manu"]:
    check(f"hex spelling: Okay, {w.title()}.", wake.find_wake(f"Okay, {w.title()}.", M) is not None)
check("yo heard as you", wake.label(wake.find_wake("You mono, hi", M), M) == "yo_mono")
check("no wake: hey mono-phonic", wake.find_wake("Hey mono-phonic recording.", M) is None)
check("no wake: hi, mono audio", wake.find_wake("Hi, mono audio is on", M) is None)
check("loose keywords tokenize", all("<unk>" not in wake.keywords_text([k], 2.0, 0.01) for k in M.loose))
check("label", wake.label(wake.find_wake("hey mono", M), M) == "hey_mono")
check(
    "hermes unchanged",
    wake.find_wake("Hermes, pause.", H) is not None
    and wake.strip_wake("Hey Hermes, what time is it?", H) == "what time is it?",
)
check("default phrase is hermes", wake.strip_wake("Hey Hermes, hi") == "hi" and wake.find_wake("Hey Mono") is None)
check("mid-sentence hermes ignored", wake.find_wake("I left Hermes running.", H) is None)
check("hermes label", wake.label(wake.find_wake("okay hermes", H), H) == "ok_hermes")
check("mono prefix", M.prefix.sub("", "Hey mono, play it").strip() == "play it")

# --wake flows into the detector and the transcriber (hex stubbed out)
import json
import subprocess
import types  # noqa: E402

import numpy as np  # noqa: E402

check("--wake defaults to mono", engine.parse_args(["--no-chat"]).wake == "mono")
a = engine.parse_args(["--wake", "mono", "--no-chat", "--speaker", "any"])
check("--wake mono parsed", a.wake == "mono")
eng = engine.Engine(a)
check("detector phrase", eng.wake_det.phrase.name == "mono")
check("transcriber phrase", eng.tx.phrase.name == "mono" and eng.tx.phrase.ready == M.ready)
real_run = subprocess.run
subprocess.run = lambda *a_, **k: types.SimpleNamespace(
    stdout=json.dumps({"status": "transcript", "text": "Hey Mono, hi"}), stderr=""
)
try:
    eng.tx.through_wake = True
    check("wake turn strips hey mono", eng.tx.run(np.zeros(1600, "float32")) == "hi")
    eng.tx.through_wake = False
    check("follow-up strips mono prefix", eng.tx.run(np.zeros(1600, "float32")) == "hi")
finally:
    subprocess.run = real_run

print("PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
