"""Wake phrases as data: the mono phrase's regex, label and stripping, and the hermes phrase unchanged.
Run: .venv/bin/python tests/wake_test.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
for s in ["I use a monospace font.", "Hey, monopoly night?", "Turn on mono audio.", "No no no."]:
    check(f"no wake: {s}", wake.find_wake(s, M) is None)
check("label", wake.label(wake.find_wake("hey mono", M), M) == "hey_mono")
check("hermes unchanged", wake.find_wake("Hermes, pause.", H) is not None
      and wake.strip_wake("Hey Hermes, what time is it?", H) == "what time is it?")
check("default phrase is hermes", wake.strip_wake("Hey Hermes, hi") == "hi" and wake.find_wake("Hey Mono") is None)
check("mid-sentence hermes ignored", wake.find_wake("I left Hermes running.", H) is None)
check("hermes label", wake.label(wake.find_wake("okay hermes", H), H) == "ok_hermes")
check("mono prefix", M.prefix.sub("", "Hey mono, play it").strip() == "play it")

print("PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
