"""What hex transcribes the user's "Hey/Okay Mono" clips as: frequency of the first three words, and the clips
find_wake misses. Reads $HERMES_EVAL/user/{pos,req}/*.wav (whatever exists). Needs the hex service.
Run: .venv/bin/python tests/wake_spellings.py"""
import collections
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wake  # noqa: E402
from wake_eval import hex_tx, load  # noqa: E402

USER = Path(os.environ.get("HERMES_EVAL", Path.home() / ".cache/hermes-wake-eval")) / "user"
MAX_MISSES = 1  # of 20 clips (~95%)

clips = [p for d in ("pos", "req") for p in sorted((USER / d).glob("*.wav"))]
if not clips:
    sys.exit(f"no clips under {USER}/pos or req")
freq, misses = collections.Counter(), []
for p in clips:
    text = hex_tx(load(p))
    if text is None:
        sys.exit("hex is not answering")
    freq[" ".join(re.sub(r"[^\w' ]", "", text.lower()).split()[:3])] += 1
    if not wake.find_wake(text, wake.PHRASES["mono"]):
        misses.append((p.relative_to(USER), text))
print(f"{len(clips)} clips\n count  first three words")
for words, n in freq.most_common():
    print(f"{n:6}  {words}")
print(f"\nmisses {len(misses)}/{len(clips)}")
for p, t in misses:
    print(f"  {p}: {t!r}")
sys.exit(1 if len(misses) > MAX_MISSES else 0)
