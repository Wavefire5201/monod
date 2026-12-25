"""Enrol your voice for --speaker me: the voiceprint is the mean speaker embedding of all your hex dictations
(first 10 s each), plus your "Hey Mono" clips (upos) with --add-user-clips. Saved to speaker.VOICEPRINT (0600).
Prints how many clips went in and the min/median/max score of your own clips against the new voiceprint (these
were enrolled on, so it's an upper bound; tests/speaker_eval.py has the held-out numbers). Nothing per clip.
Run: .venv/bin/python tests/enroll.py [--add-user-clips]"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from speaker_eval import trim  # noqa: E402
from wake_eval import HEX, load  # noqa: E402

import speaker  # noqa: E402

DATA = Path(os.environ.get("MONO_EVAL", Path.home() / ".cache/mono-voice-eval"))


def main():
    dictations = [load(p)[: 10 * speaker.SR] for p in sorted(HEX.glob("*.wav"))]
    wake = [load(p) for p in sorted((DATA / "user/pos").glob("*.wav"))] if "--add-user-clips" in sys.argv else []
    sc = speaker.SpeakerCheck()
    n = sc.enroll(dictations + wake)
    print(f"enrolled {n} clips ({len(dictations)} dictations + {len(wake)} wake clips) -> {sc.path}")
    own = {"dictations": [trim(x, 2) for x in dictations], "wake clips": [trim(x, 1.5) for x in wake]}
    for k, xs in own.items():
        s = [v for v in map(sc.score, xs) if v is not None]
        if s:
            print(
                f"{k}: n={len(s)} score min {min(s):.2f} median {np.median(s):.2f} max {max(s):.2f} (threshold {sc.threshold})"
            )


if __name__ == "__main__":
    main()
