"""Speaker model choice: enrol on the user's even-numbered hex dictations, then score
 user  = the 20 upos wake clips (first 1.5 s of speech) and the odd-numbered dictations (first 2 s), held out;
 other = synthetic mono voices (data/mono/pos, 1.5 s), LibriSpeech (2 s), Phonon voice samples + "Hey Mono" rendered
         by speech.Speaker (1.5 s; "hadley" is mono's own voice, the one that could barge in on itself).
Leading silence is trimmed first (the engine hands the check VAD-cut speech). Enrolment uses the first 10 s of a clip.
Phonon and hadley are also counted in 'phonon'; the pooled impostor figure is synth+libri+phonon.
Barge-in overlap: each user wake clip (20) after 3 s of the reply voice, the reply still going under it, at -20, -12, -6 and 0 dB
relative to the user, reply = hadley (6 clips) or all 32 Phonon clips; user rejected when scored on the capped full window
(first 3.5 s), the tail (last 2.5 s) or either passing (what the engine does).
2026-12-10 result: every model and level rejects 100% of the user's clips on full, tail and either (wespeaker, thr 0.44),
the only exceptions being campplus/titanet's tail at -20 dB with the 32-clip mix (90% / 85%). Well over the 10% bar: a
spoken barge-in over a reply of similar loudness is rejected by the gate whatever window is scored; the threshold was
not tuned. An ad hoc sweep of tail lengths (wespeaker) rejected 60-100% at -6 dB for 1.0-2.5 s.
Per model: the threshold where the pooled user rejects are <= 2%, user rejects there (odd / upos), impostor accepts
(pooled and per set), median ms per embedding. Nothing per clip is printed or stored.
Run: .venv/bin/python tests/speaker_eval.py [model ...]"""
import os
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import speaker  # noqa: E402
from wake_eval import load  # noqa: E402

DATA = Path(os.environ.get("HERMES_EVAL", Path.home() / ".cache/hermes-wake-eval"))
HEX = Path.home() / ".local/share/hex/history-audio"
PHONON = Path.home() / ".cache/hermes-wake-tts-samples/phonon"
SR = 16000


def trim(x, sec):
    """Drop leading silence (20 ms frames under 10% of the loudest), keep `sec` seconds."""
    n = len(x) // 320
    if n == 0:
        return x[:int(sec * SR)]
    rms = np.sqrt((x[:n * 320].reshape(n, 320) ** 2).mean(1))
    i = int(np.argmax(rms > 0.1 * rms.max()))
    return x[max(0, i - 5) * 320:][:int(sec * SR)]


def render_mono():
    """'Hey Mono' in Phonon's voices through speech.Speaker(sink=FileSink); [] if ptts isn't usable."""
    try:
        import speech
        out = []
        with tempfile.TemporaryDirectory() as d:
            for voice in ("Hadley", "Delia", "Maeve", "Miles"):
                for k, text in enumerate(["Hey Mono.", "Okay Mono, what time is it?"]):
                    speech.FileSink.count = 0
                    done = threading.Event()
                    sp = speech.Speaker(voice=voice, device=f"file:{d}/{voice}{k}", sink=speech.open_sink)
                    sp.on_done = done.set
                    sp.feed(text, final=True)
                    if not done.wait(30):
                        raise RuntimeError("render timed out")
                    f = next(Path(d).glob(f"{voice}{k}-*.wav"))
                    out.append((voice.lower(), load(f)))
                    f.unlink()
        return out
    except Exception as e:
        print(f"(Speaker render skipped: {e})", file=sys.stderr)
        return []


def collect():
    num = lambda p: int(p.stem)  # noqa: E731
    hexc = sorted(HEX.glob("*.wav"), key=num)
    enroll = [load(p)[:10 * SR] for p in hexc if num(p) % 2 == 0]
    odd = [trim(load(p), 2) for p in hexc if num(p) % 2]
    upos = [trim(load(p), 1.5) for p in sorted((DATA / "user/pos").glob("*.wav"))]
    mono = [trim(load(p), 1.5) for p in sorted((DATA / "data/mono/pos").glob("*.wav"))[:300]]
    libri = [trim(load(p), 2) for p in sorted((DATA / "LibriSpeech").rglob("*.wav"))[::10]]
    ph = [(p.stem.split("-")[0].lower(), trim(load(p), 1.5)) for p in sorted(PHONON.glob("*.wav"))]
    ph += [(n, trim(x, 1.5)) for n, x in render_mono()]
    replies = {"hadley": [x for n, x in ph if n == "hadley"], "phonon": [x for _, x in ph]}
    return enroll, {"odd": odd, "upos": upos}, {
        "synth": mono, "libri": libri, "phonon": [x for _, x in ph], "hadley": [x for n, x in ph if n == "hadley"]}, replies


def overlap(user, replies, db, rng):
    """Barge-in audio as the wake detector hands it over: 3 s of the reply's voice, then the user's wake clip with the
    reply still going under it, ending where the phrase ended. The reply is `db` dB relative to the user (-6: quieter)."""
    ref = np.concatenate([np.concatenate([r, np.zeros(2400, np.float32)]) for r in replies])
    ref = np.tile(ref, 8 * SR // len(ref) + 2)
    out = []
    for u in user:
        r = ref[(o := int(rng.integers(0, len(ref) - 8 * SR))):][:3 * SR + len(u)]
        g = np.sqrt(np.mean(u ** 2)) * 10 ** (db / 20) / (np.sqrt(np.mean(r ** 2)) + 1e-9)
        r = r * g
        r[3 * SR:] += u
        out.append(r)
    return out


def main(models):
    enroll, user, other, replies = collect()
    print(f"enrol {len(enroll)} dictations; user odd {len(user['odd'])} upos {len(user['upos'])}; other "
          + " ".join(f"{k} {len(v)}" for k, v in other.items()))
    for m in models:
        with tempfile.TemporaryDirectory() as d:
            sc = speaker.SpeakerCheck(model=m, path=Path(d) / "vp.npz")
            sc.enroll(enroll)
            t0 = time.perf_counter()
            sc.score(user["odd"][0])  # warm-up
            cold = (time.perf_counter() - t0) * 1000
            ms = []

            def sco(xs):
                out = []
                for x in xs:
                    t = time.perf_counter()
                    s = sc.score(x)
                    ms.append((time.perf_counter() - t) * 1000)
                    if s is not None:
                        out.append(s)
                return np.array(out)
            u = {k: sco(v) for k, v in user.items()}
            o = {k: sco(v) for k, v in other.items() if v}
            h, tl = int(speaker.HEAD_S * SR), int(speaker.TAIL_S * SR)
            mixed = {}  # (reply source, dB) -> (head scores, tail scores); None = can't tell
            for src, rs in replies.items():
                for db in (-20, -12, -6, 0):
                    xs = overlap(user["upos"], rs, db, np.random.default_rng(7))
                    mixed[src, db] = ([sc.score(x[:h]) for x in xs], [sc.score(x[-tl:]) for x in xs])
        pool = np.sort(np.concatenate(list(u.values())))
        t = pool[int(0.02 * len(pool))]  # at most 2% of pooled user scores fall below
        t = np.floor(t * 100) / 100  # round down: favour the user
        rej = {k: float((v < t).mean()) for k, v in u.items()}
        allo = np.concatenate([o[k] for k in ("synth", "libri", "phonon")])
        acc = {k: float((v >= t).mean()) for k, v in o.items()}
        print(f"{m:10s} thr {t:.2f}  user rejects odd {rej['odd']:.1%} upos {rej['upos']:.1%}  "
              f"impostor accepts {(allo >= t).mean():.1%} ("
              + " ".join(f"{k} {a:.1%}" for k, a in acc.items()) + f")  median {np.median(ms):.1f} ms (first call {cold:.0f})")
        for (src, db), (hs, ts) in mixed.items():
            r = lambda v: v is not None and v < t  # noqa: E731
            n = len(hs)
            print(f"{'':10s} barge-in mix, reply {src} at {db:+d} dB: user rejected  full {sum(map(r, hs)) / n:.0%}  "
                  f"tail {sum(map(r, ts)) / n:.0%}  either {sum(r(a) and r(b) for a, b in zip(hs, ts)) / n:.0%}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(speaker.MODELS))
