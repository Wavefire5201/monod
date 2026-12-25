"""Speaker model choice: enrol on the user's even-numbered hex dictations, then score
 user  = the 20 upos wake clips (first 1.5 s of speech) and the odd-numbered dictations (first 2 s), held out;
 other = synthetic mono voices (data/mono/pos, 1.5 s), LibriSpeech (2 s), Phonon voice samples + "Hey Mono" rendered
         by speech.Speaker (1.5 s; "hadley" is mono's own voice, the one that could barge in on itself).
Leading silence is trimmed first (the engine hands the check VAD-cut speech). Enrolment uses the first 10 s of a clip.
Phonon and hadley are also counted in 'phonon'; the pooled impostor figure is synth+libri+phonon.
Every score is of the voiced frames only (speaker.voiced: 20 ms frames under peak - 40 dB dropped; -30 dB cost held-out
wake clips, 25% rejected at 0.44). Two conditions per model, each printed untrimmed (raw audio) and voiced only:
 barge-in: the reply voice (hadley's 6 clips, or all 32 Phonon clips) mixed in under the user's wake clip only (same span),
 at -20/-12/-6/0 dB relative to the user (gain from voiced RMS);
 follow-up padding: 0.6 s pre-roll + clip + 1.3 s trailing quiet, noise floor -50 / -35 dB re the clip, as check(tail=False) sees it.
2026-12-10 wespeaker, thr 0.44, user clips rejected (same either way, untrimmed = voiced only): barge-in hadley -20 dB 30%,
-12 dB 85%, -6 dB 95%, 0 dB 100%; phonon 40% / 75% / 100% / 100%. campplus and titanet reject 80-100% at -20 dB or worse.
So a spoken barge-in over a reply at >= -12 dB relative level is mostly rejected (needs echo cancellation or ducking the reply
while the mic listens); only a quiet reply (-20 dB) leaves most of them through. Not tuned. Padding: untrimmed 55% rejected
at either floor, voiced only 0% (titanet 35%/0%, campplus 15%/5%).
Per model: the threshold where the pooled user rejects are <= 2%, user rejects there (odd / upos), impostor accepts
(pooled and per set), median ms per embedding. Nothing per clip is printed or stored.
Run: .venv/bin/python tests/speaker_eval.py [model ...]"""

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wake_eval import load  # noqa: E402

import speaker  # noqa: E402

DATA = Path(os.environ.get("MONO_EVAL", Path.home() / ".cache/mono-voice-eval"))
HEX = Path.home() / ".local/share/hex/history-audio"
PHONON = Path.home() / ".cache/mono-tts-samples/phonon"
SR = 16000


def trim(x, sec):
    """Drop leading silence (20 ms frames under 10% of the loudest), keep `sec` seconds."""
    n = len(x) // 320
    if n == 0:
        return x[: int(sec * SR)]
    rms = np.sqrt((x[: n * 320].reshape(n, 320) ** 2).mean(1))
    i = int(np.argmax(rms > 0.1 * rms.max()))
    return x[max(0, i - 5) * 320 :][: int(sec * SR)]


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
    enroll = [load(p)[: 10 * SR] for p in hexc if num(p) % 2 == 0]
    odd = [trim(load(p), 2) for p in hexc if num(p) % 2]
    upos = [trim(load(p), 1.5) for p in sorted((DATA / "user/pos").glob("*.wav"))]
    mono = [trim(load(p), 1.5) for p in sorted((DATA / "data/mono/pos").glob("*.wav"))[:300]]
    libri = [trim(load(p), 2) for p in sorted((DATA / "LibriSpeech").rglob("*.wav"))[::10]]
    ph = [(p.stem.split("-")[0].lower(), trim(load(p), 1.5)) for p in sorted(PHONON.glob("*.wav"))]
    ph += [(n, trim(x, 1.5)) for n, x in render_mono()]
    replies = {"hadley": [x for n, x in ph if n == "hadley"], "phonon": [x for _, x in ph]}
    return (
        enroll,
        {"odd": odd, "upos": upos},
        {"synth": mono, "libri": libri, "phonon": [x for _, x in ph], "hadley": [x for n, x in ph if n == "hadley"]},
        replies,
    )


def overlap(user, replies, db, rng):
    """The user's wake clip with the reply voice mixed in under it only (same span), reply `db` dB relative to the user
    (gain from each one's voiced RMS; -6: quieter)."""
    ref = np.concatenate([np.concatenate([r, np.zeros(2400, np.float32)]) for r in replies])
    ref = np.tile(ref, 8 * SR // len(ref) + 2)
    rms = lambda x: float(np.sqrt(np.mean(speaker.voiced(x) ** 2))) + 1e-9  # noqa: E731
    out = []
    for u in user:
        r = ref[int(rng.integers(0, len(ref) - 8 * SR)) :][: len(u)]
        out.append(u + r * (rms(u) * 10 ** (db / 20) / rms(r)))
    return out


def padded(user, db, rng):
    """A follow-up's audio: 0.6 s pre-roll, the clip, 1.3 s trailing quiet; the room's noise floor `db` dB re the clip."""
    out = []
    for u in user:
        n = float(np.sqrt(np.mean(speaker.voiced(u) ** 2))) * 10 ** (db / 20)
        out.append(np.concatenate([rng.normal(0, n, 9600), u, rng.normal(0, n, 20800)]).astype(np.float32))
    return out


def main(models):
    enroll, user, other, replies = collect()
    print(
        f"enrol {len(enroll)} dictations; user odd {len(user['odd'])} upos {len(user['upos'])}; other "
        + " ".join(f"{k} {len(v)}" for k, v in other.items())
    )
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
            h = int(speaker.HEAD_S * SR)
            mixed = {}  # condition -> (untrimmed scores, voiced-only scores); None = can't tell
            for src, rs in replies.items():
                for db in (-20, -12, -6, 0):
                    xs = overlap(user["upos"], rs, db, np.random.default_rng(7))
                    mixed[f"barge-in, reply {src} {db:+d} dB under the clip"] = (
                        [sc._cosine(x) for x in xs],
                        [sc.score(x) for x in xs],
                    )
            for db in (-50, -35):
                xs = padded(user["upos"], db, np.random.default_rng(7))
                mixed[f"follow-up padding, noise floor {db} dB"] = (
                    [sc._cosine(x[:h]) for x in xs],
                    [sc.check(x, tail=False)[1] for x in xs],
                )
        pool = np.sort(np.concatenate(list(u.values())))
        t = pool[int(0.02 * len(pool))]  # at most 2% of pooled user scores fall below
        t = np.floor(t * 100) / 100  # round down: favour the user
        rej = {k: float((v < t).mean()) for k, v in u.items()}
        allo = np.concatenate([o[k] for k in ("synth", "libri", "phonon")])
        acc = {k: float((v >= t).mean()) for k, v in o.items()}
        print(
            f"{m:10s} thr {t:.2f}  user rejects odd {rej['odd']:.1%} upos {rej['upos']:.1%}  "
            f"impostor accepts {(allo >= t).mean():.1%} ("
            + " ".join(f"{k} {a:.1%}" for k, a in acc.items())
            + f")  median {np.median(ms):.1f} ms (first call {cold:.0f})"
        )
        tm = (
            speaker.DEFAULT_THRESHOLD if m == speaker.DEFAULT_MODEL else t
        )  # the shipped threshold for the shipped model
        if tm != t:
            print(
                f"{'':10s} at the shipped threshold {tm:.2f}: user rejects odd {float((u['odd'] < tm).mean()):.1%} "
                f"upos {float((u['upos'] < tm).mean()):.1%}  impostor accepts {(allo >= tm).mean():.1%}"
            )
        for cond, (raw, vo) in mixed.items():
            r = lambda v: v is not None and v < tm  # noqa: E731
            print(
                f"{'':10s} {cond}: user rejected  untrimmed {sum(map(r, raw)) / len(raw):.0%}  "
                f"voiced only {sum(map(r, vo)) / len(vo):.0%}"
            )


if __name__ == "__main__":
    main(sys.argv[1:] or list(speaker.MODELS))
