"""Speaker check: enrolment, same-voice scoring, short audio, model mismatch, timing.
Same-voice clips are synthesized here (LibriTTS-R, two fixed speaker ids) into a tempdir.
Run: .venv/bin/python tests/speaker_test.py"""

import functools
import os
import sys
import tempfile
import time
import types
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wake_clips import ipa, resample  # noqa: E402

import engine  # noqa: E402
import speaker  # noqa: E402
import wake  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))


V = Path(os.environ.get("MONO_EVAL", Path.home() / ".cache/mono-voice-eval")) / "vits-piper-en_US-libritts_r-medium"
PHRASES = [
    "Hey Mono, what time is it?",
    "Okay Mono, pause the music.",
    "Turn the volume down a little.",
    "What is the weather like today?",
    "Remind me to call the dentist.",
    "How much memory am I using?",
]
tts = sherpa_onnx.OfflineTts(
    sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(V / "en_US-libritts_r-medium.onnx"),
                tokens=str(V / "tokens.txt"),
                noise_scale=0.0,
                noise_scale_w=0.0,
            ),  # no sampling noise: the same clips every run
            num_threads=4,
        )
    )
)


def voice(sid):
    out = []
    for t in PHRASES:
        g = sherpa_onnx.GenerationConfig()
        g.sid, g.tokens = sid, [ipa(t)]
        a = tts.generate("", g)
        out.append(resample(np.array(a.samples, np.float32), a.sample_rate))
    return out


a, b = voice(100), voice(500)
with tempfile.TemporaryDirectory() as d:
    tmp = Path(d) / "state"
    sc = speaker.SpeakerCheck(path=tmp / "vp.npz")
    check("no voiceprint: can't tell, accepts", not sc.loaded and sc.score(a[0]) is None and sc.accepts(a[0]))
    check(
        "enroll",
        sc.enroll(a[:5]) == 5
        and (tmp / "vp.npz").stat().st_mode & 0o777 == 0o600
        and tmp.stat().st_mode & 0o777 == 0o700,
    )
    check("same voice scores higher", sc.score(a[5]) > sc.score(b[5]), f"{sc.score(a[5])} vs {sc.score(b[5])}")
    sc2 = speaker.SpeakerCheck(path=tmp / "vp.npz")
    check("reload", sc2.loaded and abs(sc2.score(a[5]) - sc.score(a[5])) < 1e-5)
    short = np.zeros(4000, np.float32)
    check("short audio can't tell", sc.score(short) is None and sc.accepts(short))
    other = next(m for m in speaker.MODELS if m != speaker.DEFAULT_MODEL)
    try:
        speaker.SpeakerCheck(model=other, path=tmp / "vp.npz")
        check("mismatch refused", False)
    except speaker.VoiceprintMismatch:
        check("mismatch refused", True)
    bad = Path(d) / "bad"
    for name, make in {
        "wrong dim": lambda f: np.savez(f, embedding=np.ones(10, np.float32), model=speaker.DEFAULT_MODEL),
        "missing key": lambda f: np.savez(f, model=speaker.DEFAULT_MODEL),
        "NaN embedding": lambda f: np.savez(
            f, embedding=np.full(sc.ex.dim, np.nan, np.float32), model=speaker.DEFAULT_MODEL
        ),
        "all-zero embedding": lambda f: np.savez(
            f, embedding=np.zeros(sc.ex.dim, np.float32), model=speaker.DEFAULT_MODEL
        ),
        "non-unit embedding": lambda f: np.savez(
            f, embedding=np.full(sc.ex.dim, 3.0, np.float32), model=speaker.DEFAULT_MODEL
        ),
        "corrupt": lambda f: open(f, "wb").write(b"not an npz"),
        "truncated": lambda f: open(f, "wb").write((tmp / "vp.npz").read_bytes()[:100]),
    }.items():
        bad.mkdir(exist_ok=True)
        f = bad / "vp.npz"
        make(f if name in ("corrupt", "truncated") else str(f))
        try:
            speaker.SpeakerCheck(path=f)
            check(f"{name} refused", False)
        except speaker.VoiceprintMismatch:
            check(f"{name} refused", True)
    for name, clips in {
        "all-zero clips": [np.zeros(16000, np.float32)] * 2,
        "too short": [np.zeros(100, np.float32)],
    }.items():
        try:
            speaker.SpeakerCheck(path=Path(d) / "z/vp.npz").enroll(clips)
            check(f"enrol {name} refused", False)
        except ValueError:
            check(f"enrol {name} refused", not (Path(d) / "z/vp.npz").exists())
    nan = speaker.SpeakerCheck(path=tmp / "vp.npz")
    nan.embed = lambda x, trim=True: np.full(nan.ex.dim, np.nan, np.float32)
    try:
        nan.enroll(a[:2])
        check("enrol NaN refused", False)
    except ValueError:
        check("enrol NaN refused", True)
    check("NaN score can't tell", nan.score(a[5]) is None and nan.accepts(a[5]))
    check("atomic: no temp left", [p.name for p in tmp.iterdir()] == ["vp.npz"])
    # check(): scored audio is capped (head 3.5 s, tail 1.5 s of voiced audio), each window once, either passes
    seen = []
    real_embed = sc.embed
    sc.embed = lambda x, trim=True: (seen.append(len(x)), real_embed(x, trim))[1]
    h, t = int(speaker.HEAD_S * 16000), int(speaker.TAIL_S * 16000)
    long = np.tile(np.concatenate(a[:3]), 4)[: 30 * 16000]
    sc.check(long)
    check(
        "check: 30 s wake audio embeds at most head+tail, one embed per window",
        len(seen) == 2 and sum(seen) <= h + t and max(seen) <= h,
        seen,
    )
    seen.clear()
    sc.check(long, tail=False)
    check("check: follow-up audio embeds only the head", len(seen) == 1 and seen[0] <= h, seen)
    seen.clear()
    sc.check(a[0])
    check("check: short audio is one embed", len(seen) == 1, seen)
    sc.embed = real_embed
    # either window passing is enough; neither -> rejected with the better score
    wins = iter([0.1, 0.6])
    sc._cosine = lambda w, trim=False: next(wins)
    check("check: head rejects, tail passes -> ok", sc.check(long)[0])
    wins = iter([0.1, 0.2])
    ok, best = sc.check(long)
    check("check: neither passes -> rejected, best score", not ok and best == 0.2, (ok, best))
    wins = iter([0.1, None])
    ok, best = sc.check(long)
    check("check: head rejects, tail can't be scored -> still rejected", not ok and best == 0.1, (ok, best))
    wins = iter([None, None])
    check("check: nothing scorable -> fail open", sc.check(long) == (True, None))
    del sc._cosine
    check(
        "check: <0.4 s voiced can't tell -> ok",
        sc.check(short) == (True, None) and sc.check(a[0][:5000]) == (True, None),
    )
    # padding with silence or a noise floor must not change the decision (+1 s of silence took 0.70 to 0.19)
    # clips are deterministic (noise_scale 0): measured 0.8440 -> 0.8440 / 0.8476 / 0.8451, so 0.03 is ~8x the effect.
    # With sampled TTS the clip varied per run and one render moved 0.814 -> 0.846 (the flake this replaced).
    rng = np.random.default_rng(3)
    clipx = a[5]
    base = sc.score(clipx)
    rms = float(np.sqrt(np.mean(clipx**2)))
    for name, (pre, post) in {
        "1 s silence in front": (np.zeros(16000), np.zeros(0)),
        "preroll + trailing silence": (np.zeros(9600), np.zeros(20800)),
        "-35 dB noise floor": (
            rng.normal(0, rms * 10 ** (-35 / 20), 9600),
            rng.normal(0, rms * 10 ** (-35 / 20), 20800),
        ),
    }.items():
        padded = np.concatenate([pre, clipx, post]).astype(np.float32)
        s2, ok2 = sc.score(padded), sc.check(padded, tail=False)[0]
        check(
            f"padding ({name}) doesn't change the score or decision",
            abs(s2 - base) < 0.03 and ok2 == (base >= sc.threshold),
            f"{base} -> {s2}",
        )
    thr = sc.threshold
    sc.score(a[5])  # warm-up
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        sc.score(a[0][:24000])
        ts.append(time.perf_counter() - t)
    check("<= 30 ms (median of 5, 1.5 s clip)", np.median(ts) <= 0.030, f"{np.median(ts) * 1000:.1f} ms")


# --- engine gate: --speaker me|any, with a stub for the speaker check ---
def wav(name):
    with wave.open(str(ROOT / f"tests/wavs/{name}.wav")) as w:
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    return np.interp(np.arange(0, len(x), rate / engine.SR), np.arange(len(x)), x).astype(np.float32)


class Stub:
    """Speaker check stand-in: accepts() answers `ok` (or raises), and counts calls."""

    def __init__(self, ok, boom=False):
        self.ok, self.boom, self.calls = ok, boom, 0

    def accepts(self, audio):
        self.calls += 1
        if self.boom:
            raise RuntimeError("model fell over")
        return self.ok

    def score(self, audio):
        return 0.123456

    def check(self, audio, tail=True):
        self.calls += 1
        if self.boom:
            raise RuntimeError("model fell over")
        return self.ok, 0.123456


class Chat:
    history = [1]

    def __init__(self):
        self.asked, self.stopped = [], False

    def reset(self):
        pass

    def stop(self, wait=False):
        self.stopped = True

    def ask(self, text, *cbs):
        self.asked.append(text)


class OneShot:
    """Wake detector that fires on the first block."""

    def __init__(self, w):
        self.w, self.done = w, False

    def feed(self, block):
        if self.done:
            return None
        self.done = True
        return self.w

    def reset(self):
        pass


def make(*extra, ok=True):
    events = []
    engine.emit = lambda kind, **d: events.append((kind, d))
    eng = engine.Engine(engine.parse_args(["--no-chat", "--wake", "mono", *extra]))
    eng.chat = Chat()
    eng.voice_id = Stub(ok)
    return eng, events


clip = wav("pos_mono")
blk = np.zeros(engine.BLOCK, np.float32)
W = wake.Wake("hey_mono", clip, "Hey Mono, call mom", "speech")
for ok in (False, True):
    tag = "accepting" if ok else "rejecting"
    eng, ev = make("--speaker", "any", ok=ok)
    eng.wake_det = OneShot(W)
    eng.feed(blk)
    rej = [d for k, d in ev if k == "rejected"]
    if ok:
        check(f"{tag}: idle wake starts a turn", eng.mode == "listening" and not rej)
    else:
        check(
            f"{tag}: idle wake stays idle, rejected(wake) with a 3-digit score",
            eng.mode == "idle" and rej == [{"where": "wake", "score": 0.123}] and not any(k == "wake" for k, _ in ev),
            ev,
        )

    eng, ev = make("--speaker", "any", ok=ok)
    eng.speaker = types.SimpleNamespace(stop=lambda: None, speaking=False)
    eng.mode, eng.wake_det = "replying", OneShot(W)
    hit = []
    eng.barge_in = hit.append
    eng.feed(blk)
    rej = [d for k, d in ev if k == "rejected"]
    check(
        f"{tag}: barge-in {'happens' if ok else 'is refused, rejected(barge_in)'}",
        bool(hit) == ok and (not rej if ok else rej[0]["where"] == "barge_in"),
        ev,
    )

    eng, ev = make("--speaker", "any", ok=ok)
    eng.mode, eng.followup_left = "listening", 4.0
    eng.tx.through_wake, eng.heard_speech, eng.utt = False, True, [clip]
    eng.finish(text="what time is it")
    kinds = [k for k, _ in ev]
    if ok:
        check(f"{tag}: follow-up is asked", eng.chat.asked == ["what time is it"] and "rejected" not in kinds)
    else:
        check(
            f"{tag}: follow-up not asked, back to followup with the window left, live card retired by an empty cancelled final",
            not eng.chat.asked
            and eng.mode == "followup"
            and abs(eng.followup_left - 4.0) < 0.01
            and [d for k, d in ev if k == "final"] == [{"text": "", "cancelled": True}]
            and [d["where"] for k, d in ev if k == "rejected"] == ["followup"],
            ev,
        )

    eng, ev = make("--speaker", "any", ok=ok)  # a wake turn's own follow-through isn't re-checked
    eng.mode, eng.tx.through_wake, eng.heard_speech, eng.utt = "listening", True, True, [clip]
    eng.finish(text="call mom")
    check(
        f"{tag}: the wake turn's request isn't checked again",
        eng.chat.asked == ["call mom"] and eng.voice_id.calls == 0,
    )

# a rejected follow-up spends the time it took from the window, never adds to it, and clears the partial
eng, ev = make("--speaker", "any", ok=False)
eng.mode, eng.followup_left, eng.elapsed = "listening", 0.3, 1.5
eng.tx.through_wake, eng.heard_speech, eng.utt = False, True, [clip]
eng.last_partial = "some other voice"
engine.emit("partial", text="some other voice")
eng.finish(text="what time is it")
kinds = [k for k, _ in ev]
check(
    "window spent: rejected follow-up with 0.3 s left ends the conversation",
    eng.mode == "idle" and not eng.chat.asked and "end" in kinds,
    f"{eng.mode} {kinds}",
)
finals = [d for k, d in ev if k == "final"]
check(
    "rejected follow-up ends with an empty cancelled final, no 'You' card",
    finals == [{"text": "", "cancelled": True}],
    finals,
)
eng, ev = make("--speaker", "any", ok=False)
eng.followup_left, left = 5.0, []
for _ in range(5):
    eng.mode, eng.elapsed = "listening", 0.8
    eng.tx.through_wake, eng.heard_speech, eng.utt = False, True, [clip]
    eng.finish(text="chatter")
    left.append(eng.followup_left)
check(
    "5 rejected utterances only shrink the window",
    eng.mode == "followup" and all(a > b for a, b in zip([5.0] + left, left)),
    left,
)

# typed ask and trigger skip the check
eng, ev = make("--speaker", "any", ok=False)
eng.command("trigger")
eng.mode = "followup"
eng.command("ask what time is it")
check("trigger and typed ask skip the check", eng.chat.asked == ["what time is it"] and eng.voice_id.calls == 0)

# the spotter-only path (hex down: transcribe gives None) is gated too
for ok in (False, True):
    eng, ev = make("--speaker", "any", ok=ok)
    eng.wake_det = wake.WakeDetector(lambda s: None, eng.vad, wake.PHRASES["mono"])
    seen = []
    x = np.concatenate([np.zeros(engine.SR // 2, np.float32), clip, np.zeros(engine.SR * 2, np.float32)])
    for i in range(0, len(x), engine.BLOCK):
        eng.feed(x[i : i + engine.BLOCK])
        if eng.mode != "idle" or any(k == "rejected" for k, _ in ev):
            break
    rej = [d for k, d in ev if k == "rejected"]
    check(
        f"strict path {'wakes when accepted' if ok else 'is rejected'}",
        (eng.mode == "listening" and eng.voice_id.calls == 1 and not rej)
        if ok
        else (eng.mode == "idle" and rej and rej[0]["where"] == "wake"),
        f"{eng.mode} {ev[-3:]}",
    )

# an exception in the check: logged, accepted
eng, ev = make("--speaker", "any")
eng.voice_id = Stub(False, boom=True)
eng.wake_det = OneShot(W)
eng.feed(blk)
check("check raising counts as accept", eng.mode == "listening" and not any(k == "rejected" for k, _ in ev))

# --speaker me: no voiceprint / unusable voiceprint -> one speakable error, runs as any
real = speaker.SpeakerCheck
with tempfile.TemporaryDirectory() as d:
    for name, prep in {
        "missing": lambda f: None,
        "other model": lambda f: real(model="campplus", path=f).enroll(a[:3]),
    }.items():
        f = Path(d) / name / "vp.npz"
        prep(f)
        speaker.SpeakerCheck = functools.partial(real, path=f)
        events = []
        engine.emit = lambda kind, **dd: events.append((kind, dd))
        eng = engine.Engine(engine.parse_args(["--no-chat", "--wake", "mono"]))
        errs = [dd["message"] for k, dd in events if k == "error"]
        check(
            f"--speaker me, {name} voiceprint: one error naming enroll.py, runs as any",
            len(errs) == 1 and "enroll.py" in errs[0] and eng.voice_id is None and eng.voice_ok(clip, "wake"),
            errs,
        )
    f = Path(d) / "ok" / "vp.npz"
    real(path=f).enroll(a[:5])
    speaker.SpeakerCheck = functools.partial(real, path=f)
    events = []
    engine.emit = lambda kind, **dd: events.append((kind, dd))
    eng = engine.Engine(engine.parse_args(["--no-chat", "--wake", "mono"]))
    check("--speaker me with a voiceprint loads it, no error", eng.voice_id is not None and not events)
    eng = engine.Engine(engine.parse_args(["--no-chat", "--wake", "mono", "--speaker", "any"]))
    check("--speaker any loads nothing", eng.voice_id is None and not events)
    speaker.SpeakerCheck = real

sys.exit(1 if fails else 0)
