"""Speaker check: enrolment, same-voice scoring, short audio, model mismatch, timing.
Same-voice clips are synthesized here (LibriTTS-R, two fixed speaker ids) into a tempdir.
Run: .venv/bin/python tests/speaker_test.py"""
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import speaker  # noqa: E402
from wake_clips import ipa, resample  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))


V = Path(os.environ.get("HERMES_EVAL", Path.home() / ".cache/hermes-wake-eval")) / "vits-piper-en_US-libritts_r-medium"
PHRASES = ["Hey Mono, what time is it?", "Okay Mono, pause the music.", "Turn the volume down a little.",
           "What is the weather like today?", "Remind me to call the dentist.", "How much memory am I using?"]
tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
    vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(V / "en_US-libritts_r-medium.onnx"), tokens=str(V / "tokens.txt")),
    num_threads=4)))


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
    check("enroll", sc.enroll(a[:5]) == 5 and (tmp / "vp.npz").stat().st_mode & 0o777 == 0o600
          and tmp.stat().st_mode & 0o777 == 0o700)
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
        "NaN embedding": lambda f: np.savez(f, embedding=np.full(sc.ex.dim, np.nan, np.float32), model=speaker.DEFAULT_MODEL),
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
    for name, clips in {"all-zero clips": [np.zeros(16000, np.float32)] * 2, "too short": [np.zeros(100, np.float32)]}.items():
        try:
            speaker.SpeakerCheck(path=Path(d) / "z/vp.npz").enroll(clips)
            check(f"enrol {name} refused", False)
        except ValueError:
            check(f"enrol {name} refused", not (Path(d) / "z/vp.npz").exists())
    nan = speaker.SpeakerCheck(path=tmp / "vp.npz")
    nan.embed = lambda x: np.full(nan.ex.dim, np.nan, np.float32)
    try:
        nan.enroll(a[:2])
        check("enrol NaN refused", False)
    except ValueError:
        check("enrol NaN refused", True)
    check("NaN score can't tell", nan.score(a[5]) is None and nan.accepts(a[5]))
    check("atomic: no temp left", [p.name for p in tmp.iterdir()] == ["vp.npz"])
    sc.score(a[5])  # warm-up
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        sc.score(a[0][:24000])
        ts.append(time.perf_counter() - t)
    check("<= 30 ms (median of 5, 1.5 s clip)", np.median(ts) <= 0.030, f"{np.median(ts) * 1000:.1f} ms")
sys.exit(1 if fails else 0)
