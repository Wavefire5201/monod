"""Synthesize wake-word eval clips: 900 LibriTTS-R voices, phrase variants, speeds, quiet levels, noise, reverb.

pos/: the wake phrase, often followed by a request. hard/: confusable phrases that must not wake.
Writes to $MONO_EVAL/data (default ~/.cache/mono-voice-eval), ~90 MB, after fetching the voice (~95 MB) there.
Run: .venv/bin/python tests/wake_clips.py [--wake mono|hermes] [n_pos n_hard]  (default mono -> data/mono/{pos,hard}; hermes -> data/{pos,hard})     then tests/wake_eval.py
"""

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

HERE = Path(os.environ.get("MONO_EVAL", Path.home() / ".cache/mono-voice-eval"))
V = HERE / "vits-piper-en_US-libritts_r-medium"
VOICE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-libritts_r-medium.tar.bz2"
)
SR = 16000

POS = [
    "Hey Hermes.",
    "Hermes.",
    "Okay Hermes.",
    "Hey Hermes, what time is it?",
    "Hermes, turn it down a bit.",
    "Hi Hermes.",
    "Yo Hermes.",
    "Hey, Hermes.",
    "Hermes, are you there?",
    "Okay Hermes, what's the weather like?",
    "Hey Hermes, how much RAM am I using?",
    "Hermes, pause the music.",
]
HARD = [
    "Hey there.",
    "Her mess was everywhere.",
    "Hey Herman.",
    "Hermione read the book.",
    "He has herpes.",
    "The hermit lived alone.",
    "Her knees hurt.",
    "Hey homies.",
    "Pass me the thermos.",
    "Hermosa Beach is nice.",
    "Hey, her name is Mary.",
    "Harm is done.",
    "Hey Siri.",
    "Okay Google.",
    "The messages are here.",
    "Her mistakes were small.",
    "Hey, hear me out.",
    "Thermal paste.",
    "Hey Thomas.",
    "Okay, her memes are funny.",
]


MONO_POS = [
    "Hey Mono.",
    "Okay Mono.",
    "Hey Mono, what time is it?",
    "Hey, Mono.",
    "Hi Mono.",
    "Yo Mono.",
    "Hey Mono, are you there?",
    "Okay Mono, what's the weather like?",
    "Hey Mono, how much RAM am I using?",
    "Hey Mono, pause the music.",
    "Hello Mono.",
    "Hey Mono, turn it down a bit.",
]
MONO_HARD = [
    "Hey Mona.",
    "I use a monospace font.",
    "We played Monopoly.",
    "Turn on mono audio.",
    "Hey Moto.",
    "No no.",
    "Hey Bono.",
    "Okay, more noise.",
    "Hey, mono-tasking is hard.",
    "My nose.",
    "Hey there.",
    "Hey Manuel.",
    "Hey, no more.",
    "Okay, Monet painted it.",
    "Hey Monica.",
    "The monotone voice.",
]


def ipa(text):
    out = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", "en-us", text], capture_output=True, text=True).stdout
    toks = []
    for line in out.strip().splitlines():
        toks += list(line.strip().replace("_", "")) + [","]
    return toks[:-1] + ["."]


def resample(x, rate):
    return np.interp(np.arange(0, len(x), rate / SR), np.arange(len(x)), x).astype(np.float32)


def reverb(x, rng):
    t60 = rng.uniform(0.15, 0.6)
    n = int(SR * t60)
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * np.arange(n) / n).astype(np.float32)
    ir[0] = 1.0 / rng.uniform(0.3, 1.0)  # direct-to-reverberant ratio
    y = np.convolve(x, ir)[: len(x)]
    return y / (np.abs(y).max() + 1e-9) * np.abs(x).max()


def augment(x, rng):
    if rng.random() < 0.6:
        x = reverb(x, rng)
    if rng.random() < 0.4:  # cheap mic: one-pole lowpass
        a = rng.uniform(0.3, 0.7)
        y = np.empty_like(x)
        acc = 0.0
        for i, v in enumerate(x):
            acc = a * acc + (1 - a) * v
            y[i] = acc
        x = y
    gain_db = rng.uniform(-30, -3)  # quiet speech is the common failure
    x = x / (np.abs(x).max() + 1e-9) * 10 ** (gain_db / 20)
    snr = rng.uniform(5, 35)
    rms = np.sqrt(np.mean(x**2)) + 1e-9
    noise = rng.standard_normal(len(x)).astype(np.float32)
    if rng.random() < 0.5:  # pinkish
        noise = np.cumsum(noise)
        noise -= np.convolve(noise, np.ones(200) / 200, "same")
    noise = noise / (np.sqrt(np.mean(noise**2)) + 1e-9) * rms / 10 ** (snr / 20)
    return (x + noise).astype(np.float32), {"gain_db": round(gain_db, 1), "snr": round(snr, 1)}


def write(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def main(n_pos=600, n_hard=300, wake="mono"):
    pos, hard, sub = (MONO_POS, MONO_HARD, "mono/") if wake == "mono" else (POS, HARD, "")
    HERE.mkdir(parents=True, exist_ok=True)
    if not V.exists():
        subprocess.run(f"curl -fsSL {VOICE_URL} | tar xj -C {HERE}", shell=True, check=True)
    tts = sherpa_onnx.OfflineTts(
        sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(V / "en_US-libritts_r-medium.onnx"), tokens=str(V / "tokens.txt")
                ),
                num_threads=16,
            )
        )
    )
    nspk = tts.num_speakers
    rng = np.random.default_rng(7)
    ipas = {t: ipa(t) for t in pos + hard}
    for kind, phrases, n in (("pos", pos, n_pos), ("hard", hard, n_hard)):
        out = HERE / "data" / sub / kind
        out.mkdir(parents=True, exist_ok=True)
        meta = []
        for i in range(n):
            text = phrases[i % len(phrases)]
            g = sherpa_onnx.GenerationConfig()
            g.sid = int(rng.integers(nspk))
            g.speed = float(rng.uniform(0.8, 1.3))
            g.tokens = [ipas[text]]
            a = tts.generate("", g)
            x = resample(np.array(a.samples, np.float32), a.sample_rate)
            lead = np.zeros(int(SR * rng.uniform(0.5, 1.5)), np.float32)
            x = np.concatenate([lead, x, np.zeros(SR, np.float32)])
            x, info = augment(x, rng)
            write(out / f"{i:04d}.wav", x)
            meta.append({"file": f"{i:04d}.wav", "text": text, "sid": g.sid, "speed": round(g.speed, 2), **info})
        (out / "meta.json").write_text(json.dumps(meta, indent=0))
        print(kind, n, file=sys.stderr)


if __name__ == "__main__":
    a = sys.argv[1:]
    mono = not ("--wake" in a and a[a.index("--wake") + 1] == "hermes")
    a = [x for i, x in enumerate(a) if x != "--wake" and (i == 0 or a[i - 1] != "--wake")]
    main(*map(int, a), wake="mono" if mono else "hermes")
