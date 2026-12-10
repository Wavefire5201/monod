"""Synthesize test clips with a local Piper voice (models/vits-piper-en_US-lessac-medium)."""

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "models/vits-piper-en_US-lessac-medium"
OUT = ROOT / "tests/wavs"

CLIPS = {
    "pos": ["Hey Hermes.", "Remind me to call mom tomorrow at five, and then play some lo-fi music."],
    "pos_ok": ["Okay Hermes.", "What's on my calendar today?"],
    "pos_bare": ["Hermes.", "Turn the volume down a little."],
    "neg": ["Hey there.", "Remind me to call mom tomorrow at five, and then play some music."],
    "pause_mid": ["Set a timer for", "five minutes."],  # a mid-sentence pause the early end must wait out
    "pos_wait": ["Hey Hermes.", "What's on my calendar today?"],  # waits for the overlay before asking
    # latency.py: one breath, wake phrase and question together; both are safe to send to real tools
    "lat_ask": ["Hey Hermes, what is the tallest mountain on Earth?"],
    "lat_fast": ["Hey Hermes, how much RAM am I using?"],
    "lat_ask_mono": ["Hey Mono, what is the tallest mountain on Earth?"],
    "lat_fast_mono": ["Hey Mono, how much RAM am I using?"],
    "pos_mono": ["Hey Mono.", "Remind me to call mom tomorrow at five, and then play some lo-fi music."],
    "neg_chat": ["I was reading about Greek mythology and the messenger gods, it was pretty interesting."],
}


GAPS = {"pause_mid": 0.8, "pos_wait": 2.0}  # s of silence after each part


def ipa(text):
    """Phonemize with the system espeak-ng (sherpa-onnx 2.x no longer bundles a frontend)."""
    out = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", "en-us", text], capture_output=True, text=True).stdout
    toks = []
    for line in out.strip().splitlines():
        toks += list(line.strip().replace("_", "")) + [","]
    return toks[:-1] + ["."]


def main():
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(V / "en_US-lessac-medium.onnx"),
                tokens=str(V / "tokens.txt"),
            ),
            num_threads=4,
        )
    )
    tts = sherpa_onnx.OfflineTts(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, parts in CLIPS.items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        chunks, rate = [], 22050
        for p in parts:
            g = sherpa_onnx.GenerationConfig()
            g.sid, g.speed, g.tokens = 0, 1.0, [ipa(p)]
            a = tts.generate("", g)
            rate = a.sample_rate
            chunks += [np.array(a.samples, np.float32), np.zeros(int(rate * GAPS.get(name, 0.35)), np.float32)]
        x = np.concatenate(chunks)
        with wave.open(str(OUT / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        print(name, f"{len(x) / rate:.1f}s")


if __name__ == "__main__":
    main()
