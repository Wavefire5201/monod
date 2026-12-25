"""Offline, best-quality speech: render text to WAV with Ming-3.0-tts-0.5b on the GPU (44.1 kHz).

Not for live replies: on the RX 7800 XT it runs at ~0.7x real time (a 6 s sentence takes ~4.5 s) and needs
~3 GB of free VRAM. For batch work: articles, notes, scripts. Run ming/setup.sh once first.

    python ming/render.py notes.txt                          # -> notes.wav, built-in US_Emma voice
    python ming/render.py --voice UK_George a.txt b.txt -o out/   # one WAV per file
    echo "Hello there." | python ming/render.py - -o hi.wav
    python ming/render.py --clone me.wav story.txt           # clone a voice from ~5-15 s of speech
    python ming/render.py --design "a calm, low-voiced older male narrator" story.txt
    python ming/render.py --style "warm, intimate storytelling, unhurried" story.txt

Inline tags pass through to the model: [Laughter] [Sigh] [Breathing] [Uhm] [Cough] [Surprise-oh] ...
Paragraphs (blank-line separated) are rendered one at a time and joined with a short pause.
Any python works to launch it: it re-runs itself in the Ming environment.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("MING_HOME", Path.home() / ".local/share/mono/ming"))
PY = HOME / ".venv/bin/python"

if Path(sys.prefix).resolve() != (HOME / ".venv").resolve():
    if not PY.exists():
        sys.exit(f"Ming isn't set up: run {Path(__file__).with_name('setup.sh')}")
    os.execv(str(PY), [str(PY), __file__, *sys.argv[1:]])

os.environ.setdefault("TQDM_DISABLE", "1")  # per-token progress bars
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

VOICES = ("US_Emma", "UK_George", "UK_Charlotte")
NEED_VRAM = 3.5  # GiB: 2.8 for the weights, the rest for activations
PAUSE = 0.35  # s between paragraphs


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def patch_torchaudio():
    """torchaudio 2.9 routes load/save through torchcodec (not installed); Ming only needs plain WAV I/O."""
    import torch
    import torchaudio

    def load(path, *a, **k):
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(x.T.copy()), sr

    def save(path, wav, sample_rate, *a, **k):
        sf.write(str(path), wav.detach().cpu().float().numpy().T, sample_rate)

    torchaudio.load, torchaudio.save = load, save


def transcribe(path):
    """The clone reference's words, from hex (the dictation service), so --clone needs no typing."""
    try:
        out = subprocess.run(["hex", "transcribe", str(path), "--json"], capture_output=True, text=True, timeout=60)
        return json.loads(out.stdout).get("text", "").strip()
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return ""


def paragraphs(text):
    return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="text files, or - for stdin")
    ap.add_argument("--text", help="render this text instead of files")
    ap.add_argument("-o", "--out", help="output WAV (one input) or directory (several); default: next to the input")
    voice = ap.add_mutually_exclusive_group()
    voice.add_argument("--voice", default="US_Emma", choices=VOICES, help="built-in English voice")
    voice.add_argument("--clone", metavar="WAV", help="speak in the voice of this recording (~5-15 s, clean)")
    voice.add_argument("--design", metavar="DESCRIPTION", help="invent a voice from a description")
    voice.add_argument("--style", metavar="INSTRUCTION", help="free-form delivery instruction (tone, pace, role)")
    ap.add_argument("--clone-text", help="what the --clone recording says (default: transcribed with hex)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    jobs = []  # (name, text, output path)
    if args.text:
        jobs.append(("text", args.text, Path(args.out or "ming.wav")))
    for src in args.inputs:
        text = sys.stdin.read() if src == "-" else Path(src).read_text()
        stem = "stdin" if src == "-" else Path(src).stem
        if args.out and (len(args.inputs) > 1 or Path(args.out).is_dir()):
            Path(args.out).mkdir(parents=True, exist_ok=True)
            out = Path(args.out) / f"{stem}.wav"
        elif args.out:
            out = Path(args.out)
        else:
            out = Path(f"{stem}.wav") if src == "-" else Path(src).with_suffix(".wav")
        jobs.append((src, text, out))
    if not jobs:
        ap.error("nothing to render: give text files, - for stdin, or --text")

    kw = {"task": "IP", "controls": {"ip": args.voice}, "use_zero_spk_emb": True}
    if args.clone:
        said = args.clone_text or transcribe(args.clone)
        if not said:
            sys.exit("couldn't transcribe the --clone recording: pass --clone-text")
        log(f"cloning from {args.clone}: {said!r}")
        kw = {
            "task": "TTS",
            "language_id": "en",
            "prompt_wav_path": args.clone,
            "prompt_text": said,
            "use_spk_emb": True,
        }
    elif args.design:
        kw = {"task": "VOICE_DESIGN", "controls": {"style": args.design}, "use_zero_spk_emb": True}
    elif args.style:
        kw = {"task": "FREEFORM", "instruction": args.style}

    import torch

    free, _ = torch.cuda.mem_get_info()
    if free / 2**30 < NEED_VRAM:
        sys.exit(
            f"only {free / 2**30:.1f} GiB of VRAM free; Ming needs ~{NEED_VRAM} GiB "
            "(the local LLM server is the usual holder)"
        )
    patch_torchaudio()
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")  # it logs every prompt at INFO
    sys.path.insert(0, str(HOME / "repo"))
    from ming_tts import MingTTS

    t = time.monotonic()
    model = MingTTS(str(HOME / "model"), device="cuda:0", text_normalization=False)
    log(f"loaded in {time.monotonic() - t:.1f} s")
    rate = model.sample_rate
    gap = np.zeros(int(PAUSE * rate), np.float32)
    for name, text, out in jobs:
        parts, t0 = [], time.monotonic()
        paras = paragraphs(text)
        for i, p in enumerate(paras, 1):
            torch.manual_seed(args.seed)
            t = time.monotonic()
            wav = model.synthesize(text=p, **kw).squeeze().float().cpu().numpy()
            parts += [wav, gap]
            log(f"  {name} {i}/{len(paras)}: {len(wav) / rate:.1f} s of audio in {time.monotonic() - t:.1f} s")
        out.parent.mkdir(parents=True, exist_ok=True)
        audio = np.concatenate(parts[:-1]) if parts else np.zeros(0, np.float32)
        sf.write(out, audio, rate)
        log(f"{out}  ({len(audio) / rate:.1f} s, rendered in {time.monotonic() - t0:.1f} s)")


if __name__ == "__main__":
    main()
