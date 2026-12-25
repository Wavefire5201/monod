"""Prompt the user through recording wake clips -> $MONO_EVAL/user/{pos,req,hard}/NNN.wav + manifest.json.

  .venv/bin/python tests/record_clips.py [--device N] [--dry-run]
Enter starts a take; it ends after 0.8 s of silence or 6 s. Then Enter keeps, r redoes, q quits.
Existing files are skipped, so rerunning resumes.
"""

import argparse
import json
import os
import queue
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wake import SR, make_vad  # noqa: E402

BLOCK = 1600
MAX_S, TAIL_S = 6.0, 0.8
ROOT = Path(os.environ.get("MONO_EVAL", "~/.cache/mono-voice-eval")).expanduser() / "user"
STYLES = ["normally", "quietly", "from across the room", "fast", "slowly", "with music playing"]
REQS = [
    "what's the weather",
    "volume 30",
    "open Firefox",
    "set a timer for ten minutes",
    "pause the music",
    "what time is it",
    "next song",
    "how much RAM am I using",
    "remind me at 3 pm to call mom",
    "show me a picture of a red panda",
    "go to youtube.com",
    "mute",
    "play some jazz",
    "turn the volume down",
    "what's on my calendar today",
    "take a screenshot",
    "lock the screen",
    "what's the capital of France",
    "tell me a joke",
    "how long is my commute",
    "previous song",
    "volume 60",
    "open the terminal",
    "set an alarm for seven am",
    "what's 15 percent of 80",
    "search for a good ramen place",
    "stop the timer",
    "read my notifications",
    "switch to workspace two",
    "how's the CPU doing",
]
HARD = [  # 5 each: monospace, Monopoly, mono audio, Hey Mona, Hey Moto, no no no
    "I switched my editor to a monospace font.",
    "Code looks better in monospace.",
    "Is this table supposed to be monospace?",
    "Pick a monospace typeface for the terminal.",
    "The monospace columns line up nicely.",
    "Let's play Monopoly tonight.",
    "I always lose at Monopoly.",
    "Who owns Boardwalk in Monopoly?",
    "We found an old Monopoly set in the attic.",
    "She bought Park Place in Monopoly.",
    "This speaker only plays mono audio.",
    "Convert the file to mono audio first.",
    "The old recording is in mono audio.",
    "Mono audio sounds flat on headphones.",
    "My mic records mono audio at sixteen kilohertz.",
    "Hey Mona, are you coming to dinner?",
    "Hey Mona, did you see that?",
    "I told her, hey Mona, wait up.",
    "Hey Mona, nice to see you again.",
    "Hey Mona, can you pass the salt?",
    "Hey Moto, how's the new phone?",
    "Hey Moto, that bike looks fast.",
    "I yelled hey Moto across the garage.",
    "Hey Moto, wait for me.",
    "Hey Moto, what's your name again?",
    "No no no, that's not what I meant.",
    "No no no, put it down.",
    "She kept saying no no no.",
    "No no no, wrong button.",
    "No no no, we agreed on Tuesday.",
]


def lines():
    pos = [("pos", ("Hey Mono." if i % 2 == 0 else "Okay Mono."), s) for s in STYLES for i in range(10)]
    return pos + [("req", f"Hey Mono, {r}", "normally") for r in REQS] + [("hard", t, "normally") for t in HARD]


def save(path, audio):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(audio.tobytes())


def wav_blocks(path):
    with wave.open(str(path)) as w:
        assert w.getnchannels() == 1
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        if w.getframerate() != SR:  # test hook only: crude resample
            n = int(len(a) * SR / w.getframerate())
            a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.int16)
    return [a[i : i + BLOCK] for i in range(0, len(a), BLOCK)]


def take(blocks, vad):
    """Collect blocks until 0.8 s of silence after speech, or 6 s."""
    vad.reset()
    got, heard, quiet = [], False, 0
    for b in blocks:
        got.append(b)
        vad.accept_waveform(b.astype(np.float32) / 32768)
        if vad.is_speech_detected():
            heard, quiet = True, 0
        elif heard:
            quiet += len(b)
        while not vad.empty():
            vad.pop()
        if len(got) * BLOCK >= MAX_S * SR or quiet >= TAIL_S * SR:
            break
    return np.concatenate(got) if got else np.zeros(0, np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake-mic", help=argparse.SUPPRESS)  # test hook: WAV as mic, no playback, auto-keep
    ap.add_argument("--limit", type=int, help=argparse.SUPPRESS)  # stop once N clips exist
    a = ap.parse_args()
    ls = lines()
    if a.dry_run:
        for s in ("pos", "req", "hard"):
            print(f"{s} {sum(1 for l in ls if l[0] == s)}", end=", " if s != "hard" else "\n")
        for s in ("pos", "req", "hard"):
            print(next(l for l in ls if l[0] == s))
        return
    man_path = ROOT / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else []
    done = {m["file"] for m in man}
    vad = make_vad(min_silence=0.1)
    fake = wav_blocks(a.fake_mic) if a.fake_mic else None
    if not fake:
        import sounddevice as sd

        dev = int(a.device) if a.device and a.device.isdigit() else a.device
        q = queue.Queue()
        stream = sd.InputStream(
            samplerate=SR,
            channels=1,
            dtype="int16",
            blocksize=BLOCK,
            device=dev,
            callback=lambda d, *_: q.put(d[:, 0].copy()),
        )
        stream.start()

        def mic():
            while True:
                yield q.get()

    n, idx, done_before = 0, {}, set(done)
    for s, text, how in ls:
        i = idx[s] = idx.get(s, -1) + 1
        rel = f"{s}/{i:03d}.wav"
        if a.limit is not None and n + len(done_before) >= a.limit:
            break
        if (ROOT / rel).exists():
            continue
        while True:
            print(f"\n[{rel}] ({len(done) + 1}/{len(ls)})\n\033[1m{how}\033[0m\n  {text}")
            if fake:
                audio = take(fake, vad)
            else:
                try:
                    if input("Enter to record, q to quit: ").strip().lower() == "q":
                        return
                except EOFError:
                    return
                while not q.empty():
                    q.get_nowait()
                print("  recording...")
                audio = take(mic(), vad)
            if len(audio) < 0.5 * SR:
                print("  too short, try again")
                if fake:
                    return
                continue
            if fake:
                break
            sd.play(audio, SR)  # default output; --device is the mic only
            sd.wait()
            try:
                k = input("Enter keeps, r redoes, q quits: ").strip().lower()
            except EOFError:
                return
            if k == "q":
                return
            if k != "r":
                break
        save(ROOT / rel, audio)
        man.append({"file": rel, "text": text, "how": how})
        done.add(rel)
        man_path.write_text(json.dumps(man, indent=1))
        n += 1


if __name__ == "__main__":
    main()
