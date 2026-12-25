"""Wake word accuracy: streams the eval sets through wake.WakeDetector with hex confirming, as the engine does.

Sets: pos/hard from tests/wake_clips.py (--wake mono: data/mono/); upos/uhard = the user's own pos+req / hard
clips (record_clips.py); "user" = your own hex dictation recordings (real voice, real mic; the
ones that say "Hermes" or "mono" are left out); "libri" = LibriSpeech test-clean as .wav under $MONO_EVAL/LibriSpeech
(optional: fetch https://www.openslr.org/resources/12/test-clean.tar.gz and convert the .flac to 16 kHz .wav).
--speaker me applies speaker.SpeakerCheck.check (head or tail) to each confirmed wake's audio, as the
engine does (default any: the ungated numbers). Needs the hex service. --no-confirm measures the keyword spotter alone (the old behaviour).
Run: .venv/bin/python tests/wake_eval.py [--no-confirm] [--wake mono|hermes] [--speaker me|any] [pos hard upos uhard user libri]
2026-12-08: recall 95.3% (spotter alone: 50.5%), confusables 2/300 (21/300), 0 false wakes in 0.6 h of
dictation and 1.5 h of LibriSpeech.
2026-12-10 hermes re-run: recall 95.3%, confusables 1/300, 0 false wakes in 0.63 h of dictation.
2026-12-10 --wake mono: user's clips 19/20 = 95.0% (the miss is a near-silent clip hex hears no speech in); synthetic
recall 72.7% (hex mishears the TTS "Mono" as Mona/Mana/Milo; "Yo Mono" is the worst; the full-clip transcript alone
matches 63%); confusables 4/300 = 1.3% (hex hears "Hey Mona/Moto/Bono" as "Hey, Mono." and "mono-tasking" as "Mono,
to ask you this"); 0 false wakes in 0.63 h of dictation and 1.54 h of LibriSpeech. No upos hard clips exist (uhard skipped).
Caveats: ungated mono confusables are 4/300 (1.3%), above the 1% bar and above hermes' 2/300. The gated 0/300 only shows
the gate rejects synthetic voices; it says nothing about the user's own near-misses (uhard is empty: the user chose not
to record more). The gated upos 19/20 is in-sample (those clips are in the voiceprint); the held-out evidence is
speaker_eval's 0% upos rejects.
2026-12-10 --wake mono --speaker me (voiceprint from tests/enroll.py --add-user-clips): hard 0/300 woke (the gate
rejected the 4 ungated wakes); upos 19/20 = 95.0% (0 rejected; the same near-silent miss); user 0 false wakes in
0.63 h, libri 0 in 1.54 h (0 rejected: nothing to reject); synthetic pos 3/600 (gate rejected 433 of the 436
wakes: other voices, as intended, reference only).
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path(os.environ.get("MONO_EVAL", Path.home() / ".cache/mono-voice-eval"))
HEX = Path.home() / ".local/share/hex/history-audio"
SR = 16000
_det = None
_calls = 0
_sc = None  # --speaker me: the engine's check, applied to each confirmed wake's audio


def load(path):
    with wave.open(str(path)) as w:
        rate, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        x = np.frombuffer(w.readframes(n), "<i2").astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if rate != SR:
        x = np.interp(np.arange(0, len(x), rate / SR), np.arange(len(x)), x).astype(np.float32)
    return x


def said(word):
    """Recordings whose hex transcript holds the word."""
    return {
        e["recording"]
        for e in json.loads(
            subprocess.run(
                ["hex", "history", "--json", "--limit", "10000", "--grep", word], capture_output=True, text=True
            ).stdout
            or "{}"
        ).get("entries", [])
    }


def sets(wake):
    skip = said("hermes") | said("mono")
    d = DATA / "data" / ("mono" if wake == "mono" else "")
    return {
        "pos": sorted((d / "pos").glob("*.wav")),
        "hard": sorted((d / "hard").glob("*.wav")),
        "upos": sorted((DATA / "user/pos").glob("*.wav")) + sorted((DATA / "user/req").glob("*.wav")),
        "uhard": sorted((DATA / "user/hard").glob("*.wav")),
        "user": [p for p in sorted(HEX.glob("*.wav")) if str(p) not in skip],
        "libri": sorted((DATA / "LibriSpeech").rglob("*.wav"))[::4],
    }


def hex_tx(samples):
    """hex transcribe, waiting out "busy"/"transport" (the workers share one hex)."""
    global _calls
    _calls += 1
    fd, path = tempfile.mkstemp(suffix=".wav", dir=os.environ.get("XDG_RUNTIME_DIR"))
    os.close(fd)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    try:
        for _ in range(200):
            o = subprocess.run(["hex", "transcribe", path, "--json"], capture_output=True, text=True)
            try:
                r = json.loads(o.stdout)
            except ValueError:
                r = {}
            if r.get("status") == "transcript":
                return r.get("text", "")
            if r.get("code") == "no-speech":
                return ""
            if r.get("code") not in ("busy", "transport"):  # transport: hex garbles a reply under parallel load
                return None
            time.sleep(0.02)
        return ""  # as the engine: busy is no wake
    finally:
        Path(path).unlink()


def init(confirm, name, gate=False):
    global _det, _sc
    import wake

    if gate:
        import speaker

        _sc = speaker.SpeakerCheck()
        assert _sc.loaded, "no voiceprint: run tests/enroll.py"
    _det = wake.WakeDetector(hex_tx if confirm else (lambda _s: None), phrase=wake.PHRASES[name])


def run_file(path):
    global _calls
    _calls = 0
    _det.reset()
    x = np.concatenate([load(path), np.zeros(SR, np.float32)])
    hits, rejected = [], 0
    for i in range(0, len(x), 1600):
        w = _det.feed(x[i : i + 1600])
        if w and _sc is not None and not _sc.check(w.audio)[0]:
            rejected += 1
        elif w:
            hits.append((round((i + 1600) / SR, 2), w.keyword, w.how, w.text))
    return str(path), len(x) / SR, hits, _calls, rejected


def main():
    args = sys.argv[1:]
    confirm = "--no-confirm" not in args
    name = args[args.index("--wake") + 1] if "--wake" in args else "mono"
    gate = args[args.index("--speaker") + 1] == "me" if "--speaker" in args else False
    skip = {name, args[args.index("--speaker") + 1]} if "--speaker" in args else {name}
    want = [a for a in args if not a.startswith("--") and a not in skip] or ["pos", "hard", "user"]
    with ProcessPoolExecutor(6, initializer=init, initargs=(confirm, name, gate)) as ex:
        for k, files in sets(name).items():
            if k not in want:
                continue
            if not files:
                print(f"{k:6} no clips, skipped", flush=True)
                continue
            res = list(ex.map(run_file, files, chunksize=2))
            hours = sum(r[1] for r in res) / 3600
            n_hit, n_trig = sum(bool(r[2]) for r in res), sum(len(r[2]) for r in res)
            if k in ("pos", "upos"):
                summ = f"recall {n_hit}/{len(res)} = {n_hit / len(res):.1%}"
            elif k in ("hard", "uhard"):
                summ = (
                    f"confusables woke {n_hit}/{len(res)}: "
                    + "; ".join(r[2][0][3] or r[2][0][2] for r in res if r[2])[:200]
                )
            else:
                summ = f"{n_trig} false wakes in {hours:.2f} h" + "".join(
                    f"\n         {Path(r[0]).name} @{h[0]}s {h[2]}: {h[3]!r}" for r in res for h in r[2]
                )
            print(
                f"{k:6} {summ}   (hex checks {sum(r[3] for r in res) / hours:.0f}/h of audio"
                + (f"; speaker gate rejected {sum(r[4] for r in res)} wakes" if gate else "")
                + ")",
                flush=True,
            )


if __name__ == "__main__":
    main()
