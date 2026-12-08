"""Always-on wake word listener. Emits JSON lines on stdout for the overlay.

Events: ready, state {idle|listening|finishing}, wake {keyword}, level {rms},
partial {text}, final {text}, error {message}.
Stdin commands: "trigger" (fake a wake), "cancel".
"""

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sentencepiece as spm
import sherpa_onnx

ROOT = Path(__file__).resolve().parent
KWS_DIR = ROOT / "models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
VAD_MODEL = ROOT / "models/silero_vad.onnx"
SR = 16000
BLOCK = 1600  # 100 ms

# "phrase#threshold" overrides --threshold for that phrase; short phrases need a lower one.
DEFAULT_PHRASES = ["hey hermes", "ok hermes", "hermes#0.1"]


def emit(kind, **data):
    sys.stdout.write(json.dumps({"type": kind, **data}) + "\n")
    sys.stdout.flush()


def keywords_text(phrases, boost, threshold):
    """Turn plain phrases into the KWS keyword format: tokens :boost #threshold @label."""
    sp = spm.SentencePieceProcessor(model_file=str(KWS_DIR / "bpe.model"))
    lines = []
    for spec in phrases:
        p, _, thr = spec.partition("#")
        toks = " ".join(sp.encode(p.strip().upper(), out_type=str))
        label = p.strip().lower().replace(" ", "_")
        lines.append(f"{toks} :{boost} #{thr or threshold} @{label}")
    return "\n".join(lines)


def make_kws(phrases, boost, threshold):
    kw_file = Path(tempfile.gettempdir()) / f"hermes-wake-{os.getpid()}.keywords"
    kw_file.write_text(keywords_text(phrases, boost, threshold) + "\n")
    return sherpa_onnx.KeywordSpotter(
        tokens=str(KWS_DIR / "tokens.txt"),
        encoder=str(KWS_DIR / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"),
        decoder=str(KWS_DIR / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
        joiner=str(KWS_DIR / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"),
        keywords_file=str(kw_file),
        num_threads=1,
        max_active_paths=4,
        keywords_score=boost,
        keywords_threshold=threshold,
        num_trailing_blanks=1,
    )


def make_vad():
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.1
    cfg.sample_rate = SR
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)


WAKE_PREFIX = re.compile(r"^\s*((hey|ok|okay|hi)[\s,]+)?hermes\b[\s,.!?]*", re.I)


class Transcriber:
    """Runs `hex transcribe` on a snapshot of the utterance, one job at a time."""

    def __init__(self, model):
        self.model = model
        self.dir = Path(os.environ.get("XDG_RUNTIME_DIR", tempfile.gettempdir())) / "hermes-wake"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.busy = threading.Lock()
        self.n = 0

    def run(self, samples, retries=0):
        self.n += 1
        path = self.dir / f"utt-{self.n % 4}.wav"
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        cmd = ["hex", "transcribe", str(path), "--json"]
        if self.model:
            cmd += ["--model", self.model]
        text = ""
        for attempt in range(retries + 1):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
                reply = json.loads(out.stdout) if out.stdout.strip() else {}
            except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                emit("error", message=f"hex transcribe failed: {e}")
                break
            if reply.get("status") == "transcript":
                text = reply.get("text", "")
                break
            if reply.get("code") != "busy" or attempt == retries:
                emit("error", message=reply.get("message") or out.stderr.strip() or "hex transcribe failed")
                break
            time.sleep(0.15)
        return WAKE_PREFIX.sub("", text).strip()

    def final(self, samples):
        # Wait out any in-flight partial: hex serves one transcription at a time.
        with self.busy:
            return self.run(samples, retries=20)

    def partial_async(self, samples, cb):
        if not self.busy.acquire(blocking=False):
            return

        def job():
            try:
                cb(self.run(samples))
            finally:
                self.busy.release()

        threading.Thread(target=job, daemon=True).start()


class Engine:
    def __init__(self, args):
        self.args = args
        self.kws = make_kws(args.phrases, args.boost, args.threshold)
        self.kws_stream = self.kws.create_stream()
        self.vad = make_vad()
        self.tx = Transcriber(args.model)
        self.cmds = queue.Queue()
        self.reset_listen()
        self.mode = "idle"

    def reset_listen(self):
        self.utt = []
        self.heard_speech = False
        self.silence = 0.0
        self.elapsed = 0.0
        self.since_partial = 0.0
        self.last_partial = ""

    def set_mode(self, mode):
        self.mode = mode
        emit("state", state=mode)

    def wake(self, keyword):
        emit("wake", keyword=keyword)
        self.reset_listen()
        self.vad.reset()
        self.set_mode("listening")

    def finish(self, cancelled=False):
        self.set_mode("finishing")
        audio = np.concatenate(self.utt) if self.utt else np.zeros(0, np.float32)
        text = "" if cancelled or not self.heard_speech else self.tx.final(audio)
        emit("final", text=text, cancelled=cancelled or not text)
        self.kws_stream = self.kws.create_stream()
        self.set_mode("idle")

    def on_partial(self, text):
        if self.mode == "listening" and text and text != self.last_partial:
            self.last_partial = text
            emit("partial", text=text)

    def feed(self, block):
        dt = len(block) / SR
        rms = float(np.sqrt(np.mean(block**2))) if len(block) else 0.0
        while not self.cmds.empty():
            c = self.cmds.get()
            if c == "trigger" and self.mode == "idle":
                self.wake("manual")
            elif c == "cancel" and self.mode == "listening":
                self.finish(cancelled=True)

        if self.mode == "idle":
            self.kws_stream.accept_waveform(SR, block)
            while self.kws.is_ready(self.kws_stream):
                self.kws.decode_stream(self.kws_stream)
                kw = self.kws.get_result(self.kws_stream)
                if kw:
                    self.kws.reset_stream(self.kws_stream)
                    self.wake(kw)
                    break
            return

        if self.mode != "listening":
            return
        emit("level", rms=round(rms, 4))
        self.utt.append(block)
        self.elapsed += dt
        self.since_partial += dt
        self.vad.accept_waveform(block)
        speaking = self.vad.is_speech_detected()
        while not self.vad.empty():
            self.vad.pop()
        if speaking:
            self.heard_speech = True
            self.silence = 0.0
        else:
            self.silence += dt

        if self.heard_speech and self.since_partial >= self.args.partial_every:
            self.since_partial = 0.0
            self.tx.partial_async(np.concatenate(self.utt), self.on_partial)

        if self.heard_speech and self.silence >= self.args.end_silence:
            self.finish()
        elif not self.heard_speech and self.elapsed >= self.args.no_speech_timeout:
            self.finish(cancelled=True)
        elif self.elapsed >= self.args.max_seconds:
            self.finish()

    def read_stdin(self):
        for line in sys.stdin:
            self.cmds.put(line.strip())
        # EOF: the overlay (our parent) is gone, so stop holding the mic.
        if not self.args.keep_alive:
            os._exit(0)

    def run_mic(self):
        import sounddevice as sd

        threading.Thread(target=self.read_stdin, daemon=True).start()
        q = queue.Queue()

        def cb(indata, _frames, _time, _status):
            q.put(indata[:, 0].copy())

        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK,
                            device=self.args.device, callback=cb):
            emit("ready", phrases=self.args.phrases)
            self.set_mode("idle")
            while True:
                self.feed(q.get())

    def run_file(self, path, realtime):
        """Test mode: stream a WAV (any rate, mono) through the same path, then pad silence."""
        with wave.open(path) as w:
            rate, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), "<i2").astype(np.float32) / 32768
        if rate != SR:
            x = np.interp(np.arange(0, len(x), rate / SR), np.arange(len(x)), x).astype(np.float32)
        x = np.concatenate([np.zeros(SR // 2, np.float32), x, np.zeros(SR * 4, np.float32)])
        emit("ready", phrases=self.args.phrases)
        self.set_mode("idle")
        for i in range(0, len(x), BLOCK):
            self.feed(x[i:i + BLOCK])
            if realtime:
                time.sleep(BLOCK / SR)
        time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phrase", dest="phrases", action="append",
                    help="wake phrase (repeatable); default: hey hermes / ok hermes / hermes")
    ap.add_argument("--boost", type=float, default=2.0, help="keyword boost (higher = easier)")
    ap.add_argument("--threshold", type=float, default=0.2, help="trigger threshold (higher = stricter)")
    ap.add_argument("--device", default=None, help="input device name or index")
    ap.add_argument("--model", default=None, help="hex model id (default: hex's selected model)")
    ap.add_argument("--end-silence", type=float, default=1.2)
    ap.add_argument("--no-speech-timeout", type=float, default=5.0)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--partial-every", type=float, default=0.45)
    ap.add_argument("--keep-alive", action="store_true", help="keep listening after stdin closes")
    ap.add_argument("--file", help="feed a WAV instead of the mic (testing)")
    ap.add_argument("--realtime", action="store_true", help="with --file, pace at real time")
    args = ap.parse_args()
    args.phrases = args.phrases or DEFAULT_PHRASES
    if args.device and args.device.isdigit():
        args.device = int(args.device)

    eng = Engine(args)
    try:
        if args.file:
            eng.run_file(args.file, args.realtime)
        else:
            eng.run_mic()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
