"""Spoken replies: Phonon 31M reads the reply aloud while it is still streaming in.

Phonon (gradium/phonon-31m-en, Apache-2.0) runs on the CPU through the `ptts` Rust wheel: on galileo its
first audio comes ~25 ms after a sentence is handed over, at 11-13x real time on 2 threads, 143 MB resident.
The reply is cut into sentences as they complete (the first one may end at a comma, so speech starts sooner);
one thread synthesizes ahead, another plays, so sentences follow each other without gaps.

The model loads and warms up at wake (in the background, ~0.4 s) and is dropped after a few idle minutes, so the engine
doesn't carry it between conversations.
"""

import queue
import re
import threading
import time

import numpy as np

DEFAULT_VOICE = "Hadley"
FIRST_WORDS = 5    # the first segment of a reply may end at a comma once it has this many words
MAX_CHARS = 220    # a run-on segment is cut at a space past this
RATE = 24000       # Phonon speaks at 24 kHz


# A sentence ends at . ! ? … (plus closing quotes/brackets) followed by whitespace. "3.5" and "e.g.x" don't.
END = re.compile(r"[.!?…]+[\"')\]]*\s+")
CLAUSE = re.compile(r"[,;:]\s+|\s[-–—]\s+")
MONTHS = dict(zip("jan feb mar apr may jun jul aug sep oct nov dec".split(),
                  "January February March April May June July August September October November December".split()))
MONTH = re.compile(r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.? (?=\d)")  # "Dec 12" said "deck 12"
ALNUM = re.compile(r"[^0-9a-z]")
ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|vs|etc|e\.g|i\.e|approx|No)\.\s+$", re.I)


def segments(text, final, first):
    """Split off the complete segments at the start of text. Returns (segments, characters consumed)."""
    out, pos = [], 0
    while True:
        rest = text[pos:]
        cut = None
        for m in END.finditer(rest):
            if not ABBREV.search(rest[:m.end()]):
                cut = m.end()
                break
        if first and not out:
            for m in CLAUSE.finditer(rest):
                if cut is not None and m.end() >= cut:
                    break
                if len(rest[:m.start()].split()) >= FIRST_WORDS:
                    cut = m.end()
                    break
        if cut is None and len(rest) > MAX_CHARS:
            sp = rest.rfind(" ", 0, MAX_CHARS)
            cut = sp + 1 if sp > 0 else None
        if cut is None:
            break
        if re.search(r"\w", rest[:cut]):
            out.append(rest[:cut].strip())
        pos += cut
    if final and re.search(r"\w", text[pos:]):
        out.append(text[pos:].strip())
    if final:
        pos = len(text)
    return out, pos


def letters(text):
    return ALNUM.sub("", text.lower())


def after(text, n):
    """Index in text just past its first n letters/digits."""
    if n == 0:
        return 0
    seen = 0
    for i, ch in enumerate(text.lower()):
        if ch.isascii() and ch.isalnum():
            seen += 1
            if seen == n:
                return i + 1
    return len(text)


def speakable(seg):
    """What reaches the voice: markdown leftovers dropped, symbols said as words."""
    seg = re.sub(r"[*_#`~|<>\[\]{}]", "", seg)
    seg = MONTH.sub(lambda m: MONTHS[m.group(1).lower()[:3]] + " ", seg)
    seg = seg.replace("&", " and ").replace("%", " percent").replace("°", " degrees")
    return re.sub(r"\s+", " ", seg).strip()


class SoundSink:
    """The default output through PortAudio (PipeWire), opened per utterance."""

    def __init__(self, rate, device=None):
        import sounddevice as sd
        self.stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32", device=device,
                                      latency="low")
        self.stream.start()
        self.latency = self.stream.latency

    def write(self, x):
        self.stream.write(x.reshape(-1, 1))

    def close(self, drop=False):
        if drop:
            self.stream.abort()
        else:
            time.sleep(self.latency)  # let what's queued play out
            self.stream.stop()
        self.stream.close()


class FileSink:
    """Writes each utterance to a numbered WAV instead of playing it (tests; --voice-device file:PATH)."""

    count = 0

    def __init__(self, rate, path):
        import wave
        FileSink.count += 1
        base = path[:-4] if path.endswith(".wav") else path
        self.f = wave.open(f"{base}-{FileSink.count}.wav", "wb")
        self.f.setnchannels(1)
        self.f.setsampwidth(2)
        self.f.setframerate(rate)

    def write(self, x):
        self.f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    def close(self, drop=False):
        self.f.close()


def open_sink(rate, device):
    if isinstance(device, str) and device.startswith("file:"):
        return FileSink(rate, device[5:])
    return SoundSink(rate, device)


class Speaker:
    """feed(reply_so_far) as it streams, feed(reply, final=True) at the end, stop() to cut it off.
    on_done() is called once the last word of a finished reply has been played."""

    SLICE = 480  # samples written at a time (20 ms at 24 kHz), so stop() takes effect within one slice

    def __init__(self, voice=DEFAULT_VOICE, device=None, idle_unload=300.0, threads=2, sink=open_sink):
        self.voice = voice
        self.device = device
        self.idle_unload = idle_unload
        self.threads = threads
        self.sink = sink
        self.tts = None
        self.load_lock = threading.Lock()
        self.segs = queue.Queue()
        self.chunks = queue.Queue()
        self.gen = 0
        self.lock = threading.Lock()
        self.text = ""        # the reply so far, as last fed
        self.done = ""        # letters of it already handed to synthesis (markdown cleanup shifts characters)
        self.first = True     # the next segment is the reply's first
        self.pending = 0      # segments of this generation not yet fully played
        self.closing = False  # final text received for this generation
        self.on_done = lambda: None
        self.on_start = lambda: None  # the first audio of a reply is going out
        self.error = None
        threading.Thread(target=self._synth, daemon=True, name="speech-synth").start()
        threading.Thread(target=self._play, daemon=True, name="speech-play").start()

    @property
    def speaking(self):
        """True from the first segment of a reply until its last word has played (or stop())."""
        return self.pending > 0 or (self.text != "" and not self.closing)

    def warm(self):
        """Load the model in the background (at wake, while the brain thinks)."""
        threading.Thread(target=self._model, daemon=True).start()

    def _model(self):
        with self.load_lock:
            if self.tts is None:
                import ptts
                ptts.set_num_threads(self.threads)
                tts = ptts.TTS(lang="en", quant="q8_0", voice=self.voice)
                for _ in tts.stream("Okay."):  # the first synthesis after loading is ~6x slower
                    pass
                self.tts = tts
            return self.tts

    def feed(self, text, final=False):
        with self.lock:
            if self.closing:
                return
            if not letters(text).startswith(self.done):
                # The reply restarted: the brain's text before a tool call was commentary (already spoken) and the
                # answer follows it. Carry on with the new text.
                self.done, self.first = "", True
            self.text = text or " "
            start = after(text, len(self.done))
            segs, used = segments(text[start:], final, self.first)
            self.done += letters(text[start:start + used])
            for s in segs:
                s = speakable(s)
                if not s:
                    continue
                self.first = False
                self.pending += 1
                self.segs.put((self.gen, s))
            if final:
                self.closing = True
                self.segs.put((self.gen, None))

    def stop(self):
        """Cut off whatever is playing or queued, at once."""
        with self.lock:
            self.gen += 1
            self._clear()

    def _clear(self):
        self.text, self.done, self.first, self.pending, self.closing = "", "", True, 0, False

    def _synth(self):
        while True:
            try:
                gen, seg = self.segs.get(timeout=self.idle_unload)
            except queue.Empty:
                with self.load_lock:
                    self.tts = None  # idle: give the memory back
                continue
            if gen != self.gen:
                continue
            if seg is None:
                self.chunks.put((gen, None))
                continue
            try:
                tts = self._model()
                for ch in tts.stream(seg):
                    if gen != self.gen:
                        break
                    self.chunks.put((gen, np.asarray(ch, np.float32)))
            except Exception as e:  # a voice that never speaks shouldn't take the engine down
                self.error = str(e)
            self.chunks.put((gen, "end-of-segment"))

    def _play(self):
        out = None
        while True:
            try:
                gen, ch = self.chunks.get(timeout=1.0)
            except queue.Empty:
                continue
            if gen != self.gen:
                if out is not None:
                    out.close(drop=True)
                    out = None
                continue
            if isinstance(ch, str):  # a segment finished
                with self.lock:
                    if gen == self.gen:
                        self.pending = max(0, self.pending - 1)
                continue
            if ch is None:  # the reply is over
                if out is not None:
                    out.close()
                    out = None
                with self.lock:
                    mine = gen == self.gen
                    if mine:
                        self._clear()
                if mine:
                    self.on_done()
                continue
            try:
                if out is None:
                    out = self.sink(RATE, self.device)
                    self.on_start()
                for i in range(0, len(ch), self.SLICE):
                    if gen != self.gen:
                        break
                    out.write(ch[i:i + self.SLICE])
            except Exception as e:
                self.error = str(e)
                out = None
