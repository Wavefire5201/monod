"""Two-stage wake word: cheap candidates, confirmed by a real speech recognizer.

The keyword spotter alone misses "Hermes" in ~half of varied voices at any threshold that keeps false wakes
down (tests/wake_eval.py). So it runs loose, and every candidate is checked by transcribing the audio:

- candidates: the loose keyword spotter firing, or checkpoints early in each stretch of speech (Silero VAD),
  which catch what the spotter's beam never finds;
- confirmation: `hex transcribe` (~70 ms) of the speech so far, which must hold the wake phrase at the start
  of a sentence: "Hey Hermes, …", "Okay. Hermes, …", not "I left Hermes running".

Without a transcriber (hex not running) the spotter decides alone, at the old strict thresholds.
"""

import collections
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm
import sherpa_onnx

ROOT = Path(__file__).resolve().parent
KWS_DIR = ROOT / "models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
VAD_MODEL = ROOT / "models/silero_vad.onnx"
SR = 16000

LEAD = r"hey|hay|ok|okay|hi|yo|hello|oi"
BREAK = r"(?:^|[.!?,;:]\s*|\s-\s*)"  # the start, or a sentence/clause break the recognizer punctuated
END = r"(?=$|[\s.,!?;:'-])"
EXACT = r"herm[eè]s"  # the word itself counts as a sentence's first or second word ("Yo" often comes out "You")
# Near-misses the recognizer makes of a quick "Hermes"; only count after "hey"/"okay"/...
FUZZY = (
    r"herm(?:ie|y|ee|i|u)?[sz]|herm(?:y|ie|e)'s|her\s?mees|her\s?me'?s|harmes|herpes|hurries|herbie'?s|herbies|hermease"
)
# hex's spellings of "mono" (tests/wake_spellings.py); "mano"/"manu" were seen once each (short of the two-sightings
# rule), kept because the speaker gate covers other voices saying them. No "-" boundary ("mono-phonic"),
# and "mono audio", "Manu's", "mano a mano", "mono tasking" (hex drops the hyphen) are ordinary phrases.
MONO = r"mono|monno|moño|moe\s?no|mo\s?no|mano|manu"
MONO_LEAD = LEAD + "|you"  # "Yo" often comes out "You"
MONO_END = r"(?=$|[\s.,!?;:'])(?!\s+audio\b|'s\b|\s+a\s+mano\b|\s+task(?:ing)?\b)"


@dataclass(frozen=True)
class Phrase:
    name: str
    strict: tuple  # fire on their own (used only when no transcriber answers)
    loose: tuple  # candidates for confirmation
    regex: re.Pattern  # the phrase in a transcript; group "lead"/"lead2" is the lead word
    prefix: re.Pattern  # leading phrase to drop from a follow-up turn's transcript
    ready: tuple  # phrases announced in the "ready" event


PHRASES = {
    "hermes": Phrase(
        "hermes",
        ("hey hermes", "ok hermes", "hermes#0.1"),
        ("hey hermes#0.01", "ok hermes#0.01", "hermes#0.01", "hermies#0.01", "hermez#0.01", "her mees#0.01"),
        re.compile(
            rf"{BREAK}(?:(?:(?P<lead>[\w']+)[\s,]+)?(?P<word>{EXACT})|(?P<lead2>{LEAD})[\s,]+(?P<fuzzy>{FUZZY}))"
            rf"{END}",
            re.I,
        ),
        re.compile(r"^\s*((hey|ok|okay|hi)[\s,]+)?hermes\b[\s,.!?]*", re.I),
        ("hey hermes", "ok hermes", "hermes"),
    ),
    "mono": Phrase(
        "mono",
        ("hey mono", "ok mono"),
        (
            "hey mono#0.01",
            "ok mono#0.01",
            "hey moe no#0.01",
            "hey mo no#0.01",
            "hey mano#0.01",
            "ok mano#0.01",
            "hey manu#0.01",
            "ok manu#0.01",
        ),
        # always behind a lead word: bare "mono" is an ordinary word
        re.compile(rf"{BREAK}(?P<lead>{MONO_LEAD})[\s,.!?]+(?P<word>{MONO}){MONO_END}", re.I),
        re.compile(rf"^\s*(?:{MONO_LEAD})[\s,.!?]+(?:{MONO})\b[\s,.!?]*", re.I),
        ("hey mono", "ok mono"),
    ),
}


def find_wake(text, phrase=PHRASES["hermes"]):
    """The wake phrase's match in a transcript, or None."""
    return phrase.regex.search(text or "")


def strip_wake(text, phrase=PHRASES["hermes"]):
    """Drop everything up to and including the wake phrase (and the punctuation after it)."""
    m = find_wake(text, phrase)
    if not m:
        return text.strip()
    return re.sub(r"^[\s.,!?;:-]+", "", text[m.end() :]).strip()


def label(m, phrase=PHRASES["hermes"]):
    g = m.groupdict()
    lead = (g.get("lead") or g.get("lead2") or "").lower()
    lead = {"okay": "ok", "hay": "hey", "you": "yo"}.get(lead, lead)
    return f"{lead}_{phrase.name}" if re.fullmatch(LEAD, lead) else phrase.name


def keywords_text(phrases, boost, threshold):
    """Plain phrases in the KWS keyword format: tokens :boost #threshold @label."""
    sp = spm.SentencePieceProcessor(model_file=str(KWS_DIR / "bpe.model"))
    lines = []
    for spec in phrases:
        p, _, thr = spec.partition("#")
        toks = " ".join(sp.encode(p.strip().upper(), out_type=str))
        lines.append(f"{toks} :{boost} #{thr or threshold} @{p.strip().lower().replace(' ', '_')}")
    return "\n".join(lines)


def make_kws(phrases, boost=2.0, threshold=0.2, paths=16):
    with tempfile.NamedTemporaryFile("w", suffix=".keywords") as kw_file:  # read once, while loading
        kw_file.write(keywords_text(phrases, boost, threshold) + "\n")
        kw_file.flush()
        return _load_kws(kw_file.name, boost, threshold, paths)


def _load_kws(kw_file, boost, threshold, paths):
    return sherpa_onnx.KeywordSpotter(
        tokens=str(KWS_DIR / "tokens.txt"),
        encoder=str(KWS_DIR / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"),
        decoder=str(KWS_DIR / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
        joiner=str(KWS_DIR / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"),
        keywords_file=kw_file,
        num_threads=1,
        max_active_paths=paths,
        keywords_score=boost,
        keywords_threshold=threshold,
        num_trailing_blanks=1,
    )


def make_vad(min_silence=0.1):
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = min_silence
    cfg.silero_vad.min_speech_duration = 0.1
    cfg.silero_vad.max_speech_duration = 20
    cfg.sample_rate = SR
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)


@dataclass
class Wake:
    keyword: str  # hey_hermes, ok_hermes, hermes, ...
    audio: np.ndarray  # the speech so far, from the start of the stretch that held the wake phrase
    text: str  # its transcript ("" when the spotter decided alone)
    how: str  # "kws", "speech" (a VAD checkpoint), or "strict" (no transcriber)


class WakeDetector:
    """feed(block) → Wake or None. transcribe(samples) → text, or None when it can't answer right now."""

    CHECKS = (0.6, 1.1, 1.7, 2.4, 3.2)  # s of speech in a stretch at which to look for the wake phrase
    PREROLL = 0.5  # s before the VAD noticed speech that belong to it
    KEEP = 8.0  # s of audio kept
    WINDOW = 5.0  # s at most sent to the recognizer

    def __init__(self, transcribe, vad=None, phrase=PHRASES["hermes"]):
        """vad: a make_vad() to share (the engine's; the detector only runs while the engine is idle)."""
        self.transcribe = transcribe
        self.phrase = phrase
        # One spotter (one copy of the model), two streams: the strict phrases alone, and strict + loose.
        self.kws = make_kws(phrase.strict, 2.0, 0.2)
        self.loose_kw = keywords_text(phrase.loose, 2.0, 0.01)
        self.vad = vad or make_vad()
        self.reset()

    def reset(self):
        self.ls = self.kws.create_stream(self.loose_kw)
        self.ss = self.kws.create_stream()
        self.vad.reset()
        self.buf = collections.deque()
        self.n = 0  # samples fed so far
        self.kept = 0  # samples in buf
        self.onset = None  # sample index where the current stretch of speech began
        self.speech = 0.0  # s of speech in it
        self.quiet = 0.0
        self.next_check = 0
        self.checked_at = -1  # self.n at the last transcription
        self.hex_down = False

    def audio_since(self, start):
        x = np.concatenate(self.buf) if self.buf else np.zeros(0, np.float32)
        return x[max(0, len(x) - (self.n - start)) :]

    def _spot(self, kws, s, block):
        s.accept_waveform(SR, block)
        hit = ""
        while kws.is_ready(s):
            kws.decode_stream(s)
            r = kws.get_result(s)
            if r:
                kws.reset_stream(s)
                hit = r
        return hit

    def _confirm(self, how):
        start = self.onset if self.onset is not None else self.n - int(3.0 * SR)
        start = max(start, self.n - int(self.WINDOW * SR))
        audio = self.audio_since(start)
        self.checked_at = self.n
        text = self.transcribe(audio)
        if text is None:
            self.hex_down = True
            return None
        self.hex_down = False
        m = find_wake(text, self.phrase)
        if not m:
            return None
        return Wake(label(m, self.phrase), self.audio_since(start if self.onset is None else self.onset), text, how)

    def feed(self, block):
        self.buf.append(block)
        self.n += len(block)
        self.kept += len(block)
        while self.kept - len(self.buf[0]) > self.KEEP * SR:
            self.kept -= len(self.buf.popleft())
        dt = len(block) / SR

        self.vad.accept_waveform(block)
        speaking = self.vad.is_speech_detected()
        while not self.vad.empty():
            self.vad.pop()
        if speaking:
            if self.onset is None:
                self.onset = max(0, self.n - int((self.PREROLL + dt) * SR))
                self.speech, self.next_check = 0.0, 0
            self.speech += dt
            self.quiet = 0.0
        elif self.onset is not None:
            self.quiet += dt

        strict = self._spot(self.kws, self.ss, block)
        loose = self._spot(self.kws, self.ls, block)

        wake = None
        if loose or strict:
            wake = self._confirm("kws")
            if wake is None and strict and self.hex_down:
                return Wake(strict, self.audio_since(self.onset or self.n - 2 * SR), "", "strict")
        elif self.onset is not None:
            due = self.next_check < len(self.CHECKS) and self.speech >= self.CHECKS[self.next_check]
            # a short stretch that just ended gets one look at the whole of it
            ended = self.quiet >= 0.4 and self.speech < self.CHECKS[-1] and self.checked_at < self.n - int(0.3 * SR)
            if due:
                while self.next_check < len(self.CHECKS) and self.speech >= self.CHECKS[self.next_check]:
                    self.next_check += 1
            if (due or ended) and not self.hex_down or (due and self.next_check == 1):
                wake = self._confirm("speech")
        if self.onset is not None and self.quiet >= 0.45:
            self.onset = None  # the stretch is over
        if wake:
            self.reset()
        return wake
