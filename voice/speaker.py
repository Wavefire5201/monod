"""Speaker check: is the voice that said the wake phrase the enrolled user's? Cosine of a sherpa-onnx speaker
embedding against a voiceprint (the mean embedding of the user's dictations), CPU, one thread.

Model choice, tests/speaker_eval.py 2026-12-10: enrolled on 61 even-numbered hex dictations (first 10 s each); user
= 61 held-out odd dictations (2 s) + the 20 "Hey/Okay Mono" clips (1.5 s); impostors = 300 synthetic LibriTTS-R
"Hey Mono" voices, 262 LibriSpeech clips, 32 Phonon clips (incl. mono's own voice, Hadley). Threshold = pooled
user scores' 2% quantile, rounded down. Rejects odd/upos, accepts of other voices, median ms per embedding:

  campplus   thr 0.41  rejects 0.0% / 5.0%  accepts 0.2%  16 ms
  wespeaker  thr 0.44  rejects 0.0% / 0.0%  accepts 0.5%  16 ms   <- chosen
  titanet    thr 0.35  rejects 0.0% / 0.0%  accepts 0.3%  13 ms

The pooled user reject rate is <= 2% by construction and all three keep impostor accepts <= 1%, and campplus
rejects 1 of the 20 wake clips (wespeaker and titanet none). campplus has the fewest accepts, a gap of 1-3 clips of
594; wespeaker was chosen first and its numbers hold, titanet is a hair faster. All 32 Phonon clips (6 of them mono's own voice, Hadley) were rejected in every model.
The first call after loading costs ~21 ms. Embedding costs ~10 ms per second of audio (3 s 30 ms, 10 s 96 ms, 30 s
305 ms), so check() scores at most HEAD_S + TAIL_S = 5 s (~50 ms) however long the audio is.

Scores are of the voiced frames only (voiced(): 20 ms frames under peak - 40 dB dropped, < 0.4 s voiced = can't tell):
silence or a noise floor around a phrase dilutes the embedding (+1 s of silence took one clip from 0.70 to 0.19), and a
follow-up's audio is pre-roll + speech + trailing quiet. In speaker_eval, padded follow-up audio rejected 55% of the
user's wake clips untrimmed and 0% voiced only (wespeaker, 0.44). -30 dB also dropped weak speech frames and rejected
25% of clean held-out wake clips, so -40 dB is used.

Overlapped speech defeats the check: the reply voice mixed under the user's clip (same span) rejects the user for 30-40%
of the 20 clips at a reply -20 dB relative to them, 75-85% at -12 dB, 95-100% at -6 and 0 dB (wespeaker, 0.44;
campplus and titanet are worse). A spoken barge-in over a reply of similar loudness needs echo cancellation or ducking
the reply; the threshold was not tuned. See speaker_eval's barge-in lines.
"""

import os
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parent
SR = 16000
HEAD_S = 3.5  # s of voiced audio scored from the start (the wake phrase, or a follow-up's first words)
TAIL_S = 1.5  # s of voiced audio scored from the end: the phrase just said, when the stretch began with something else
MIN_VOICED = 0.4  # s of voiced audio needed to embed; less is "can't tell"
FRAME = SR // 50  # 20 ms
MODELS = {
    "campplus": "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    "wespeaker": "wespeaker_en_voxceleb_CAM++.onnx",
    "titanet": "nemo_en_titanet_small.onnx",
}
DEFAULT_MODEL = "wespeaker"
DEFAULT_THRESHOLD = 0.44
VOICEPRINT = Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser() / "mono/voiceprint.npz"


def voiced(x):
    """Only the speech frames: 20 ms frames under max(peak - 40 dB, 1e-4) RMS dropped. Silence and noise floor padding
    (a follow-up's pre-roll, trailing quiet) dilutes the embedding: +1 s of silence took a 0.70 score to 0.19."""
    x = np.asarray(x, np.float32)
    n = len(x) // FRAME
    if n == 0:
        return x[:0]
    f = x[: n * FRAME].reshape(n, FRAME)
    rms = np.sqrt(np.mean(np.square(f, dtype=np.float64), 1))
    keep = rms >= max(float(rms.max()) * 10 ** (-40 / 20), 1e-4)  # NaN compares False: dropped
    return f[keep].reshape(-1)


class VoiceprintMismatch(Exception):
    """The saved voiceprint is unusable: made with another model, wrong size, missing keys, or corrupt."""


class SpeakerCheck:
    def __init__(self, model=DEFAULT_MODEL, threshold=DEFAULT_THRESHOLD, path=VOICEPRINT):
        self.model, self.threshold, self.path = model, threshold, Path(path)
        self.print = None
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(ROOT / "models/speaker" / MODELS[model]), num_threads=1
            )
        )
        if self.path.exists():
            try:
                with np.load(self.path, allow_pickle=False) as d:
                    saved, emb = str(d["model"]), np.asarray(d["embedding"], np.float32)
            except Exception as e:
                raise VoiceprintMismatch(f"{self.path} is unreadable: {e}") from e
            if saved != model:
                raise VoiceprintMismatch(f"{self.path} was made with {saved}, not {model}")
            if (
                emb.ndim != 1
                or len(emb) != self.ex.dim
                or not np.isfinite(emb).all()
                or abs(float(np.linalg.norm(emb)) - 1) >= 1e-2
            ):
                raise VoiceprintMismatch(
                    f"{self.path} holds a bad embedding (shape {emb.shape}, expected {self.ex.dim}, unit norm)"
                )
            self.print = emb

    @property
    def loaded(self):
        return self.print is not None

    def embed(self, samples, trim=True):
        """Unit-norm embedding of the voiced part of `samples`, or None under MIN_VOICED s of it (or silent/NaN audio)."""
        x = voiced(samples) if trim else np.asarray(samples, np.float32)
        if len(x) < MIN_VOICED * SR or not float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) > 1e-4:
            return None  # too short, silent, or NaN: nothing to embed
        s = self.ex.create_stream()
        s.accept_waveform(SR, x)
        s.input_finished()
        e = np.array(self.ex.compute(s), np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def _cosine(self, x, trim=False):
        if self.print is None:
            return None
        e = self.embed(x, trim)
        if e is None:
            return None
        v = float(e @ self.print)
        return v if np.isfinite(v) else None

    def score(self, samples):
        """Cosine of the voiced part against the voiceprint; None means can't tell (no voiceprint, too little speech)."""
        return self._cosine(samples, trim=True)

    def accepts(self, samples):
        s = self.score(samples)
        return s is None or s >= self.threshold

    def check(self, samples, tail=True):
        """(ok, best score or None). Keeps the voiced audio, scores its first HEAD_S seconds and, if there is more and
        `tail`, its last TAIL_S too; passes if either does (the head may be a reply or a TV, the tail the user).
        A window that can't be scored is skipped; if none can, the answer is ok (fail-open). Embeds at most
        HEAD_S + TAIL_S = 5 s (~50 ms) however long the audio is."""
        v = voiced(samples)
        h, t = int(HEAD_S * SR), int(TAIL_S * SR)
        wins = [v[:h]] + ([v[-t:]] if tail and len(v) > h else [])
        scores = [s for s in (self._cosine(w) for w in wins) if s is not None]
        if not scores:
            return True, None
        best = max(scores)
        return best >= self.threshold, best

    def enroll(self, clips):
        """Voiceprint = renormalised mean of the clips' embeddings; saved 0600 atomically. Returns the clips used."""
        es = [e for e in map(self.embed, clips) if e is not None and np.isfinite(e).all()]
        if not es:
            raise ValueError("no clip long enough to enrol")
        m = np.mean(es, 0)
        n = np.linalg.norm(m)
        if not np.isfinite(n) or n < 1e-3:
            raise ValueError("clips give a degenerate voiceprint (silence?)")
        print_ = (m / n).astype(np.float32)
        d = self.path.parent
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        d.chmod(0o700)
        tmp = d / (self.path.name + ".tmp.npz")  # np.savez appends .npz to other names
        old = os.umask(0o077)
        try:
            np.savez(tmp, embedding=print_, model=self.model, n=len(es))
        finally:
            os.umask(old)
        tmp.chmod(0o600)
        os.replace(tmp, self.path)
        self.print = print_
        return len(es)
