"""Speaker check: is the voice that said the wake phrase the enrolled user's? Cosine of a sherpa-onnx speaker
embedding against a voiceprint (the mean embedding of the user's dictations), CPU, one thread.

Model choice, tests/speaker_eval.py 2026-12-10: enrolled on 61 even-numbered hex dictations (first 10 s each); user
= 61 held-out odd dictations (2 s) + the 20 "Hey/Okay Mono" clips (1.5 s); impostors = 300 synthetic LibriTTS-R
"Hey Mono" voices, 262 LibriSpeech clips, 32 Phonon clips (incl. mono's own voice, Hadley). Threshold = pooled
user scores' 2% quantile, rounded down. Rejects odd/upos, accepts of other voices, median ms per embedding:

  campplus   thr 0.41  rejects 0.0% / 5.0%  accepts 0.2%  16 ms
  wespeaker  thr 0.44  rejects 0.0% / 0.0%  accepts 0.5%  19 ms   <- chosen
  titanet    thr 0.35  rejects 0.0% / 5.0%  accepts 0.3%  14 ms

All three meet user rejects <= 2% and impostor accepts <= 1%. campplus has the fewest accepts, but the gap is 1-3
clips of 594 while its one upos reject is 1 of 20; wespeaker rejects none of the user's wake clips, and the
spec favours the user. Mono's own Phonon voice scored 0 accepts in every model (6 clips only). The first call after
loading costs 21-29 ms; it is a 1.5-2 s clip, so a 10 s dictation costs more (the engine passes wake audio only).
"""
import os
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parent
SR = 16000
MIN_SAMPLES = SR // 2  # under 0.5 s there is too little to embed: "can't tell"
MODELS = {
    "campplus": "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    "wespeaker": "wespeaker_en_voxceleb_CAM++.onnx",
    "titanet": "nemo_en_titanet_small.onnx",
}
DEFAULT_MODEL = "wespeaker"
DEFAULT_THRESHOLD = 0.44
VOICEPRINT = Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser() / "hermes-wake/voiceprint.npz"


class VoiceprintMismatch(Exception):
    """The saved voiceprint is unusable: made with another model, wrong size, missing keys, or corrupt."""


class SpeakerCheck:
    def __init__(self, model=DEFAULT_MODEL, threshold=DEFAULT_THRESHOLD, path=VOICEPRINT):
        self.model, self.threshold, self.path = model, threshold, Path(path)
        self.print = None
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(ROOT / "models/speaker" / MODELS[model]), num_threads=1))
        if self.path.exists():
            try:
                with np.load(self.path, allow_pickle=False) as d:
                    saved, emb = str(d["model"]), np.asarray(d["embedding"], np.float32)
            except Exception as e:
                raise VoiceprintMismatch(f"{self.path} is unreadable: {e}") from e
            if saved != model:
                raise VoiceprintMismatch(f"{self.path} was made with {saved}, not {model}")
            if emb.ndim != 1 or len(emb) != self.ex.dim or not np.isfinite(emb).all():
                raise VoiceprintMismatch(f"{self.path} holds a bad embedding (shape {emb.shape}, expected {self.ex.dim})")
            self.print = emb

    @property
    def loaded(self):
        return self.print is not None

    def embed(self, samples):
        """Unit-norm embedding, or None for audio under 0.5 s or silent audio."""
        if len(samples) < MIN_SAMPLES or not float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) > 1e-4:
            return None  # too short, silent, or NaN: nothing to embed
        s = self.ex.create_stream()
        s.accept_waveform(SR, np.asarray(samples, np.float32))
        s.input_finished()
        e = np.array(self.ex.compute(s), np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def score(self, samples):
        """Cosine against the voiceprint; None means can't tell (no voiceprint, too little audio, bad result)."""
        if self.print is None:
            return None
        e = self.embed(samples)
        if e is None:
            return None
        v = float(e @ self.print)
        return v if np.isfinite(v) else None

    def accepts(self, samples):
        s = self.score(samples)
        return s is None or s >= self.threshold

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
