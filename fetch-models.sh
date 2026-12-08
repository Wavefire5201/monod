#!/usr/bin/env bash
# Download the models into ./models (gitignored). Pass --test to also get the Piper voice used by tests/make_wavs.py.
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p models && cd models
rel=https://github.com/k2-fsa/sherpa-onnx/releases/download
[[ -d sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01 ]] || curl -fsSL "$rel/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2" | tar xj
[[ -f silero_vad.onnx ]] || curl -fsSL -o silero_vad.onnx "$rel/asr-models/silero_vad.onnx"
if [[ "${1:-}" == --test && ! -d vits-piper-en_US-lessac-medium ]]; then
  curl -fsSL "$rel/tts-models/vits-piper-en_US-lessac-medium.tar.bz2" | tar xj
fi
echo "models ready"
