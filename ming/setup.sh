#!/usr/bin/env bash
# One-time setup for the offline renderer: Ming-3.0-tts-0.5b (MIT) on the GPU through ROCm PyTorch, in its own
# environment so the engine never pulls in torch. ~3 GB on disk (model; uv hard-links torch from its cache).
set -euo pipefail
HOME_DIR="${MING_HOME:-$HOME/.local/share/hermes-wake/ming}"
REV=c88c023ea6ccc08fd1e7a1d289cb6246c21deff1  # inclusionAI/Ming-3.0-tts, tested 2026-12-09
mkdir -p "$HOME_DIR"
cd "$HOME_DIR"
if [[ ! -d repo ]]; then
  git clone -q https://github.com/inclusionAI/Ming-3.0-tts repo
fi
git -C repo fetch -q --depth 1 origin "$REV" 2>/dev/null || true
git -C repo checkout -q "$REV"
[[ -d .venv ]] || uv venv -q -p 3.12 .venv
uv pip install -q --python .venv/bin/python torch==2.9.1 torchaudio==2.9.1 \
  --index-url https://download.pytorch.org/whl/rocm6.4
uv pip install -q --python .venv/bin/python "transformers==4.46.3" tokenizers "accelerate==1.3.0" huggingface_hub \
  numpy soundfile tqdm loguru "x_transformers==2.9.2" "diffusers==0.33.0" onnxruntime inflect einops packaging
[[ -f model/model.safetensors ]] || .venv/bin/hf download inclusionAI/Ming-3.0-tts-0.5b --local-dir model
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'ROCm GPU not visible'; print('ready:', torch.cuda.get_device_name(0))"
