# Third-party notices

The repo contains no third-party source code or model weights. It downloads or links these:

- **Rust crates**: licences are enforced by `cargo deny` (see `deny.toml`).
- **Python packages** (`voice/uv.lock`): sherpa-onnx and sentencepiece (Apache-2.0), ptts (MIT or Apache-2.0),
  numpy (BSD-3-Clause and others), sounddevice and cffi (MIT and MIT-0).
- **Models** fetched by `voice/fetch-models.sh` from the [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
  releases: the GigaSpeech keyword spotter, [Silero VAD](https://github.com/snakers4/silero-vad), and speaker
  embeddings from [WeSpeaker](https://github.com/wenet-e2e/wespeaker) (the default),
  [3D-Speaker](https://github.com/modelscope/3D-Speaker) and NVIDIA NeMo. Speech uses a Phonon voice, downloaded by
  ptts on first use. Weights can carry other terms than their project's code, so check upstream before
  redistributing them.
- **Programs run as they are**: hex, Quickshell, Hyprland and those listed in
  [docs/OPERATIONS.md](docs/OPERATIONS.md#requirements).
