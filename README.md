# hermes-wake

Prototype: always-on wake word → animated speech bubble overlay → live transcript of what you say.

- **Wake word**: sherpa-onnx open-vocabulary keyword spotter (any typed phrase, no training), on CPU (~1% of a core).
- **End of speech**: Silero VAD (1.2 s of silence ends the utterance; 5 s with no speech cancels).
- **Transcription**: `hex transcribe`, re-run on the growing clip every ~0.45 s for live partials, once more for the final text. Needs the hex service running (`hex start`); it answers in ~0.1 s.
- **Overlay**: Quickshell layer-shell window on the focused monitor, click-through, no keyboard focus.

## Run

```sh
./fetch-models.sh          # once
uv sync                    # once
qs -p ~/development/hermes-wake
```

Say "hey hermes", "ok hermes" or "hermes", then talk.

```sh
qs -p ~/development/hermes-wake ipc call hermes demo      # scripted run, no mic needed
qs -p ~/development/hermes-wake ipc call hermes trigger   # wake without saying it
qs -p ~/development/hermes-wake ipc call hermes cancel
qs -p ~/development/hermes-wake ipc call hermes dismiss
```

Final transcripts are logged: `qs log -p ~/development/hermes-wake | grep heard`.

## Tuning

Edit the `command` in `shell.qml` to pass engine flags:

| flag | default | |
|---|---|---|
| `--phrase "hey nova"` (repeatable) | hey hermes, ok hermes, hermes#0.1 | `phrase#0.1` sets a per-phrase threshold; short phrases need a lower one |
| `--threshold` | 0.2 | higher = fewer false wakes |
| `--boost` | 2.0 | higher = easier to trigger |
| `--device` | PipeWire default source | name or index |
| `--end-silence` | 1.2 s | |

Any English phrase works: it is tokenized with the model's own BPE. Longer, distinctive phrases false-trigger less.

## Tests

```sh
tests/engine_test.sh                    # synthetic clips through the engine (needs hex running)
.venv/bin/python tests/make_wavs.py     # regenerate clips (./fetch-models.sh --test first)
tests/render.sh /path/to/out            # headless keyframes of the overlay (offscreen OpenGL)
```
