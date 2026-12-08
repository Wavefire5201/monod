# hermes-wake

Prototype: always-on wake word → animated speech bubble overlay → live transcript of what you say.

- **Wake word**: sherpa-onnx open-vocabulary keyword spotter (any typed phrase, no training), on CPU (~1% of a core).
- **End of speech**: Silero VAD (1.2 s of silence ends the utterance; 5 s with no speech cancels).
- **Transcription**: `hex transcribe`, re-run on the growing clip every ~0.45 s for live partials, once more for the final text. Needs the hex service running (`hex start`); it answers in ~0.1 s.
- **Overlay**: Quickshell layer-shell window on the focused monitor, click-through, no keyboard focus.

## Design

Liquid glass, rendered by one fragment shader (`shaders/glass.frag`):

- On wake the overlay grabs one frame of the screen (wlr-screencopy, ~20 ms) before drawing anything. The glass refracts that snapshot: a circular-arc bezel bends the rim inward with slight chromatic fringing, and the body is a blurred, saturated, smoked version that darkens more over bright content so white text stays readable.
- The shape is a continuous-corner rounded rect smooth-unioned with two droplets. A colored glass orb lands with a ripple through the desktop. The bubble lifts out of it, a gooey neck snaps, and the orb stays behind as the tail. On close the bubble sinks back into the droplet and evaporates.
- Key and fill specular, a hairline rim and fresnel. A rim glow follows your voice. A shimmer runs while transcribing, a light sweep plays when the text lands, and a shake signals no speech.
- Every motion is a damped spring or clock curve stepped by `Bubble.tick()`, so `tests/render.sh` renders frame-exact video.
- Text is SF Pro Display/Text. Words blur and rise in, staggered.

The snapshot is static, so video playing behind the bubble looks frozen inside the glass. A Hyprland layer rule `no_anim` for namespace `hermes-wake` keeps the compositor's fade from fighting these transitions.

After editing a shader run `./build-shaders.sh`; the compiled `.qsb` is committed.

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
tests/place.sh                          # bubble lands centred even if the overlay is 0×0 at wake
.venv/bin/python tests/make_wavs.py     # regenerate clips (./fetch-models.sh --test first)
tests/render.sh ~/.cache/hw-render     # headless 60 fps frames + out.mp4 + sheet.jpg (offscreen OpenGL; keep off /tmp)
```
