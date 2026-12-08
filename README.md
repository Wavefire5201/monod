# hermes-wake

Prototype: always-on wake word → liquid-glass overlay → live transcript → a short spoken-style chat with an LLM, mirrored to the living-room TV.

- **Wake word**: sherpa-onnx open-vocabulary keyword spotter (any typed phrase, no training), on CPU (~1% of a core).
- **End of speech**: Silero VAD (1.2 s of silence ends the utterance; 5 s with no speech cancels).
- **Transcription**: `hex transcribe`, re-run on the growing clip every ~0.45 s for live partials, once more for the final text. Needs the hex service running (`hex start`); it answers in ~0.1 s.
- **Overlay**: Quickshell layer-shell window on the focused monitor, click-through, no keyboard focus.
- **Chat** (`chat.py`): the final transcript goes to an OpenCode Go model (`glm-5.3-flash` by default) and the reply streams back. After the reply the engine keeps listening without the wake word for 5–16 s (longer for longer replies), so you can just answer; silence ends the conversation. Up to 12 turns of history, reset on each wake.
- **TV mirror**: while every desktop monitor is asleep (DPMS off, checked with `hyprctl` at each turn), conversation events are also POSTed to tv-desk's `/api/hermes` (`--mirror`), which relays them over its WebSocket; `public/hermes.js` draws the same conversation over the Desk dashboard. If the screen wakes mid-conversation the TV is sent `end`.

## Design

The full story (research, every parameter, the render-and-critique loop) is in [docs/DESIGN.md](docs/DESIGN.md).

Liquid glass, rendered by one fragment shader (`shaders/glass.frag`):

- On wake the overlay grabs one frame of the screen (wlr-screencopy, ~20 ms) before drawing anything. The glass refracts that snapshot: a circular-arc bezel bends the rim inward with slight chromatic fringing, and the body is a blurred, saturated, smoked version that darkens more over bright content so white text stays readable.
- The scene is up to four continuous-corner rounded-rect cards smooth-unioned with two droplets. A colored glass orb lands with a ripple through the desktop. Your card lifts out of it, a gooey neck snaps, and the orb stays behind as the tail droplet. Hermes's reply buds out of the bottom of your card, glows while it thinks, and streams in word by word, holding back the half-typed last word. While it waits for a follow-up the droplet lights up and a hairline ring counts the window down. Speaking lifts a new card out of it and pushes the older ones up; at most three stay. On close every card sinks into the droplet, newest first, and it evaporates.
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

Say "hey hermes", "ok hermes" or "hermes", then talk. Chat needs an OpenCode Go key: `OPENCODE_API_KEY`, else
`~/.local/share/opencode/auth.json` (what `opencode auth login` writes).

```sh
qs -p ~/development/hermes-wake ipc call hermes ask "what's a good name for a cat"   # type instead of speaking
qs -p ~/development/hermes-wake ipc call hermes demo      # scripted conversation, no mic or network
qs -p ~/development/hermes-wake ipc call hermes trigger   # wake without saying it
qs -p ~/development/hermes-wake ipc call hermes cancel
qs -p ~/development/hermes-wake ipc call hermes dismiss
```

Final transcripts are logged: `qs log -p ~/development/hermes-wake | grep heard`.

## Tuning

Environment for `qs`: `HERMES_CHAT_MODEL` picks the model, `HERMES_MIRROR` the mirror URL (default
`http://127.0.0.1:8790/api/hermes`; set it empty to turn the mirror off). Other flags: edit the `command` in `shell.qml`.

| flag | default | |
|---|---|---|
| `--phrase "hey nova"` (repeatable) | hey hermes, ok hermes, hermes#0.1 | `phrase#0.1` sets a per-phrase threshold; short phrases need a lower one |
| `--threshold` | 0.2 | higher = fewer false wakes |
| `--boost` | 2.0 | higher = easier to trigger |
| `--device` | PipeWire default source | name or index |
| `--end-silence` | 1.2 s | |
| `--chat-model` | glm-5.3-flash | any OpenCode Go model; `subq-savant-1.4-free` costs nothing |
| `--no-chat` | | transcript only, the old behaviour |
| `--mirror URL` | | POST conversation events there |
| `--mirror-when` | screen-off | `always` mirrors with the screen on too (`HERMES_MIRROR_WHEN` from the shell) |

The Go gateway (`https://opencode.ai/inference/go/openai/v1`, OpenAI-compatible) refuses requests without a client
`User-Agent` (Cloudflare 1010) and without an `x-opencode-session` header (400); `chat.py` sends both.

Any English phrase works: it is tokenized with the model's own BPE. Longer, distinctive phrases false-trigger less.

## Tests

```sh
tests/engine_test.sh                    # synthetic clips through the engine (needs hex running)
.venv/bin/python tests/mirror_test.py   # TV mirror only while the screen is off (no network)
.venv/bin/python tests/chat_test.py     # live: typed question, streamed reply, spoken follow-up, end (needs hex + key)
tests/place.sh                          # bubble lands centred even if the overlay is 0×0 at wake
tests/edge.sh [frames-dir]              # hostile timelines: 30 s ramble, 220-word flood, rapid turns, empty/error replies, unicode, end mid-stream
.venv/bin/python tests/make_wavs.py     # regenerate clips (./fetch-models.sh --test first)
tests/render.sh ~/.cache/hw-render     # headless 60 fps frames + out.mp4 + sheet.jpg (offscreen OpenGL; keep off /tmp)
```
