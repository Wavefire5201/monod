# Voice and overlay

`voice/` is the ears and mouth of mono: wake word, end of speech, transcription, speech. `overlay/` is what
you see. The overlay starts the voice engine, which talks to `monod` over its unix socket.

## Voice engine (`voice/`)

- **Wake word** (`wake.py`): two stages. A sherpa-onnx keyword spotter running loose, plus checkpoints early
  in every stretch of speech (Silero VAD), propose candidates; `hex transcribe` (~70 ms) confirms that the
  speech starts a sentence with "Hey/Okay/Hi/Yo Mono". A bare "mono" never wakes it. Say it in the same breath
  as the request ("Hey Mono, what time is it?"). Without hex the spotter decides alone and misses about half.
- **Speaker check** (`speaker.py`): only the enrolled voice wakes it, interrupts it or continues a
  conversation. It is a convenience gate, not authentication, and it never authorizes an action.
- **End of speech**: a turn ends after 1.3 s of silence, or after 0.2 s when the transcript reads as a
  finished sentence.
- **Transcription**: `hex transcribe`, re-run on the growing clip every ~0.45 s for live partials. Needs the
  hex service (`hex start`).
- **Replies** (`monobrain.py`): from `monod`. When a tool needs permission it asks, and you answer out loud;
  anything unclear is asked again, and silence cancels. There is no fallback when `monod` is down.
- **Speech** (`speech.py`): [Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) on the CPU reads the
  reply while it streams in. Saying the wake phrase cuts it off and starts a new turn.
- **Follow-ups**: after a reply it listens for 5-10 s without the wake word.
- **Mirror**: with `MONO_MIRROR` set, conversation events are also POSTed there as JSON while every monitor is
  asleep (`MONO_MIRROR_WHEN=always` for all the time), so another screen can show them.

### Enrol your voice

```sh
cd voice
.venv/bin/python tests/record_clips.py              # records "Hey Mono" clips from the mic
.venv/bin/python tests/enroll.py --add-user-clips   # from your hex dictations and those clips
```

The voiceprint is `~/.local/state/mono/voiceprint.npz` (0600). Without one it logs an error and lets everyone in.

### Settings

Environment (`~/.config/mono/voice.env` when installed):

| Variable | Default | |
| --- | --- | --- |
| `MONO_VOICE` | `Hadley` | a Phonon voice (`uvx ptts -l en --list-voices`), or `off` |
| `MONO_WAKE` | `mono` | `mono`, or `hermes` for "Hey Hermes" |
| `MONO_SPEAKER` | `me` | `me`: only the enrolled voice; `any`: everyone |
| `MONO_MIRROR` | | URL that gets conversation events |
| `MONO_MIRROR_WHEN` | `screen-off` | or `always` |
| `MONO_SOCKET` | `$XDG_RUNTIME_DIR/mono/mono.sock` | |

`voice/engine.py --help` lists the timing and device flags.

## Linux overlay (`overlay/linux/`)

A click-through Quickshell layer-shell window. Its glass is one fragment shader (`shaders/glass.frag`; run
`./build-shaders.sh` after editing, the `.qsb` is committed). [OVERLAY.md](OVERLAY.md) tells how it was made.

There are two ways to draw the glass, picked on each wake:

1. **In the compositor** (`overlay/hyprland-glass/`, a Hyprland plugin). It has the clean screen under the
   cards on every frame, so they really refract and frost what is behind them. The overlay sends it the shapes
   over a socket and draws only text. This is the full look.
2. **From a screen capture**, when the plugin isn't loaded. A capture contains the overlay itself, so only the
   rim refracts, and the body is smoke over Hyprland's own blur.

```sh
overlay/hyprland-glass/load.sh    # builds if needed, then loads; a build for another Hyprland refuses to load
hyprctl mono-glass                # is it drawing, and its texture memory
```

To load it at every login, put `MONO_GLASS=1` in `~/.config/mono/voice.env`. It rebuilds itself after a Hyprland
update. A plugin runs inside the compositor, so a fault in it can end your session; if a load never finishes, the
next login skips it.

Layer rules:

```lua
hl.layer_rule({ match = { namespace = "mono-overlay" }, no_anim = true, blur = true, ignore_alpha = 0.26 })
hl.layer_rule({ match = { namespace = "mono-overlay-glass" }, no_anim = true })
```

Control it with `qs -p overlay/linux ipc call mono …`: `ask "text"`, `trigger`, `cancel`, `dismiss`, or `demo`
(a scripted conversation; no mic or network).

## Tests

`just check-voice` and `just check-overlay` run what needs no microphone, model server or hex. The rest are run
by hand from `voice/`:

| Script | Checks | Needs |
| --- | --- | --- |
| `tests/engine_test.sh` | clips through the whole engine | hex, `tests/make_wavs.py` |
| `tests/endpoint_test.py` | early end of turn | hex |
| `tests/speech_test.py` | spoken replies, stop, barge-in | hex |
| `tests/speaker_test.py` | the speaker gate | hex, `tests/wake_clips.py` |
| `tests/wake_eval.py`, `speaker_eval.py` | recall, false wakes, impostors | hex, your own clips |
| `tests/latency.py`, `chat_test.py` | live timing and a real conversation | a throwaway `monod` (`MONO_SOCKET`) |

`overlay/linux/tests/render.sh <dir>` renders the overlay frame by frame to a video and a contact sheet.

## Offline narration (`voice/ming/`)

`render.py` turns text files into speech with [Ming-3.0-tts-0.5b](https://github.com/inclusionAI/Ming-3.0-tts) on
a ROCm GPU, for batch work rather than replies. `setup.sh` installs it once (~3 GB). See `render.py --help`.
