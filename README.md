# hermes-wake

Prototype: always-on wake word → liquid-glass overlay → live transcript → a short spoken chat with an LLM, mirrored to the living-room TV.

- **Wake word** (`wake.py`): two stages. A sherpa-onnx keyword spotter running loose, plus checkpoints early in every stretch of speech (Silero VAD), propose candidates; `hex transcribe` (~70 ms) confirms that the speech starts a sentence with "Hey/Okay/Hi/Yo Mono" (a bare "mono" never wakes). On the user's own clips it wakes on 19/20, with no false wakes in 0.6 h of dictation and 1.5 h of audiobooks. Only the enrolled voice wakes it (below). "Hey Hermes" is still there as `--wake hermes` (95% on 600 synthetic clips against 50% for the spotter alone). Say it in the same breath as the request ("Hey Mono, what time is it?"): the audio from the wake phrase on is the first turn. ~2.5% of a core; while someone talks, a hex check every few seconds. Without hex the spotter decides alone.
- **End of speech**: Silero VAD (1.3 s of silence ends the utterance; 5 s with no speech cancels).
- **Transcription**: `hex transcribe`, re-run on the growing clip every ~0.45 s for live partials, once more for the final text. Needs the hex service running (`hex start`); it answers in ~0.1 s.
- **Overlay**: Quickshell layer-shell window on the focused monitor, click-through, no keyboard focus.
- **Brain** (`agent.py`): the final transcript goes to [Hermes Agent](https://github.com/NousResearch/hermes-agent) through its API server, so the full agent answers: tools, memory, skills. Each conversation is one Hermes session. While Hermes runs a tool the card says what it's doing ("Searching the web…"). When it needs permission it asks in the card and you answer out loud ("yes" / "no"); anything unclear is asked again, and silence ends the conversation, which stops the run. Voice turns ask Hermes for `gpt-5.6-luna` at low reasoning effort, which starts answering ~0.9 s after the turn ends (set `HERMES_MODEL`/`HERMES_PROVIDER`/`HERMES_REASONING` in `hermes.env` to change it, or `HERMES_MODEL=` for Hermes's own default). Hermes is asked to answer from what it knows and reach for tools only when it must. Without a Hermes config, `chat.py` falls back to a plain OpenCode Go model (`gpt-5.6-luna`), no tools.
- **Fast lane** (`fastlane.py`): Hermes's tools run where Hermes runs, so a desktop request skips it. A turn that sounds like one (volume, media, RAM/CPU/GPU/disk, timers) goes to the local Qwen4 server (or `claude-haiku-5-5` on OpenCode Go while it is busy; `--llm`) with a few local tools (`wpctl`, `playerctl`, `/proc` and sysfs, `systemd-run` + `notify-send`): one call picks the tool; an action (volume, mute, play/pause/skip, timer) is then said from a template ("Volume's at 30 percent."), anything it looked up is phrased by a second call. The first call must pick a tool or `hand_to_hermes`, so anything else lands in Hermes after one fast call. Hermes is told about fast-lane turns in its next run's instructions.
- **Early end of turn**: after 0.2 s of silence (0.3 s after the last word) the engine transcribes what it has; if that reads as a finished sentence (final punctuation, no dangling "to"/"and"/"the"…) the turn ends there instead of after the full 1.3 s. A finished question reaches the brain ~0.4 s after you stop; `tests/latency.py` shows the whole timeline.
- **Voice** (`speech.py`): the reply is read aloud while it streams in. [Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) (Apache-2.0, CPU, `ptts`) gets each sentence as soon as it is complete (the first may end at a comma), and its first audio comes ~25 ms later: about 1.4 s after you stop talking for a question Hermes answers directly. It loads at wake (~0.4 s, in the background), takes ~150 MB, and is dropped after 5 idle minutes. The mic hears the speakers, so while it talks only the wake phrase is listened for: that cuts it off and starts a new turn in the same conversation (a transcript made of the reply's own words doesn't count). `--voice off` for text only.
- **Follow-ups**: once the reply has been spoken (or, with the voice off, shown) the engine keeps listening without the wake word for 5–10 s (5–16 s to read it silently), so you can just answer; silence ends the conversation. Up to 12 turns of history, reset on each wake.
- **TV mirror**: while every desktop monitor is asleep (DPMS off, checked with `hyprctl` at each turn), conversation events are also POSTed to tv-desk's `/api/hermes` (`--mirror`), which relays them over its WebSocket; `public/hermes.js` draws the same conversation over the Desk dashboard. If the screen wakes mid-conversation the TV is sent `end`.

## Design

The full story (research, every parameter, the render-and-critique loop) is in [docs/DESIGN.md](docs/DESIGN.md).

Liquid glass, rendered by one fragment shader (`shaders/glass.frag`):

- On wake the overlay grabs one clean frame of the screen (wlr-screencopy, ~20 ms) before drawing anything, then keeps capturing live. A live capture includes the glass itself, so the rim refracts only pixels outside every shape: a circular-arc bezel pulls in what lies just beyond the edge, with slight chromatic fringing. The body is a translucent smoke over the compositor's own live blur. The smoke darkens more over bright content so white text stays readable.
- The scene is up to four continuous-corner rounded-rect cards smooth-unioned with two droplets. A colored glass orb lands with a ripple through the desktop. Your card lifts out of it, a gooey neck snaps, and the orb stays behind as the tail droplet. Hermes's reply buds out of the bottom of your card, glows while it thinks, and streams in word by word, holding back the half-typed last word. While it waits for a follow-up the droplet lights up and a hairline ring counts the window down. Speaking lifts a new card out of it and pushes the older ones up; at most three stay. On close every card sinks into the droplet, newest first, and it evaporates.
- Key and fill specular, a hairline rim and fresnel. A rim glow follows your voice. A shimmer runs while transcribing, a light sweep plays when the text lands, and a shake signals no speech.
- Every motion is a damped spring or clock curve stepped by `Bubble.tick()`, so `tests/render.sh` renders frame-exact video.
- Text is SF Pro Display/Text. Words blur and rise in, staggered.

Hyprland layer rule for namespace `hermes-wake`:

```lua
hl.layer_rule({ match = { namespace = "hermes-wake" }, no_anim = true, blur = true, ignore_alpha = 0.26 })
```

`blur` frosts the card bodies live. `ignore_alpha = 0.26` keeps the drop shadows unblurred. `no_anim` keeps the compositor's fade from fighting the overlay's own transitions. Without the rule the glass still works, but the body shows the desktop unblurred. The strength of the frost is Hyprland's global `decoration.blur` (size and passes).

After editing a shader run `./build-shaders.sh`; the compiled `.qsb` is committed.

### Compositor glass (optional Hyprland plugin)

`plugin/` is a Hyprland plugin, `hermes-glass`, that draws the glass inside the compositor. There, the clean
screen under the overlay is available every frame, so the cards get the full look live: real refraction
and a heavy frost of whatever is behind them, with no screen capture. The overlay sends the shapes over a
unix socket (`$XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE/hermes-glass.sock`) and only draws text.

```sh
make -C plugin                                             # rebuilds by itself after a Hyprland update
hyprctl plugin load ~/development/hermes-wake/plugin/hermes-glass.so
hyprctl hermes-glass                                       # on, client, texture memory
```

It needs its own layer rule, since the overlay's namespace is `hermes-wake-glass` while the plugin draws:

```lua
hl.layer_rule({ match = { namespace = "hermes-wake-glass" }, no_anim = true })
```

The overlay checks for the plugin on each wake and falls back to the capture path above when it isn't
loaded. A plugin built for another Hyprland version refuses to load, so a stale build just means the fallback.

## Run

```sh
./fetch-models.sh          # once
uv sync                    # once
qs -p ~/development/hermes-wake
```

Say "hey mono" (or "ok", "hi", "yo mono"), then talk. `--wake hermes` (`HERMES_WAKE=hermes` for `qs`) listens for "hey hermes", "ok hermes" or "hermes" instead.

Only your voice wakes it, barges in or continues a conversation (`--speaker me`, the default). Enrol once:

```sh
.venv/bin/python tests/record_clips.py              # record "Hey Mono" clips (uses the mic)
.venv/bin/python tests/enroll.py --add-user-clips   # voiceprint from your hex dictations and the recorded clips
```

The voiceprint is stored in `~/.local/state/hermes-wake/voiceprint.npz` (mode 0600). Without one (or with an unusable one), the engine logs one error line (the overlay's console) and lets everyone in. `--speaker any` turns the check off.

To use Hermes, enable its API server on the machine it runs on (in `~/.hermes/.env`: `API_SERVER_ENABLED=true`,
`API_SERVER_KEY=…`, and `API_SERVER_HOST` set to an address this machine can reach; keep it off the open internet:
the API runs the agent with its full toolset) and restart `hermes gateway`. Then on this machine create
`~/.config/hermes-wake/hermes.env` (mode 600) with:

```sh
HERMES_API_URL=http://<hermes-host>:8642/v1
HERMES_API_KEY=<the same key>
```

The OpenCode Go fallback needs `OPENCODE_API_KEY`, else `~/.local/share/opencode/auth.json` (what `opencode auth login` writes).

```sh
qs -p ~/development/hermes-wake ipc call hermes ask "what's a good name for a cat"   # type instead of speaking
qs -p ~/development/hermes-wake ipc call hermes demo      # scripted conversation, no mic or network
qs -p ~/development/hermes-wake ipc call hermes trigger   # wake without saying it
qs -p ~/development/hermes-wake ipc call hermes cancel
qs -p ~/development/hermes-wake ipc call hermes dismiss
```

Final transcripts are logged: `qs log -p ~/development/hermes-wake | grep heard`.

## Offline rendering (best quality)

`ming/render.py` turns text into speech with [Ming-3.0-tts-0.5b](https://github.com/inclusionAI/Ming-3.0-tts)
(MIT, #4 on Artificial Analysis's open-weights TTS board, well above Phonon) on the GPU through ROCm, at 44.1 kHz.
It runs at ~0.8x real time and needs ~3.5 GB of free VRAM, so it is for batch work, not replies. `ming/setup.sh`
installs it once into `~/.local/share/hermes-wake/ming` (~3 GB; its own torch, never loaded by the engine).

```sh
ming/setup.sh                                        # once
python3 ming/render.py notes.txt                     # -> notes.wav (US_Emma; also UK_George, UK_Charlotte)
python3 ming/render.py a.txt b.txt -o out/           # one WAV per file; paragraphs joined with a pause
python3 ming/render.py --clone voice.wav story.txt   # clone a 5-15 s recording (its words transcribed by hex)
python3 ming/render.py --design "a calm, low-voiced older male narrator" story.txt
python3 ming/render.py --style "warm, intimate storytelling, unhurried" story.txt
```

Tags such as `[Laughter]`, `[Sigh]`, `[Breathing]`, `[Uhm]` in the text are performed, not read.

## Tuning

Environment for `qs`: `HERMES_BRAIN` (`auto`, `hermes`, `opencode`), `HERMES_VOICE` (a voice or `off`), `HERMES_FAST_LANE=0`, `HERMES_CHAT_MODEL` picks the OpenCode model, `HERMES_MIRROR` the mirror URL (default
`http://127.0.0.1:8790/api/hermes`; set it empty to turn the mirror off). Other flags: edit the `command` in `shell.qml`.

| flag | default | |
|---|---|---|
| `--wake` | mono | `mono` ("Hey Mono") or `hermes` ("Hey Hermes"); `HERMES_WAKE` from the shell |
| `--speaker` | me | `me`: only the enrolled voice wakes, barges in or continues; `any`: everyone; `HERMES_SPEAKER` from the shell |
| `--no-confirm` | | wake on the keyword spotter alone, without hex (catches about half as many) |
| `--device` | PipeWire default source | name or index |
| `--end-silence` | 1.3 s | |
| `--early-silence` | 0.2 s | end sooner when the transcript is a finished sentence; 0 disables |
| `--brain` | auto | `hermes` (needs `hermes.env`), `opencode`, or auto: Hermes when configured |
| `--llm` | local | gateway for the fast lane and `--brain opencode`. `local`: the Qwen4 Strata server on :8095 (`~/development/qwen4-opt`), thinking off: first token 0.13 s, "how much RAM am I using?" spoken 1.0 s after you stop; whenever its one slot is busy (other agents) or it is down, that call goes to Go instead. `go`: OpenCode Go. `cpa`: the local CLIProxyAPI on :8317 (ChatGPT/Copilot logins; ~0.4 s slower than Go per call, no Claude, so the fast lane uses `gpt-5.6-luna`). `HERMES_LLM` from the shell |
| `--chat-model` | gpt-5.6-luna | OpenCode Go model for `--brain opencode`; `subq-savant-1.4-free` costs nothing |
| `--fast-model` | claude-haiku-5-5 | OpenCode Go model for the fast lane |
| `--no-fast-lane` | | desktop requests go to Hermes too |
| `--no-chat` | | transcript only, the old behaviour |
| `--voice` | Hadley | Phonon voice for replies (`uvx ptts -l en --list-voices`: Miles, Maeve, Harper, Everly, …), or `off` |
| `--voice-device` | PipeWire default sink | output name or index; `file:PATH` writes numbered WAVs instead (tests) |
| `--mirror URL` | | POST conversation events there |
| `--mirror-when` | screen-off | `always` mirrors with the screen on too (`HERMES_MIRROR_WHEN` from the shell) |

The Go gateway (`https://opencode.ai/inference/go/openai/v1`, OpenAI-compatible) refuses requests without a client
`User-Agent` (Cloudflare 1010) and without an `x-opencode-session` header (400); `chat.py` sends both.

`hermes.env` also takes `HERMES_MODEL`, `HERMES_PROVIDER` (default `gpt-5.6-luna` on `opencode-go`) and `HERMES_REASONING`
(`low`; `none`/`minimal` shave a little more, empty keeps the model's default, which makes first words wander up to ~3 s).

## Tests

```sh
tests/engine_test.sh                    # synthetic clips through the engine (needs hex running)
.venv/bin/python tests/mirror_test.py   # TV mirror only while the screen is off (no network)
.venv/bin/python tests/agent_test.py    # Hermes client against a fake Runs API: text, tools, voice approval, failure, stop
.venv/bin/python tests/fastlane_test.py # routing, hand-off, context for Hermes, tools with the shell stubbed
.venv/bin/python tests/endpoint_test.py # early end of turn; a mid-sentence pause still waits (needs hex)
.venv/bin/python tests/speech_test.py   # spoken replies: sentence cutting, stop, follow-up after the last word, barge-in (needs hex)
.venv/bin/python tests/wake_clips.py    # synthesize wake eval clips (900 voices; --wake mono|hermes, default mono) into ~/.cache/hermes-wake-eval
.venv/bin/python tests/wake_eval.py     # wake recall, confusables, false wakes on your own hex dictations (needs hex);
                                         # --wake mono (default)|hermes, --speaker me|any (gated or ungated), sets pos hard upos uhard user libri
.venv/bin/python tests/speaker_eval.py  # speaker models: rejects the user, accepts others, ms per check
.venv/bin/python tests/speaker_test.py  # the speaker gate in the engine: wake, barge-in, follow-up, missing voiceprint
.venv/bin/python tests/enroll.py        # make the voiceprint (--add-user-clips)
.venv/bin/python tests/record_clips.py  # record your own wake clips (mic)
.venv/bin/python tests/latency.py       # live: one-breath "Hey Mono, …" (small talk) in real time, every event timed from the end of speech
.venv/bin/python tests/chat_test.py     # live: typed question, streamed reply, spoken follow-up, end (needs hex + Hermes or a Go key);
                                         # against Hermes it only plays small talk, since Hermes acts on requests for real
tests/place.sh                          # bubble lands centred even if the overlay is 0×0 at wake
tests/edge.sh [frames-dir]              # hostile timelines: 30 s ramble, 220-word flood, rapid turns, empty/error replies, unicode, end mid-stream
.venv/bin/python tests/make_wavs.py     # regenerate clips (./fetch-models.sh --test first)
tests/render.sh ~/.cache/hw-render     # headless 60 fps frames + out.mp4 + sheet.jpg (offscreen OpenGL; keep off /tmp)
```
