# mono

[![ci](https://github.com/Wavefire5201/monod/actions/workflows/ci.yml/badge.svg)](https://github.com/Wavefire5201/monod/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-a7c080)](LICENSE)

A voice-first desktop agent for Linux. Say "Hey Mono, …" and a liquid-glass card shows what it heard, what it
is doing and its answer, which it also speaks. It controls media, windows, apps, a browser, files and timers,
searches the web, and remembers what you tell it.

- **Small.** The agent is a Rust daemon that idles at about 9 MB of RAM.
- **Fast.** "Pause" or "volume 30" never touches a model. Everything else streams, and speech starts with the
  first sentence.
- **Any model.** It works with any OpenAI-compatible server: a local one first, others as fallback.
- **Careful.** Every action has a tier, risky ones ask first, and text from pages, files or the clipboard can't
  quietly trigger actions.
- **Private.** The wake word, speaker check, transcription, speech and memory all run on your machine. What a
  model sees goes only to the providers you list.

Built for Hyprland. macOS is planned.

## How it fits together

```
mic ─► voice/ ──────────── ask ───────────► monod (src/) ──► model server(s)
       wake word, speech    ◄── reply ─────  tools, memory
         │ events                              ▲
         ▼                                     │
       overlay/  the glass card             monoctl
```

| Part | |
| --- | --- |
| `src/` | `monod`, the agent, and `monoctl`, its command line |
| `voice/` | wake word, speaker check, transcription ([hex](https://github.com/anomalyco/hex)), speech |
| `overlay/linux/` | the overlay (Quickshell) |
| `overlay/hyprland-glass/` | optional Hyprland plugin that draws the glass with real refraction |

## Install

Needs Rust 1.94, `jq` and the programs in [docs/OPERATIONS.md](docs/OPERATIONS.md#requirements). Voice also needs
`uv`, `rsync`, Quickshell and a running hex.

```sh
git clone https://github.com/Wavefire5201/monod && cd monod
just install            # the agent only: monod and monoctl
just install --voice    # also the voice engine and overlay
mkdir -p ~/.config/mono && cp examples/config.toml ~/.config/mono/   # then set your model server
systemctl --user enable --now mono.service mono-overlay.service
monoctl doctor          # checks programs, sockets and providers
```

The units start with `graphical-session.target` and need the session's environment in the user manager. uwsm
does that; elsewhere run `systemctl --user import-environment WAYLAND_DISPLAY` when the compositor starts.
[docs/VOICE.md](docs/VOICE.md) covers enrolling your voice and the Hyprland glass plugin.

## Use

```sh
monoctl ask "pause the music"           # one turn, prints the reply
monoctl status                          # uptime and per-backend counters
monoctl announce [--notify TITLE] TEXT  # have the voice engine speak TEXT
monoctl doctor                          # check tools, socket and providers
monoctl doctor --setup [--force]        # copy the CPA proxy's API key into the key file
```

## Tools

Sixteen tools, in prompt order. Tier is what the action costs (`read` and `act` run at once,
`confirm` asks a spoken yes/no first); once outside text is in context (a page, a file, the
clipboard, a screenshot), the actions marked `*` are asked first too.

| Tool | Actions (tier) |
| --- | --- |
| `media` | control, volume (act) |
| `apps` | launch (act), list (read) |
| `windows` | list (read); focus, move_to_workspace, fullscreen, float (act); close (confirm) |
| `browser` | open\*, search\*, scroll, back (act); read\*, tabs (read); click\* (act; confirm on a submit or an unknown ref); type (confirm) |
| `web_search` | search (read) |
| `web_fetch` | read (read, \* for a URL not seen yet) |
| `display` | show_image\*, play_video\* (act; \* with a URL), close (act) |
| `files` | find, read (read); open\* (act); write (confirm) |
| `clipboard` | get (read); set\* (act) |
| `notify` | send\* (act) |
| `desktop` | launcher_search, dnd, brightness (act), through monoline |
| `timer` | set, cancel (act), list (read) |
| `weather` | now, forecast (read) |
| `system` | status (read) |
| `memory` | remember (act), recall (read), forget (confirm) |
| `screen` | describe (read); only when the local model takes images |

## Configure

`~/.config/mono/config.toml`; every key has a default.
Providers are tried in `llm.order`; the first with a free slot (`GET /slots`) serves the turn, and
a first-token timeout retries once on the next one (the last one waits up to the turn timeout). A provider's key comes from `key_file` or
`key_env`; key files must not be group or world readable.

## Documentation

- [docs/OPERATIONS.md](docs/OPERATIONS.md): requirements, sandbox, memory commands and what reaches providers, RAM numbers
- [docs/VOICE.md](docs/VOICE.md): the voice engine, the overlay and their settings
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how `monod` works inside
- [docs/OVERLAY.md](docs/OVERLAY.md): how the glass was designed
- [evals/README.md](evals/README.md): live-model evals and the red team

## Development

```sh
just setup   # install dev tools
just hooks   # install the pre-commit hook
just check   # everything CI runs; or check-rust, check-voice, check-overlay, check-repo
```

[AGENTS.md](AGENTS.md) has the rules for contributors, human or not. Pushing a `v*` tag that matches
`Cargo.toml` publishes a release.

## License

MIT
