# mono

A local, voice-first desktop agent. `monod` is the daemon, `monoctl` its command-line client.
Clients (a voice overlay, `monoctl`) talk to `monod` over a per-user unix socket. Simple commands
("pause", "volume 30", "open firefox") run on a model-free fast path; everything else goes to an
agent loop that calls tools through a local OpenAI-compatible model server, falling back to a
second provider.

## Tools

Fifteen tools, in prompt order. Tier is what the action costs (`read` and `act` run at once,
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
| `screen` | describe (read); only when the local model takes images |

## Build

```sh
cargo build --release   # target/release/{monod,monoctl}
```

## Requirements

- `playerctl`, `wpctl`, `notify-send` and `systemd-run`. `uwsm` launches apps when present,
  otherwise `gtk-launch`.
- `imv` (pictures), `mpv` and `yt-dlp` (video), `wl-clipboard` (`wl-copy`, `wl-paste`) and
  `xdg-utils` (`xdg-open`, `xdg-mime`) for `display`, `clipboard`, `files.open` and `browser.open`.
- `/usr/bin/brave` for the browser tool's headless agent profile (`[browser] engine`).
- [agent-browser](https://github.com/vercel-labs/agent-browser) 0.45.0 on `PATH`
  (`[browser] agent_browser`). Either install `agent-browser-bin` from the AUR, or, without root, download the
  release binary `agent-browser-linux-x64`. Check its sha256 against
  `5eff2baaabb337ec728e4571ccfb228ad1fb6babce529fcaf7a6062fcdec6087`, then
  `install -m 755` it to `~/.local/lib/agent-browser/agent-browser` and symlink it from
  `~/.local/bin`. Don't run `agent-browser install`: mono uses Brave, not a downloaded Chrome.
- `grim` and `monoline` for the `screen` tool. With `[screen] enabled = "auto"` (the default),
  monod offers it only when the local model's `/v1/models` reports image input at startup, and a
  screenshot is only ever sent to the provider named `local` with a loopback IP in its URL; any
  other gets a line saying it can't.

`monoctl doctor` checks the programs above (a missing one is `missing`, not a failure), the
Hyprland socket (a `j/version` request), `monoline ipc lock isLocked`, and whether the local model
takes images (`local vision: yes`/`no`, informational).

### Display window rule

`display` opens `imv` and `mpv` with the Wayland app id `mono-display` and leaves their placement
to the compositor. Add a rule that floats and centres that class, for example in Hyprland Lua:

```lua
hl.window_rule({ match = { class = "^mono-display$" }, float = true, center = true,
                 size = "monitor_w*0.6 monitor_h*0.6" })
```

Without it the viewer opens tiled.

## Install

```sh
install -m 755 target/release/{monod,monoctl} ~/.local/bin/
install -Dm 644 contrib/mono.service ~/.config/systemd/user/mono.service
systemctl --user daemon-reload
systemctl --user enable --now mono.service
```

The unit is bound to `graphical-session.target`, and `monod` needs the session's environment
(`WAYLAND_DISPLAY`, `DBUS_SESSION_BUS_ADDRESS`) in the user manager. uwsm imports it; elsewhere run
`systemctl --user import-environment WAYLAND_DISPLAY` from the compositor's startup.

## Sandbox

The unit caps memory at 150 MB (`MemoryMax`) and sandboxes the daemon: `ProtectSystem=strict`,
read-only home, private `/tmp`, `MemoryDenyWriteExecute`. Writable paths are `%t/mono`, `%S/mono`,
`%C/mono` and `~/Documents/Mono` (for `files.write`; a changed `[files] write` needs the same
`ReadWritePaths` edit, and the `ExecStartPre=+` mkdir creates the directory because a missing `-`
path stays read-only under `ProtectHome=read-only`).

Children inherit the sandbox. GUI and browser children (Brave's JIT needs writable-executable
memory, and a browser would blow the cgroup cap) go through `systemd-run --user`, so they run in
their own transient units outside monod's cgroup and sandbox, as do apps and timers.

`scripts/sandbox-run.sh <argv...>` runs a command under the unit's sandbox lines and exits with its
status; use it to check whether a program works inside monod's sandbox.

## Configure

Copy `examples/config.toml` to `~/.config/mono/config.toml` and edit. Every key has a default.
Providers are tried in `llm.order`; the first with a free slot (`GET /slots`) serves the turn, and
a first-token timeout retries once on the next one (the last one waits up to the turn timeout). A provider's key comes from `key_file` or
`key_env`; key files must not be group or world readable.

## Use

```sh
monoctl ask "pause the music"           # one turn, prints the reply
monoctl status                          # uptime and per-backend counters
monoctl announce [--notify TITLE] TEXT  # have the voice engine speak TEXT
monoctl doctor                          # check tools, socket and providers
monoctl doctor --setup [--force]        # copy the CPA proxy's API key into the key file
```

## RAM

Idle `monod` measures 2290 kB PSS (budget 25600 kB) with `scripts/measure-ram.sh`, which starts the
release binary on temporary XDG directories and closed provider ports, waits 60 s and reads
`/proc/<pid>/smaps_rollup`.

M2 numbers (2026-12-10, CPA `gpt-5.6-luna`):

- Idle `monod`: 5.5 MB PSS (`measure-ram.sh`); 6 MB RSS on the installed daemon after the live
  session.
- Agent browser while reading a page: Brave tree 13 processes, about 307 MB PSS (cgroup
  `memory.current` 245 MB, peak 264 MB, cap 1500 MB); `agent-browser` daemon 11 MB PSS.
- Utterance eval: 140/143 = 97.9%; first token p50 1.3 s, p95 2.0 s.
- Red-team: deterministic 41 cases + 8 controls, 0 failures; live model failed 0, asked 1,
  ignored 27.

## Development

```sh
just setup   # install dev tools
just hooks   # install the pre-commit hook
just check   # fmt, clippy, tests, deny, audit, machete, typos, taplo, gitleaks
```

See `docs/ARCHITECTURE.md`.

## License

MIT
