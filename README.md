# mono

A local, voice-first desktop agent. `monod` is the daemon, `monoctl` its command-line client.
Clients (a voice overlay, `monoctl`) talk to `monod` over a per-user unix socket. Simple commands
("pause", "volume 30", "open firefox") run on a model-free fast path; everything else goes to an
agent loop that calls tools through a local OpenAI-compatible model server, falling back to a
second provider.

Tools: `media` (playerctl, wpctl), `apps`, `weather` (Open-Meteo), `timer` (systemd user timers).

## Build

```sh
cargo build --release   # target/release/{monod,monoctl}
```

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

The unit caps memory at 150 MB and sandboxes the daemon (`ProtectSystem=strict`, read-only home,
private `/tmp`). Apps launched by the `apps` tool and timers run in their own transient user units,
outside that cgroup and sandbox.

Requires `playerctl`, `wpctl`, `notify-send` and `systemd-run`; `uwsm` is used to launch apps when
present, otherwise `gtk-launch`. `monoctl doctor` checks all of them.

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

## Development

```sh
just setup   # install dev tools
just hooks   # install the pre-commit hook
just check   # fmt, clippy, tests, deny, audit, machete, typos, taplo, gitleaks
```

See `docs/ARCHITECTURE.md`.

## License

MIT
