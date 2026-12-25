# Working on mono

A voice-first desktop agent. One repo, three parts that talk over sockets:

| Path | What | Language |
| --- | --- | --- |
| `src/` | `monod` (the agent: model routing, tools, memory) and `monoctl` (its CLI) | Rust |
| `voice/` | wake word, speaker check, transcription, speech | Python (uv) |
| `overlay/linux/` | the glass conversation overlay | QML (Quickshell) |
| `overlay/hyprland-glass/` | Hyprland plugin that draws the glass in the compositor | C++ |

Read `docs/ARCHITECTURE.md` before changing `src/`, `docs/VOICE.md` before `voice/` or `overlay/`, and
`docs/OVERLAY.md` before touching how the glass looks or moves.

## Checks

`just check` is what CI runs. While working, run the part you touched: `just check-rust`, `check-voice`,
`check-overlay` or `check-repo`. `just fix` formats. Report a check as passing only after running it.

## Rules

- **Safety is the product.** Every tool action declares a tier (`Read`, `Act`, `Confirm`, `Never`) in
  `src/safety.rs`. Text from outside (pages, files, the clipboard, the screen) is wrapped as untrusted and
  taints the conversation. A new action needs a tier, a `promotion_table` row and a red-team case.
- **No shell.** Tools run fixed programs with argument lists, never a command string, and never put secrets in argv.
- **The prompt is budgeted.** Tests cap the system prompt and tool schemas, and they stay byte-stable so
  providers can cache them.
- **monod stays small:** under 25 MB idle (`scripts/measure-ram.sh`), one thread for the daemon. No `unsafe`,
  no `unwrap` or `expect` outside tests.
- **Test without the desktop.** Tests use fakes (`tests/support/`) and temporary XDG directories. Never point a
  test at the live `monod` socket, the user's memory database, clipboard or microphone.
- **Voice data is private.** Voiceprints, recordings, transcripts, model files and `docs/superpowers/` are never committed.
- Conventional Commits: `type(scope): description`. Scopes are the part touched: `memory`, `voice`, `overlay`, `glass`.

## On a Mac

The Rust and voice code builds and tests there; tests that need Linux are skipped, and CI runs them. The tools that
control the desktop, the overlay and the glass plugin are Linux only, so test those on Linux.

```sh
brew install rustup just uv jq gitleaks typos-cli taplo cargo-nextest cargo-deny cargo-audit
export PATH="$(brew --prefix rustup)/bin:$PATH"    # also in ~/.zshrc; the pinned toolchain installs itself
cargo install --locked cargo-machete               # not in Homebrew
just hooks
just check-rust && just check-voice
```
