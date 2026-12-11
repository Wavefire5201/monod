# Evals

Hand-run checks against a live model. They are a cargo example, so `just check`, `cargo test`
and nextest never run them; the binary also refuses to start under nextest. Their case
parsing and scoring live in `src/eval.rs`, whose unit tests do run in `just check`.

## Utterances

```sh
cargo run --example eval -- utterances [--provider local|cpa] [--filter <tool>] [--json out.json]
```

Each case in `utterances.toml` gets one model round with the real system prompt and tool
schemas, and the first tool call is scored (`src/eval.rs`, `score`). A case the fast path takes
is scored as served `fast` and never reaches the model. The run prints accuracy overall and per
tool, every miss with what was called, and first-token and total milliseconds (p50/p95). It
exits 1 below 95%.

- Nothing is executed. The tools sit on a `FakeRunner` and `Hypr::none()`, and `before`
  history is written as the agent would store it, never run.
- Every request carries the same fictional context: Thursday 10 December 2026, 15:04,
  Europe/Lisbon, location Lisbon, focused window kitty "notes", and a profile with home
  Lisbon, metric units and a 24-hour clock. The user's own profile, files, windows and
  clipboard are never read.
- Provider settings come from `[llm]` in `$XDG_CONFIG_HOME/mono/config.toml` (or `--config`);
  nothing else in that file is used. Only the chosen provider is in `order`, and its URL is
  printed before the first request. `--url <base>` replaces it, for a fake server.
- `screen` is left out unless `--screen` is given; cases tagged `requires_no_screen` run only
  without it and `requires_screen` only with it.

Options: `--provider` (default `cpa`), `--url`, `--config`, `--filter <tool>` (or `answer`),
`--screen`, `--json <file>`.
