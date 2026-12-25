set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# Everything CI runs.
check: check-rust check-voice check-overlay check-repo

# monod and monoctl.
check-rust:
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    cargo nextest run
    cargo test --doc
    cargo deny check
    cargo audit
    cargo machete
    taplo fmt --check

# The voice engine: lint, and the tests that need no mic, hex or model server.
check-voice:
    cd voice && uv sync --quiet --locked && ./fetch-models.sh
    cd voice && uv run ruff check . && uv run ruff format --check .
    cd voice && for t in monobrain mirror wake; do echo "-- $t"; uv run python "tests/${t}_test.py"; done

# The Linux overlay and its Hyprland plugin (Arch: qt6-declarative quickshell hyprland mesa).
check-overlay:
    scripts/check-overlay.sh

# Spelling, shell scripts and secrets.
check-repo:
    typos
    git ls-files '*.sh' scripts/hooks | xargs uvx --quiet --from shellcheck-py shellcheck -x
    gitleaks dir . --no-banner

# Install or update mono for this user; `just install --voice` adds the voice and overlay.
install *args:
    scripts/install.sh {{args}}

# Recall eval with the real embedder (needs `monoctl memory fetch-model`).
eval-recall:
    cargo test --release --test recall_eval -- --ignored recall_eval_potion --nocapture

# Recall over 10k facts with the real embedder: p95 <= 50 ms.
bench-recall:
    cargo test --release --test recall_eval -- --ignored recall_bench --nocapture

# Apply auto-fixes.
fix:
    cargo fmt
    cd voice && uv run ruff check --fix . && uv run ruff format .
    taplo fmt
    typos --write-changes

# Install dev tools (builds go to disk, not tmpfs).
setup:
    #!/usr/bin/env bash
    set -euo pipefail
    export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
    target="$HOME/.cache/mono-setup-target"
    trap 'rm -rf "$target"' EXIT
    for tool in cargo-nextest cargo-audit@0.22.2 cargo-deny@0.21.0 cargo-machete@0.9.1 typos-cli@1.49.0 taplo-cli; do
        cargo install --locked --target-dir "$target" "$tool"
    done
    rm -rf "$target"
    version=8.30.1
    mkdir -p "$HOME/.local/bin"
    dir="$(mktemp -d "${XDG_CACHE_HOME:-$HOME/.cache}/gitleaks.XXXXXX")"
    curl -fsSL "https://github.com/gitleaks/gitleaks/releases/download/v${version}/gitleaks_${version}_linux_x64.tar.gz" \
        | tar -xz -C "$dir" gitleaks
    install -m 755 "$dir/gitleaks" "$HOME/.local/bin/gitleaks"
    rm -rf "$dir"

# Install the pre-commit hook.
hooks:
    ln -sf ../../scripts/hooks/pre-commit .git/hooks/pre-commit
