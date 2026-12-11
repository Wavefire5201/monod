set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# Full gate: everything CI runs.
check:
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    cargo nextest run
    cargo test --doc
    cargo deny check
    cargo audit
    cargo machete
    typos
    taplo fmt --check
    gitleaks dir . --no-banner

# Recall eval with the real embedder (needs `monoctl memory fetch-model`).
eval-recall:
    cargo test --release --test recall_eval -- --ignored recall_eval_potion --nocapture

# Recall over 10k facts with the real embedder: p95 <= 50 ms.
bench-recall:
    cargo test --release --test recall_eval -- --ignored recall_bench --nocapture

# Apply auto-fixes.
fix:
    cargo fmt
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
