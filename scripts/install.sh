#!/usr/bin/env bash
# Install mono for this user. Re-run to update; nothing is started or restarted.
#   scripts/install.sh            the daemon and monoctl
#   scripts/install.sh --voice    also the voice engine and the overlay (needs uv, quickshell, hex)
set -euo pipefail
cd "$(dirname "$0")/.."
data="${XDG_DATA_HOME:-$HOME/.local/share}/mono"
units="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

cargo build --release --locked
target=$(cargo metadata --format-version 1 --no-deps | jq -r .target_directory)
install -Dm 755 -t "$HOME/.local/bin" "$target"/release/{monod,monoctl}
install -Dm 644 -t "$units" contrib/mono.service
next=mono.service

if [[ ${1:-} == --voice ]]; then
  mkdir -p "$data/voice" "$data/overlay"
  rsync -a --delete --exclude /.venv --exclude /models --exclude /tests/wavs --exclude __pycache__ voice/ "$data/voice/"
  rsync -a --delete --exclude /tests overlay/linux "$data/overlay/"
  rsync -a --delete --exclude '*.so' --exclude shaders.inc overlay/hyprland-glass "$data/overlay/"
  if pkg-config --exists hyprland; then make --silent -C "$data/overlay/hyprland-glass"; fi
  uv sync --quiet --locked --no-dev --project "$data/voice"
  "$data/voice/fetch-models.sh"
  install -Dm 644 -t "$units" contrib/mono-overlay.service
  next="mono.service mono-overlay.service"
fi

systemctl --user daemon-reload
echo "installed. Start it with: systemctl --user enable --now $next"
