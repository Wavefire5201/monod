#!/usr/bin/env bash
# Install the pinned gitleaks release into ~/.local/bin (it isn't on crates.io).
set -euo pipefail
version=8.30.1
sha256=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
curl -fsSL -o "$dir/g.tar.gz" \
  "https://github.com/gitleaks/gitleaks/releases/download/v${version}/gitleaks_${version}_linux_x64.tar.gz"
echo "$sha256  $dir/g.tar.gz" | sha256sum --check --quiet
tar -xzf "$dir/g.tar.gz" -C "$dir" gitleaks
install -Dm 755 "$dir/gitleaks" "$HOME/.local/bin/gitleaks"
