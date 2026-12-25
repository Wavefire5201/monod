#!/usr/bin/env bash
# Load the glass plugin into the running Hyprland, rebuilding it first if Hyprland was updated.
# mono-overlay.service runs this before the overlay when MONO_GLASS=1 is set in voice.env.
set -euo pipefail
[[ ${1:-} != --if-enabled || ${MONO_GLASS:-} == 1 ]] || exit 0
cd "$(dirname "$0")"
if hyprctl plugin list | grep -q '^Plugin mono-glass'; then exit 0; fi

# A plugin that crashes on load takes the session down. Leave a note first, so the next login doesn't repeat it.
note="${XDG_STATE_HOME:-$HOME/.local/state}/mono/glass-loading"
if [[ -e $note ]]; then
  echo "the last load never finished; not trying again. Remove $note to retry." >&2
  exit 1
fi
make --silent
mkdir -p "$(dirname "$note")"
touch "$note"
sync "$note"
out=$(hyprctl plugin load "$PWD/mono-glass.so")
hyprctl plugin list | grep -q '^Plugin mono-glass' && loaded=1 || loaded=0
rm -f "$note"
if ((!loaded)); then
  echo "Hyprland refused the plugin: $out" >&2
  exit 1
fi
