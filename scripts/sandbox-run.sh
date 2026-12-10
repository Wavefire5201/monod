#!/usr/bin/env bash
# Run a command under the sandbox of contrib/mono.service: scripts/sandbox-run.sh <argv...>
# Answers "does X work under monod's sandbox". Exits with the command's status.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
unit="$root/contrib/mono.service"
(($#)) || { echo "usage: $0 <argv...>" >&2; exit 2; }

rt="${XDG_RUNTIME_DIR:?XDG_RUNTIME_DIR unset}"
state="${XDG_STATE_HOME:-$HOME/.local/state}"
cache="${XDG_CACHE_HOME:-$HOME/.cache}"

# Same as the unit's ExecStartPre: a missing `-` ReadWritePaths entry stays read-only.
mkdir -p "$HOME/Documents/Mono" "$rt/mono" "$state/mono" "$cache/mono"

props=()
in_service=0
while IFS= read -r line; do
  case $line in
    '[Service]') in_service=1; continue ;;
    '['*) in_service=0; continue ;;
  esac
  ((in_service)) || continue
  case $line in
    NoNewPrivileges=* | PrivateTmp=* | Protect*=* | Restrict*=* | LockPersonality=* | \
      MemoryDenyWriteExecute=* | SystemCallArchitectures=* | ReadWritePaths=* | MemoryMax=*)
      line=${line//%t/$rt}
      line=${line//%S/$state}
      line=${line//%C/$cache}
      line=${line//%h/$HOME}
      props+=(-p "$line")
      ;;
  esac
done <"$unit"

envs=()
for v in WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS HYPRLAND_INSTANCE_SIGNATURE XDG_RUNTIME_DIR; do
  [[ -n ${!v:-} ]] && envs+=(-E "$v=${!v}")
done
# Tools below resolve their own dirs from these.
for v in XDG_STATE_HOME XDG_CACHE_HOME XDG_CONFIG_HOME; do
  [[ -n ${!v:-} ]] && envs+=(-E "$v=${!v}")
done

exec systemd-run --user --pipe --wait --collect --quiet "${props[@]}" "${envs[@]}" -- "$@"
