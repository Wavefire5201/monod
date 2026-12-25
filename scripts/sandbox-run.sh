#!/usr/bin/env bash
# Run a command under the sandbox of contrib/mono.service: scripts/sandbox-run.sh <argv...>
# Answers "does X work under monod's sandbox". Exits with the command's status.
# Paths containing spaces are unsupported (the unit's ReadWritePaths is space-separated).
set -euo pipefail
shopt -u patsub_replacement 2>/dev/null || true # bash >= 5.2: keep '&' in replacements literal

root="$(cd "$(dirname "$0")/.." && pwd)"
unit="$root/contrib/mono.service"
(($#)) || {
  echo "usage: $0 <argv...>" >&2; exit 2
}

rt="${XDG_RUNTIME_DIR:?XDG_RUNTIME_DIR unset}"
state="${XDG_STATE_HOME:-$HOME/.local/state}"
cache="${XDG_CACHE_HOME:-$HOME/.cache}"

# Same as the unit's ExecStartPre and RuntimeDirectoryMode: a missing `-` ReadWritePaths entry
# stays read-only, and the runtime dir is 0700.
mkdir -p "$HOME/Documents/Mono" "$state/mono" "$cache/mono"
install -d -m 0700 "$rt/mono"

props=()
state_mode=""
declare -A seen=()
in_service=0
while IFS= read -r line || [[ -n $line ]]; do
  line=${line//$'\r'/}
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  case $line in
    '' | '#'* | ';'*) continue ;;
    '[Service]')
      in_service=1; continue
      ;;
    '['*)
      in_service=0; continue
      ;;
  esac
  ((in_service)) || continue
  [[ $line == *=* ]] || continue
  key=${line%%=*}
  val=${line#*=}
  key="${key%"${key##*[![:space:]]}"}"
  val="${val#"${val%%[![:space:]]*}"}"
  case $key in
    NoNewPrivileges | PrivateTmp | Protect* | Restrict* | LockPersonality | \
      MemoryDenyWriteExecute | SystemCallArchitectures | ReadWritePaths | MemoryMax | Environment)
      val=${val//"%t"/"$rt"}
      val=${val//"%S"/"$state"}
      val=${val//"%C"/"$cache"}
      val=${val//"%h"/"$HOME"}
      props+=(-p "$key=$val")
      seen[$key]=1
      ;;
    StateDirectoryMode) state_mode=$val ;;
    Private* | System* | ReadOnlyPaths | InaccessiblePaths | CapabilityBoundingSet)
      echo "sandbox-run: warning: unit line '$key=' is not applied; teach this script" >&2
      ;;
  esac
done <"$unit"

# Like systemd at every start: StateDirectoryMode resets the state dir's mode.
if [[ -n $state_mode ]]; then chmod "$state_mode" "$state/mono"; fi

missing=()
for k in ProtectSystem ProtectHome MemoryDenyWriteExecute MemoryMax ReadWritePaths Environment; do
  [[ -n ${seen[$k]:-} ]] || missing+=("$k")
done
if ((${#missing[@]})); then
  echo "sandbox-run: missing from $unit: ${missing[*]}" >&2
  exit 1
fi

envs=()
for v in WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS HYPRLAND_INSTANCE_SIGNATURE XDG_RUNTIME_DIR \
  XDG_STATE_HOME XDG_CACHE_HOME XDG_CONFIG_HOME; do
  [[ -n ${!v:-} ]] && envs+=(-E "$v=${!v}")
done

rc=0
systemd-run --user --pipe --wait --collect --quiet --expand-environment=no \
  --working-directory="$PWD" "${props[@]}" "${envs[@]}" -- "$@" || rc=$?
if ((rc >= 200 && rc < 243)); then
  echo "sandbox-run: exit $rc looks like a systemd setup failure (namespace/sandbox); see: journalctl --user -e" >&2
fi
exit "$rc"
