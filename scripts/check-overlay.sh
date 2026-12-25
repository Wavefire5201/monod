#!/usr/bin/env bash
# Lint the QML, run the overlay's headless tests, and compile the Hyprland plugin.
# Needs qt6-declarative, quickshell, an OpenGL driver (Mesa's llvmpipe will do), hyprland's headers and make.
set -euo pipefail
cd "$(dirname "$0")/.."
QT=${QT_BIN:-/usr/lib/qt6/bin}
qml=/usr/lib/qt6/qml
fail=0

# Quickshell.Hyprland only re-exports submodules, and some qmllint versions give up on a module whose own
# type file is empty. Flatten their types into one module ahead of the installed copy.
flat=$(mktemp -d)
trap 'rm -rf "$flat"' EXIT
hypr=$flat/Quickshell/Hyprland
mkdir -p "$hypr"
{
  echo "module Quickshell.Hyprland"
  for t in "$qml"/Quickshell/Hyprland/_*/*.qmltypes; do cp "$t" "$hypr/" && echo "typeinfo ${t##*/}"; done
  echo "depends QtQuick"
  echo "depends Quickshell"
} > "$hypr/qmldir"

# Two categories are wrong about Quickshell's own types (PanelWindow, captureSource). The tests load Bubble.qml dynamically, so qmllint can't see into it.
"$QT/qmllint" --uncreatable-type disable --incompatible-type disable --max-warnings 0 --bare \
  -I "$flat" -I "$qml" overlay/linux/*.qml || fail=1

for t in place hold edge; do
  out=$(bash "overlay/linux/tests/$t.sh" || true)
  if ! grep -q PASS <<< "$out" || grep -qE 'FAIL|Error|error:' <<< "$out"; then
    printf '%s\n' "$t failed:" "$out"
    fail=1
  else
    echo "ok   overlay $t ($(grep -c PASS <<< "$out") checks)"
  fi
done

make -C overlay/hyprland-glass
exit "$fail"
