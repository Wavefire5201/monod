#!/usr/bin/env bash
# Lint the QML, run the overlay's headless tests, and compile the Hyprland plugin.
# Needs qt6-declarative, quickshell, an OpenGL driver (Mesa's llvmpipe will do), hyprland's headers and make.
set -euo pipefail
cd "$(dirname "$0")/.."
QT=${QT_BIN:-/usr/lib/qt6/bin}
fail=0

# Two categories are wrong about Quickshell's own types (PanelWindow, captureSource). The tests load Bubble.qml dynamically, so qmllint can't see into it.
"$QT/qmllint" --uncreatable-type disable --incompatible-type disable --max-warnings 0 -I /usr/lib/qt6/qml overlay/linux/*.qml || fail=1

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
