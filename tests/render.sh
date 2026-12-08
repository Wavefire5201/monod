#!/usr/bin/env bash
# Render the overlay headlessly (GPU via offscreen OpenGL) and build contact sheets.
# Usage: tests/render.sh <out-dir>
set -euo pipefail
out=${1:?usage: tests/render.sh <out-dir>}
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
rm -f "${out:?}"/*.png
QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=rhi QSG_RHI_BACKEND=opengl HW_FRAMES="$out" \
  timeout 30 qs -p "$root/tests/ui" 2>&1 | grep -E 'ERROR|WARN.*(qml|scene|QML)' || true
cd "$out"
magick montage $(ls [0-9]*.png | head -6) -tile 2x3 -geometry 960x540+4+4 -background '#111' sheetA.png
magick montage $(ls [0-9]*.png | tail -n +7) -tile 2x3 -geometry 960x540+4+4 -background '#111' sheetB.png
ls "$out"
