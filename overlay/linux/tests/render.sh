#!/usr/bin/env bash
# Render the overlay headlessly (GPU via offscreen OpenGL), frame-exact at 60 fps.
# Usage: tests/render.sh <out-dir> [every-nth-frame]
# Writes frames, a contact sheet of key moments, and out.mp4. Keep <out-dir> off /tmp (tmpfs).
set -euo pipefail
out=${1:?usage: tests/render.sh <out-dir> [every]}
every=${2:-1}
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
rm -f "${out:?}"/*.jpg "${out:?}"/*.png "${out:?}"/out.mp4
QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=rhi QSG_RHI_BACKEND=opengl HW_FRAMES="$out" HW_EVERY="$every" \
  timeout 600 qs -p "$root/tests/ui" 2>&1 | grep -Ev 'Qt version|crash|^\s*$|INFO|Shell ID|Saving logs' || true
cd "$out"
frames=(./[0-9]*.jpg)
echo "frames: ${#frames[@]}"
ffmpeg -loglevel error -y -framerate $((60 / every)) -pattern_type glob -i '[0-9]*.jpg' \
  -c:v libx264 -pix_fmt yuv420p -crf 18 out.mp4
# key moments, cropped around the bubble: pop, ripple, neck, landed, words, transcribing, sweep, sink, evaporate, shake
printf -v keys '%04d.jpg ' 18 24 36 44 66 250 285 306 458 470 478 632
# shellcheck disable=SC2086 # split on purpose
magick montage $keys \
  -crop 860x300+370+530 -tile 3x -geometry +3+3 -background '#111' sheet.jpg
echo "$out/out.mp4  $out/sheet.jpg"
