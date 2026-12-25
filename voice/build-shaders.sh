#!/usr/bin/env bash
# Compile shaders/*.frag to .qsb (Qt 6 RHI). Re-run after editing a shader.
set -euo pipefail
cd "$(dirname "$0")/shaders"
for f in *.frag; do
  /usr/lib/qt6/bin/qsb --glsl "300es,330" --hlsl 50 --msl 12 -o "$f.qsb" "$f"
done
