#!/usr/bin/env bash
# Edge cases for the conversation UI, headless. Usage: tests/edge.sh [frames-dir]
cd "$(dirname "$0")/.." && mkdir -p "${1:-/dev/null/..}" 2>/dev/null
QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=rhi QSG_RHI_BACKEND=opengl HW_FRAMES="${1:-}" \
  timeout 120 qs -p tests/edge 2>&1 | grep -E 'PASS|FAIL|EDGE|qml.*(Error|error)|TypeError|ReferenceError'
