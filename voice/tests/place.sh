#!/usr/bin/env bash
# Bubble placement when the overlay is still 0×0 at wake time.
cd "$(dirname "$0")/.." && QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=rhi QSG_RHI_BACKEND=opengl \
  timeout 20 qs -p tests/place 2>&1 | grep -E 'PASS|FAIL|qml.*(Error|error)'
