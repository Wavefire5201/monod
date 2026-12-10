#!/usr/bin/env bash
# Follow-up ring holds full while the reply is spoken, then drains; Mono label. Headless.
cd "$(dirname "$0")/.." && QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=rhi QSG_RHI_BACKEND=opengl \
  timeout 20 qs -p tests/hold 2>&1 | grep -E 'PASS|FAIL|qml.*(Error|error)'
