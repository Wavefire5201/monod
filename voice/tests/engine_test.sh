#!/usr/bin/env bash
# Feed synthetic clips through the engine; check wake/no-wake and the final text.
# Needs the running hex service. Regenerate clips with: .venv/bin/python tests/make_wavs.py
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
check() { # clip expected-keyword expected-text-substring [wake phrase, default hermes]
  out=$(timeout 40 .venv/bin/python engine.py --speaker any --wake "${4:-hermes}" --file "tests/wavs/$1.wav" < /dev/null)
  kw=$(grep -o '"keyword": "[a-z_]*"' <<<"$out" | head -1 | cut -d'"' -f4)
  final=$(grep '"type": "final"' <<<"$out" | head -1)
  if [[ "$kw" == "$2" && "$final" == *"$3"* ]]; then echo "ok   $1 -> ${kw:-none}"; else echo "FAIL $1 -> kw=${kw:-none} final=$final"; fail=1; fi
}
check pos      hey_hermes "call mom tomorrow"
check pos_ok   ok_hermes  "calendar today"
check pos_bare hermes     "volume down"
check pos_wait hey_hermes "calendar today"   # wake, a pause for the overlay, then the question
check pos_mono hey_mono  "tomorrow at 5" mono
check neg      ""         ""
check neg_chat ""         ""
check neg      ""         "" mono
check neg_chat ""         "" mono
exit $fail
