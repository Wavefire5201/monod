#!/usr/bin/env bash
# Start the release monod on temp XDG dirs, idle 60 s, print its PSS; fail above 25 MB.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
bin="$root/target/release/monod"
limit_kb=25600
[[ -x $bin ]] || { echo "build first: cargo build --release" >&2; exit 2; }

tmp="$(mktemp -d)"
pid=""
cleanup() {
    [[ -n $pid ]] && kill "$pid" 2>/dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT

mkdir -p "$tmp"/{run,state,cache,config/mono}
chmod 700 "$tmp/run"
# Closed ports: the measurement never reaches a real model server.
cat >"$tmp/config/mono/config.toml" <<'T'
[llm]
order = ["local", "cpa"]

[llm.local]
url = "http://127.0.0.1:9/v1"
model = "qwen4"

[llm.cpa]
url = "http://127.0.0.1:9/v1"
model = "gpt-5.6-luna"
T

env XDG_RUNTIME_DIR="$tmp/run" XDG_STATE_HOME="$tmp/state" XDG_CACHE_HOME="$tmp/cache" \
    XDG_CONFIG_HOME="$tmp/config" HOME="$tmp" "$bin" 2>"$tmp/monod.log" &
pid=$!

sleep 60
kill -0 "$pid" 2>/dev/null || { echo "monod exited early:" >&2; cat "$tmp/monod.log" >&2; exit 1; }
pss=$(awk '/^Pss:/{print $2}' "/proc/$pid/smaps_rollup")
echo "PSS_kB $pss"
((pss <= limit_kb)) || { echo "over budget (limit $limit_kb kB)" >&2; exit 1; }
