#!/usr/bin/env bash
# Start the release monod on temp XDG dirs, idle 60 s, print its PSS; fail above 25 MB.
#   --embedder  then seed memory.db, ask twice (the first starts the lazy model load, the
#               second embeds) and wait out one memory tick; print PSS, RSS and threads and
#               fail above 80 MB. Needs `monoctl memory fetch-model` (the model is symlinked
#               from the real cache, never copied).
#   --unload    with --embedder: also wait for the idle unload (~11 min) and print PSS again.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
bin="$root/target/release/monod"
ctl="$root/target/release/monoctl"
idle_limit_kb=25600
embedder_limit_kb=81920
embedder=0
unload=0
for a in "$@"; do
    case $a in
        --embedder) embedder=1 ;;
        --unload) unload=1 ;;
        *) echo "usage: $0 [--embedder [--unload]]" >&2; exit 2 ;;
    esac
done
((unload <= embedder)) || { echo "--unload needs --embedder" >&2; exit 2; }
[[ -x $bin && -x $ctl ]] || { echo "build first: cargo build --release" >&2; exit 2; }
models="${XDG_CACHE_HOME:-$HOME/.cache}/mono/models"
if ((embedder)); then
    [[ -d $models/potion-base-8M ]] || { echo "no model: monoctl memory fetch-model" >&2; exit 2; }
    command -v sqlite3 >/dev/null || { echo "--embedder needs sqlite3" >&2; exit 2; }
fi

tmp="$(mktemp -d)"
pid=""
cleanup() {
    [[ -n $pid ]] && kill "$pid" 2>/dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT

mkdir -p "$tmp"/{run,state,cache/mono,config/mono}
chmod 700 "$tmp/run"
((embedder)) && ln -s "$models" "$tmp/cache/mono/models"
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

xdg=(XDG_RUNTIME_DIR="$tmp/run" XDG_STATE_HOME="$tmp/state" XDG_CACHE_HOME="$tmp/cache"
    XDG_CONFIG_HOME="$tmp/config" HOME="$tmp")
# As in contrib/mono.service.
env "${xdg[@]}" MALLOC_MMAP_THRESHOLD_=131072 MONO_LOG="info,mono::memory=debug" "$bin" 2>"$tmp/monod.log" &
pid=$!

alive() { kill -0 "$pid" 2>/dev/null || { echo "monod exited early:" >&2; cat "$tmp/monod.log" >&2; exit 1; }; }
kb() { awk -v k="$1:" '$1 == k {print $2}' "$2"; }
report() {
    alive
    local pss rss threads
    pss=$(kb Pss "/proc/$pid/smaps_rollup")
    rss=$(kb Rss "/proc/$pid/smaps_rollup")
    threads=$(kb Threads "/proc/$pid/status")
    echo "$1 PSS_kB $pss RSS_kB $rss Threads: $threads"
    REPLY=$pss
}

if ((embedder)); then
    db="$tmp/state/mono/memory.db"
    for _ in $(seq 100); do [[ -S $tmp/run/mono/mono.sock && -f $db ]] && break; sleep 0.1; done
    # 500 placeholder facts, plus two the asks name. The triggers fill the FTS index; the
    # memory tick embeds them once the model is loaded.
    sqlite3 "$db" >/dev/null <<'SQL'
PRAGMA busy_timeout = 5000;
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 500)
INSERT INTO facts(text, norm, kind, created, valid_from)
SELECT 'Sam visited Porto on trip number ' || i || '.', 'sam visited porto on trip number ' || i,
       'event', unixepoch(), unixepoch() FROM n;
INSERT INTO facts(text, norm, kind, created, valid_from) VALUES
    ('The user''s sister is Mei.', 'the user''s sister is mei', 'fact', unixepoch(), unixepoch()),
    ('Mei works as a nurse in Lisbon.', 'mei works as a nurse in lisbon', 'fact', unixepoch(), unixepoch());
SQL
fi

sleep 60
report idle
((REPLY <= idle_limit_kb)) || { echo "over budget (limit $idle_limit_kb kB)" >&2; exit 1; }
((embedder)) || exit 0

ask() { env "${xdg[@]}" "$ctl" ask "$1" >/dev/null 2>&1 || true; }
ask "what does my sister do"
for _ in $(seq 100); do grep -q "embedder loaded" "$tmp/monod.log" && break; sleep 0.1; done
grep -q "embedder loaded" "$tmp/monod.log" || { echo "the embedder never loaded:" >&2; cat "$tmp/monod.log" >&2; exit 1; }
ask "where does Mei work"
# One memory tick (60 s) backfills the seeded facts' vectors with the loaded model.
sleep 65
report embedder
loaded=$REPLY
echo "vectors $(sqlite3 "$db" 'SELECT count(*) FROM facts_vec') of $(sqlite3 "$db" 'SELECT count(*) FROM facts')"
grep -E "embedder loaded|backfilled" "$tmp/monod.log" | sed 's/\x1b\[[0-9;]*m//g; s/^/log: /' || true
((loaded <= embedder_limit_kb)) || { echo "over budget (limit $embedder_limit_kb kB)" >&2; exit 1; }
((unload)) || exit 0

for _ in $(seq 780); do grep -q "embedder unloaded" "$tmp/monod.log" && break; sleep 1; done
grep -q "embedder unloaded" "$tmp/monod.log" || { echo "the embedder never unloaded" >&2; exit 1; }
report unloaded
