#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/activate.sh"
B=$NA_RUNS_DIR
R="$(cat "$B/records/current-r1")"
test -f "$R/verified/complete"
test -s "$R/verified/r1/verification.json"
test -s "$R/verified/r1/latency.json"
test -s "$R/verified/r1/comparison.json"
cd "$NA_ROOT"
exec 8>"$B/native.lock"
flock -n 8 || exit 73
test ! -f "$R/native-queue.pid"
python -B - "$R" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
x=json.loads((r/'verified/r1/verification.json').read_text())
assert x['rollouts']==46 and x['available_windows']==212 and x['step_count']==38544
assert (r/'verified/r1/tasks.tsv').read_bytes()==Path('reports/dev2/r1/tasks.tsv').read_bytes()
PY
cd "$NA_KIT"
bash offline/serial.sh "$R" > "$R/native-queue.log" 2>&1 &
pid=$!
echo "$pid" > "$R/native-queue.pid"
python -B "$NA_ROOT/native/monitor.py" "$pid" "$R" > "$R/native-monitor.log" 2>&1 &
mon=$!
rc=0
wait "$pid" || rc=$?
echo "$rc" > "$R/native-queue.exit"
wait "$mon" || true
exit "$rc"
