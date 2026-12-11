#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/activate.sh"
cd "$NA_ROOT"
exec 9>state/queue.lock
flock -n 9 || { echo 'Queue lock held'; exit 1; }
if [[ -e reports/server_queue_exit.json || -e state/queue.exit ]]; then
    echo 'Existing queue ended. Inspect status and preserve outputs.'
    exit 2
fi
test -s state/freeze.txt
test -x py310/bin/python
test "$PWD/py310/bin/python" = "$(command -v python)"
test -z "$(git -C project status --porcelain -- server96 offline)"
export NA96_AFFINITY="${NA96_AFFINITY:-0-21}"
taskset -pc "$NA96_AFFINITY" "$BASHPID"
if [[ ! -e state/gate.json ]]; then
    python "$here/preflight.py"
fi
test -s state/gate.json
python "$here/watch.py" >"logs/watch-$(date +%s).log" 2>&1 9>&- &
watcher=$!
rc=0
python "$here/queue96.py" || rc=$?
printf '%s\n' "$rc" > state/queue.exit
wait "$watcher" || true
exit "$rc"
