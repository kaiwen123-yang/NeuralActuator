#!/usr/bin/env bash
# One independent, memory-limited R2-F service. The tmux pane follows its output.
set -euo pipefail
cd "$(dirname "$0")/.."
source native/activate.sh
B=$NA_RUNS_DIR
R=$(cat "$B/records/current-r1")
test "$R" = "$B/NA-R1-7u9ih7fM"
test "$(git branch --show-current)" = codex/dev2-native-20261210
test "$(git -C "$R/upstream" rev-parse HEAD)" = 3926da3d8631fbe7d7f42ac6f6d116608a001d03
git -C "$R/upstream" diff --exit-code HEAD -- NeuralActuator
test -s "$R/motor-queue-B7k07Rw1/queue.exit"
! systemctl --user is-active --quiet na-r2-motor-original.service || exit 73
exec 8>>"$B/native.lock"
flock -n 8 || exit 73
for pattern in "$R/NA-R2-free-*" "$R/free-queue-*"; do
    if compgen -G "$pattern" >/dev/null; then echo 'Existing free run or queue. No restart.' >&2; exit 75; fi
done
Q=$(mktemp -d "$R/free-queue-XXXXXXXX")
echo "$Q"
printf 'free\n' > "$Q/order.txt"
printf '%s\n' 'R2-F only' 'CUDA_VISIBLE_DEVICES=0' 'XLA_PYTHON_CLIENT_PREALLOCATE=false' 'MUJOCO_GL=egl' 'PYOPENGL_PLATFORM=egl' > "$Q/runtime.txt"
touch "$Q/events.tsv" "$Q/free.log"
bash native/free/offline/serial.sh "$R" "$Q" > "$Q/console.log" 2>&1 &
pid=$!
echo "$pid" > "$Q/queue.pid"
python -B native/monitor.py "$pid" "$Q" > "$Q/monitor.log" 2>&1 &
mon=$!
PYTHONPATH="$NA_POST" CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B native/free_follow.py "$Q" "$pid" > "$Q/follow.log" 2>&1 &
listener=$!
rc=0
wait "$pid" || rc=$?
echo "$rc" > "$Q/queue.exit"
wait "$mon" || true
wait "$listener" || echo 'Review local receipt error' >&2
exit "$rc"
