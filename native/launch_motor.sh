#!/usr/bin/env bash
# Invoke once in a transient, memory-limited user unit.
set -euo pipefail
cd "$(dirname "$0")/.."
source native/activate.sh
B=$NA_RUNS_DIR
R=$(cat "$B/records/current-r1")
test "$R" = "$B/NA-R1-7u9ih7fM"
test "$(cat "$R/native-queue.exit")" = 1
test "$(git branch --show-current)" = codex/dev2-native-20261210
test "$(git -C "$R/upstream" rev-parse HEAD)" = 3926da3d8631fbe7d7f42ac6f6d116608a001d03
git -C "$R/upstream" diff --exit-code HEAD -- NeuralActuator
exec 8>"$B/native.lock"
flock -n 8 || exit 73
if compgen -G "$R/NA-R2-motor-*" >/dev/null; then echo 'Existing R2-M; refusing duplicate.' >&2; exit 75; fi
if compgen -G "$R/motor-queue-*" >/dev/null; then echo 'Review previous independent queue first.' >&2; exit 75; fi
Q=$(mktemp -d "$R/motor-queue-XXXXXXXX")
echo "$Q"
printf 'motor\n' > "$Q/order.txt"
printf '%s\n' 'R2-M only' 'CUDA_VISIBLE_DEVICES=0' 'XLA_PYTHON_CLIENT_PREALLOCATE=false' 'MUJOCO_GL=egl' 'PYOPENGL_PLATFORM=egl' > "$Q/runtime.txt"
touch "$Q/events.tsv"
bash native/motor/offline/serial.sh "$R" "$Q" > "$Q/console.log" 2>&1 &
pid=$!
echo "$pid" > "$Q/queue.pid"
python -B native/monitor.py "$pid" "$Q" > "$Q/monitor.log" 2>&1 &
mon=$!
PYTHONPATH="$NA_POST" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B native/motor_follow.py "$Q" "$pid" > "$Q/follow.log" 2>&1 &
listener=$!
rc=0
wait "$pid" || rc=$?
echo "$rc" > "$Q/queue.exit"
wait "$mon" || true
wait "$listener" || echo 'Review local receipt error' >&2
exit "$rc"
