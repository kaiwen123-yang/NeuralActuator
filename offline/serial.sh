#!/usr/bin/env bash
# One foreground queue, no scheduler. Each official chain gets its own detached checkout.
set -euo pipefail
KIT="$(cd "$(dirname "$0")/.." && pwd)"
R1="$(realpath "$1")"
shift
export NA_RUNS_DIR="$(dirname "$R1")" NA_GPU=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1
export PATH="/usr/lib/wsl/lib:$PATH"
unset PYTHONPATH PYTHONHOME
P="$NA_RUNS_DIR/.na-py310/bin/python"
cd "$KIT"
exec 9>"$R1/.single-gpu-lock"
flock -n 9 || { echo 'This run already owns the GPU queue.' >&2; exit 73; }
"$P" -B check_r1.py "$R1" all
"$P" -B offline/metrics.py "$R1" "$R1/verified-before-training"
test "$(git -C "$R1/upstream" rev-parse HEAD)" = 3926da3d8631fbe7d7f42ac6f6d116608a001d03
git -C "$R1/upstream" diff --exit-code HEAD -- NeuralActuator
if (( $# == 0 )); then set -- weight sensor free motor so101 franka subsets so101_extended; fi
Q="$(mktemp -d "$R1/queue-XXXXXXXX")"
printf '%s\n' "$@" > "$Q/order.txt"
printf '%s\n' "CUDA_VISIBLE_DEVICES=0" "XLA_PYTHON_CLIENT_PREALLOCATE=false" "MUJOCO_GL=egl" "PYOPENGL_PLATFORM=egl" > "$Q/runtime.txt"
echo "Queue $Q"
mark() { printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" | tee -a "$Q/events.tsv"; }
monitor=''
finish() {
    local status=$?
    if [[ -n "$monitor" ]]; then kill "$monitor" 2>/dev/null || true; fi
    mark queue "exit=$status"
}
trap finish EXIT
for chain in "$@"; do
    case "$chain" in weight|sensor|free|motor|so101|franka|subsets|so101_extended) ;; *) exit 2;; esac
    if compgen -G "$R1/NA-R2-$chain-*" >/dev/null; then
        mark "$chain" existing_run_review_required
        exit 75
    fi
    mark "$chain" start
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu --format=csv,nounits -l 2 > "$Q/$chain-gpu.csv" &
    monitor=$!
    if bash run_wsl.sh train "$R1" "$chain" > "$Q/$chain.log" 2>&1; then
        mark "$chain" trained
    else
        rc=$?
        mark "$chain" "train_failure=$rc"
        tail -c 2400 "$Q/$chain.log"
        exit "$rc"
    fi
    kill "$monitor" 2>/dev/null || true
    monitor=''
    runs=("$R1"/NA-R2-"$chain"-*)
    [[ "${#runs[@]}" == 1 ]]
    run="${runs[0]}"
    test -s "$run/produced.sha256"
    (cd "$run/code/NeuralActuator" && sha256sum -c "$run/produced.sha256") > "$Q/$chain-hashes.txt"
    if "$P" -B "$KIT/offline/eval_chain.py" "$run" "$chain" > "$Q/$chain-eval.log" 2>&1; then
        mark "$chain" evaluated
    else
        mark "$chain" evaluation_failed
        tail -c 1800 "$Q/$chain-eval.log"
        exit 1
    fi
done
mark R2 complete
