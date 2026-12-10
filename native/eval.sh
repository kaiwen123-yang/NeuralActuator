#!/usr/bin/env bash
# Start from a prepared checkout and environment. Fail closed on a failed preflight.
set -euo pipefail
source "$(dirname "$0")/activate.sh"
cd "$NA_ROOT"
B="$NA_RUNS_DIR"
exec 8>"$B/native.lock"
flock -n 8 || exit 73
T="$(mktemp -d "$B/logs/check-XXXXXXXX")"
echo "$T"
exec > >(tee "$T/full.log") 2>&1
trap 'echo "$?" > "$T/status"' EXIT
date -Is
(cd "$NA_KIT" && bash run_wsl.sh check)
python -m pip check
python -B gpu_check.py
python -B native/probe.py
python -B offline/egl_probe.py "$B/inspection"
(cd "$B/weights" && sha256sum -c "$NA_ROOT/weights.sha256")
test -s "$B/inspection/r0/inventory.json"
cd "$NA_KIT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu --format=csv,nounits -l 1 > "$T/gpu-all.csv" &
mon=$!
trap 'rc=$?; kill "$mon" 2>/dev/null || true; echo "$rc" > "$T/status"' EXIT
bash run_wsl.sh all 2>&1 | tee "$T/all.log"
kill "$mon" 2>/dev/null || true
wait "$mon" 2>/dev/null || true
trap 'echo "$?" > "$T/status"' EXIT
R="$(sed -n 's/^R1 working directory: //p' "$T/all.log")"
test -s "$R/R1_summary.json"
test "$(dirname "$R")" = "$B"
cp "$T/gpu-all.csv" "$B/records/gpu-all.csv"
echo "$R" > "$B/records/current-r1"
cd "$NA_ROOT"
D="$R/verified"; mkdir -p "$D/r1/official"
python -B offline/prepare.py "$R"
python -B offline/inventory.py "$R" "$D/r0"
python -B offline/metrics.py "$R" "$D/r1"
python -B offline/test_metrics.py "$R"
cp "$R"/upstream/NeuralActuator/outputs/*.json "$D/r1/official/"
cp "$R"/{environment.txt,R1_summary.json} "$D/r1/"
python -B offline/benchmark.py "$R" "$D/r1"
PYTHONPATH="$NA_POST" python -B offline/compare.py "$B/records/arxiv-v2.html" "$D/r1"
git -C "$R/upstream" diff --exit-code HEAD -- NeuralActuator
date -Is
touch "$D/complete"
