#!/usr/bin/env bash
# One diagnostic campaign in a new project-only MPS service. Termination uses files, never GPU process signals.
set -eu
root="${NA_ROOT:?}"
kit="${WIDE_KIT:?}"
cd "$root"; source "$kit/server96/activate.sh"; export NA_ROOT="$root" WIDE_KIT="$kit"
# This exact expansion was measured with only the original non-MPS W1 active beforehand.
test "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader|xargs)" = '41479'
base="$root/wide-services/diagnostic-$(date +%s)"
umask 077; test ! -e "$base"; mkdir -p "$base"/{pipe,logs}
printf '%s\n' '{"purpose":"diagnostics_only","formal_clients_permitted":false}' > "$base/purpose.json"
export CUDA_MPS_PIPE_DIRECTORY="$base/pipe" CUDA_MPS_LOG_DIRECTORY="$base/logs"
export PYTHONPATH="$kit/ops96:$kit/server96" WIDE_DIAGNOSTICS_ONLY=1 WIDE_STOP_FILE="$base/cooperative-stop.json"
nvidia-cuda-mps-control -d
rc=0; python -B -u "$kit/ops96/wide_bench.py" || rc=$?
python -B - <<'PY'
from wide_safety import *
assert all(not clients(s) for s in servers())
print(control('quit'))
PY
exit "$rc"
