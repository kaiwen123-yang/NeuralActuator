#!/usr/bin/env bash
# One authorized independent chain. No fallback, restart or other dependency is launched here.
set -euo pipefail
R="$(realpath "$1")"
Q="$(realpath "$2")"
test "$R" = "$(cat "$NA_RUNS_DIR/records/current-r1")"
test "$(dirname "$Q")" = "$R"
cd "$NA_ROOT"
exec 9>"$R/.single-gpu-lock"
flock -n 9 || exit 73
mark() { printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" | tee -a "$Q/events.tsv"; }
mon=''
finish(){
    local rc=$?
    if [[ -n "$mon" ]]; then kill "$mon" 2>/dev/null || true; fi
    mark queue "exit=$rc"
}
trap finish EXIT
if compgen -G "$R/NA-R2-motor-*" >/dev/null; then mark motor existing_run_review_required; exit 75; fi
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || exit 73
python -B - "$R" <<'PY'
from pathlib import Path
from check_r1 import check
import hashlib,json,sys,yaml
r=Path(sys.argv[1])
assert (r/'verified/complete').exists()
assert check(r,'all')==json.loads((r/'R1_summary.json').read_text())
assert (r/'verified/r1/tasks.tsv').read_bytes()==Path('reports/dev2/r1/tasks.tsv').read_bytes()
c=r/'upstream/NeuralActuator/configs/motor_condition.yaml'
assert hashlib.sha256(c.read_bytes()).hexdigest()=='0cdcff7f78b5d2867431378768245de0534813c3da31ce6c42681babc482954b'
assert 'resume_from' not in yaml.safe_load(c.read_text())
PY
python -B offline/metrics.py "$R" "$Q/recheck"
cmp "$Q/recheck/tasks.tsv" "$R/verified/r1/tasks.tsv"
mark motor start
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu --format=csv,nounits -l 2 > "$Q/motor-gpu.csv" &
mon=$!
if (cd "$NA_KIT" && bash run_wsl.sh train "$R" motor) > "$Q/motor.log" 2>&1; then
    mark motor trained
else
    rc=$?; mark motor "train_failure=$rc"; exit "$rc"
fi
runs=("$R"/NA-R2-motor-*)
test "${#runs[@]}" = 1
job="${runs[0]}"
(cd "$job/code/NeuralActuator" && sha256sum -c "$job/produced.sha256") > "$Q/motor-hashes.txt"
if python -B offline/eval_chain.py "$job" motor > "$Q/motor-eval.log" 2>&1; then
    mark motor evaluated
else
    mark motor evaluation_failed; exit 1
fi
mark R2-M complete
