#!/usr/bin/env bash
# One authorized independent chain. No fallback, restart or other dependency is launched here.
set -euo pipefail
R="$(realpath "$1")"
Q="$(realpath "$2")"
test "$R" = "$(cat "$NA_RUNS_DIR/records/current-r1")"
test "$(dirname "$Q")" = "$R"
cd "$NA_ROOT"
test "$(cat "$Q/order.txt")" = free
exec 9>>"$R/.single-gpu-lock"
flock -n 9 || exit 73
mark() { printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" | tee -a "$Q/events.tsv"; }
mon=''
finish(){
    local rc=$?
    if [[ -n "$mon" ]]; then kill "$mon" 2>/dev/null || true; fi
    mark queue "exit=$rc"
}
trap finish EXIT
if compgen -G "$R/NA-R2-free-*" >/dev/null; then mark free existing_run_review_required; exit 75; fi
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || exit 73
python -B - "$R" <<'PY'
from pathlib import Path
from check_r1 import check
import hashlib,json,sys,yaml
r=Path(sys.argv[1])
assert (r/'verified/complete').exists()
assert check(r,'all')==json.loads((r/'R1_summary.json').read_text())
assert (r/'verified/r1/tasks.tsv').read_bytes()==Path('reports/dev2/r1/tasks.tsv').read_bytes()
import csv
table={row['job']:row for row in csv.DictReader(Path('reports/dev2/r0/training.tsv').open(),delimiter='\t')}
for job in ['no_load_no_gripper','no_load_with_gripper']:
    c=r/'upstream/NeuralActuator/configs'/(job+'.yaml')
    assert hashlib.sha256(c.read_bytes()).hexdigest()==table[job]['sha256']
    cfg=yaml.safe_load(c.read_text())
    assert 'resume_from' not in cfg and cfg['batch_size']==16 and cfg['epochs']==100000
    assert cfg['curriculum_steps']==[128,192] and cfg['curriculum_epochs']==[2000,5000] and cfg['rollout_steps']==256

PY
python -B offline/metrics.py "$R" "$Q/recheck"
cmp "$Q/recheck/tasks.tsv" "$R/verified/r1/tasks.tsv"
mark free start
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu --format=csv,nounits -l 2 > "$Q/free-gpu.csv" &
mon=$!
if (cd "$NA_KIT" && bash run_wsl.sh train "$R" free) > "$Q/free.log" 2>&1; then
    mark free trained
else
    rc=$?; mark free "train_failure=$rc"; exit "$rc"
fi
runs=("$R"/NA-R2-free-*)
test "${#runs[@]}" = 1
job="${runs[0]}"
(cd "$job/code/NeuralActuator" && sha256sum -c "$job/produced.sha256") > "$Q/free-hashes.txt"
if python -B offline/eval_chain.py "$job" free > "$Q/free-eval.log" 2>&1; then
    mark free evaluated
else
    mark free evaluation_failed; exit 1
fi
mark R2-F complete
