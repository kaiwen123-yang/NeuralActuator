#!/usr/bin/env bash
# Once the dedicated measurement service has returned successfully, start a different private service.
# No daemon is shared with the disposable measurements, and no author process is killed or resumed.
set -eu
root="${NA_ROOT:?set NA_ROOT to the D54 experiment directory}"
kit="${WIDE_KIT:?set WIDE_KIT to the immutable execution checkout}"
cd "$root"
source "$kit/server96/activate.sh"
export PYTHONPATH="$kit/ops96:$kit/server96" WIDE_KIT="$kit" NA_ROOT="$root"
python -B - <<'PY'
from signals96 import *
c=Changes();c.add(STATE,CLOSE|MOVED)
while not (STATE/'wide-isolated-bench-2.exit').exists():list(c.take())
assert (STATE/'wide-isolated-bench-2.exit').read_text().strip()=='0'
assert not (ROOT/'wide-services/real-shapes-isolated-2/pipe/nvidia-cuda-mps-control.pid').exists()
from wide_formal import evidence,validate_retry
d,_,_=evidence()
for code in ('F1','F2'):validate_retry(code)
print(now(),'independent group cleared',d['selected_width'],flush=True)
PY
test "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs)" = '41479'
base="$root/wide-services/formal-$(date +%s)"
umask 077
mkdir -p "$base"/{pipe,logs}
printf '%s\n' '{"purpose":"formal_only","disposable_clients_permitted":false}' > "$base/purpose.json"
export CUDA_MPS_PIPE_DIRECTORY="$base/pipe" CUDA_MPS_LOG_DIRECTORY="$base/logs"
printf '%s\n' "$base" > state/current-wide-production.txt
nvidia-cuda-mps-control -d
rc=0
python -B -u "$kit/ops96/wide_formal.py" || rc=$?
if [[ -f "$base/pipe/nvidia-cuda-mps-control.pid" ]];then
  python -B - <<'PY'
from wide_safety import *
s=servers()
if all(not clients(pid) for pid in s): print(control('quit'))
else: print('Clients remain, leaving project service running for inspection')
PY
fi
exit "$rc"
