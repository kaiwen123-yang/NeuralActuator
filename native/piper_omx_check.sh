#!/usr/bin/env bash
# Offline calculation on pinned OMX inputs only. Pass an unused absolute output directory.
[[ $# == 1 && $1 = /* && ! -e $1 ]] || { echo "Need a new absolute output directory"; exit 2; }
unset PYTHONOPTIMIZE
set -eu
umask 077
cd "$HOME/research/NeuralActuator"; source native/activate.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda
r=$(cat "$NA_RUNS_DIR/records/current-r1")
cd "$r/upstream/NeuralActuator"
test "$(git rev-parse HEAD)" = "3926da3d8631fbe7d7f42ac6f6d116608a001d03"
git diff --quiet HEAD -- .
(cd "$NA_RUNS_DIR/weights" && sha256sum -c "$NA_ROOT/weights.sha256")
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
python -B - "$r" "$1" <<'PY'
import csv,os,json,subprocess,sys,hashlib,numpy as np
from pathlib import Path
root=Path(os.environ['NA_ROOT'])
r=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
ref=r/'review/direct-cpu-eo1299cc'
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rows=[]
for row in csv.DictReader((root/'reports/dev2/review-20261210/direct/sources.tsv').open(),delimiter='\t'):
 key=row['task']
 if key not in ('pick_place_no_force','go_up_stay_200g','force_x_plus'):continue
 cfg=Path('configs',row['group']+'.yaml');ck=Path('checkpoints',row['checkpoint'])
 assert digest(cfg)==row['config_sha256'] and digest(ck)==row['sha256']
 assert subprocess.check_output(['git','hash-object',row['source']],text=True).strip()==row['git_blob']
 old=ref/(key+'.npz');assert digest(old)==row['output_sha256']
 dst=out/(key+'.npz')
 cmd=[sys.executable,'-B','infer_actuator.py','--robot','omx','--checkpoint',str(ck),'--config',str(cfg),'--csv',row['source'],'--force_only','--out',str(dst)]
 p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (out/(key+'.log')).write_text(p.stdout);print(key,p.returncode,p.stdout[-950:],flush=True);p.check_returncode()
 assert 'gpu,' in p.stdout or 'cuda,' in p.stdout
 with np.load(old,allow_pickle=False) as a,np.load(dst,allow_pickle=False) as b:
  assert set(a.files)==set(b.files)=={'gt_q','tau','force_pred','force_gt','gate','cond'}
  err={}
  for k in b.files:
   assert a[k].shape==b[k].shape and np.isfinite(b[k]).all()
   err[k]=float(np.max(np.abs(a[k]-b[k])))
  rows.append(dict(task=key,frames=len(b['gate']),cpu_gpu_abs_max=err,gate_flip_count=int(np.sum((a['gate']>.5)!=(b['gate']>.5))),timing=[x.strip() for x in p.stdout.splitlines() if 'steps timed' in x],checkpoint=ck.name,source=row['git_blob']))
  print(rows[-1],flush=True)
assert len(rows)==3
(out/'gpu_public.json').write_text(json.dumps(rows,indent=2)+'\n')
PY
