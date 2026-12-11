"""Paths and the original-only allowlist. Nothing here starts a motor or control run."""
import hashlib, json, os, sys, csv, subprocess as sp
from pathlib import Path
from datetime import datetime, timezone, timedelta

KIT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('NA_ROOT', KIT.parent)).resolve()
SRC = ROOT / 'upstream/NeuralActuator'
PUBLIC = ROOT / 'reports'
STATE = ROOT / 'state'
HERE = KIT / 'server96'
sys.path.insert(0, str(KIT/'offline'))
from inventory import REV, split, git, tab, blob
BASE = '2466c99312829ede189e8458c14509305a47cda8'
JOBS = {
 'W1':('weight_all','载荷首训','V'),
 'W2':('weight_all_ft1','载荷第一阶段微调','V'),
 'W3':('weight_all_ft2','载荷第二阶段微调','V'),
 'W4':('no_load_no_gripper_ft','固定夹爪空载微调','III'),
 'S1':('force_sensor','六向接触外力','IV'),
 'F1':('no_load_no_gripper','固定夹爪空载首训','III'),
 'F2':('no_load_with_gripper','活动夹爪空载','III'),
 'P1':('franka_lift_hold','Franka 举持首训','IX'),
 'P2':('franka_lift_hold_ft1','Franka 第一阶段微调','IX'),
 'P3':('franka_lift_hold_ft2','Franka 第二阶段微调','IX'),
 'O1':('so101_weight','SO-101 载荷','X'),
 'U1':('lift_hold','举持子集','载荷子集'),
 'U2':('pick_place','抓放子集','载荷子集'),
 'X1':('so101_extended','SO-101 扩展首训','扩展'),
 'X2':('so101_extended_ft','SO-101 扩展微调','扩展')}
PARENTS = dict(W2='W1',W3='W2',W4='W1',P2='P1',P3='P2',X2='X1')
def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hashobj(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def write(p,data):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name('.'+p.name+str(os.getpid()))
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))
def tsv(p):
    with Path(p).open(encoding='utf-8') as f: return list(csv.DictReader(f,delimiter='\t'))
def source_ok(src=SRC):
    assert git(src,'rev-parse','HEAD')==REV
    assert not git(src,'status','--porcelain','--untracked-files=no')
    assert git(KIT,'merge-base',BASE,'HEAD')==BASE
def env_info():
    return {k:v for k,v in sorted(os.environ.items()) if k in {'TZ','PATH','TMPDIR','MUJOCO_GL','PYOPENGL_PLATFORM','NA_ROOT','XDG_CACHE_HOME','MPLCONFIGDIR','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','XLA_FLAGS','XLA_PYTHON_CLIENT_PREALLOCATE','JAX_PLATFORMS','JAX_PLATFORM_NAME','JAX_COMPILATION_CACHE_DIR','PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','PYTHONUNBUFFERED'}}
