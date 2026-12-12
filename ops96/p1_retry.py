"""Admit exactly one fresh Franka attempt while retaining the failed run."""
from common import *
from s1_policy import SIX
from relay_policy import require
import future_env as future
import shutil
OLD=SIX['P1']
PRIOR='13347470be7afab4e7f2116c8798a4ca09b3e8f526e577d27eeee7f5b39baaa2'
HISTORY=STATE/'attempt-history/P1'/OLD
ARCHIVE=PUBLIC/'parallel/expansion-20261212/old-attempts/P1'/OLD
PUB=PUBLIC/'parallel/p1-retry-20261212'
def previous():
    r=ROOT/'runs'/OLD
    incident=read(PUBLIC/'parallel/status-20261212-pm/P1-incident.json')
    p=STATE/'jobs/P1.json'
    require(sha(p)==sha(PUBLIC/'r2/P1/manifest.json')==PRIOR==incident['training_manifest_sha256'],'P1 receipt changed')
    m=read(p);item=read(PUBLIC/'r0/jobs.json')['P1'];cfg=item['settings']
    require(m['run_id']==OLD and m['status']=='failed' and m['nan_abort'] and not m['training_verified'],'not the failed P1')
    require(m['training_exit_code']==read(r/'exit.json')['exit_code']==1 and sha(r/'console.log')==incident['log_sha256'],'P1 incident')
    require(m['config_sha256']==item['config_sha256']==sha(r/'original.yaml') and m['dataset_sha256']==item['dataset_sha256'],'P1 inputs')
    require(not item['parent'] and not cfg.get('resume_from') and item['seed']==2 and cfg['epochs']==9000 and cfg['batch_size']==16 and cfg['rollout_steps']==128,'P1 settings')
    require(sha(r/'dependencies.txt')==future.ORIGINAL and m['environment_sha256']==future.ORIGINAL,'old environment')
    require(sha(future.FREEZE)==future.DIGEST,'private environment')
    source_ok(r/'code/NeuralActuator')
    table=PUBLIC/'parallel/status-20261212-pm/P1-checkpoints.tsv'
    require(sha(table)=='5ed8ae232ec6da4660338af916275ff72524552085a6c23fb514570de5867771','old hashes changed')
    rows=tsv(table)
    require({row['role'] for row in rows}=={'best_train','best_val','best_test','last'},'missing prior evidence')
    for row in rows:
        role=row['role'];folder=ROOT/m['output_path']
        mirror,=(folder/'logs_franka_lift_hold').glob('run_*/'+role+'_params.pkl')
        require(sha(mirror)==sha(folder/('franka_lift_hold_params_'+role+'.pkl'))==row['sha256'],'P1 checkpoint changed')
    require(not HISTORY.exists() and not ARCHIVE.exists() and list((ROOT/'runs').glob('P1-*'))==[r],'P1 duplicate')
    return m
def archive(ticket):
    require(sha(STATE/'jobs/P1.json')==sha(PUBLIC/'r2/P1/manifest.json')==PRIOR,'P1 receipt changed')
    require(not ARCHIVE.exists(),'archive exists')
    HISTORY.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(STATE/'jobs/P1.json',HISTORY/'manifest.json')
    require(sha(HISTORY/'manifest.json')==PRIOR,'archive receipt')
    write(HISTORY/'reason.json',dict(at=now(),ticket=ticket,reason='authorized single retry from original seed 2',git=future.revision()))
    ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
    (PUBLIC/'r2/P1').rename(ARCHIVE)
    require(sha(ARCHIVE/'manifest.json')==PRIOR,'prior report')
    write(PUB/'archive.json',dict(at=now(),ticket=ticket,run_id=OLD,original_manifest_sha256=PRIOR,original_run_retained=True))
