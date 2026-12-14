"""D54 transition receipt. Poll-free wait for a real W4 cohort and several finite train events."""
from common import *
from mix14_seal import HERE14,PUB14,PEERS,PIPE,SID,control,clients,servers,procs
from mix14_series import KEY,FB,OUT,DIR,JOB,GROUP
from signals96 import Changes,CLOSE,MOVED
from w1_lanes import snapshot,fp,package,g
from relay_policy import check_load_text
from history import events,window
import math,time,psutil
import w1_parent as review
def wait_for_record():
    ch=Changes()
    for p in (STATE/'jobs',FB.parent,DIR/'events',PUB14):ch.add(p,CLOSE|MOVED)
    prev=None
    while True:
        m=read(JOB);snap=read(FB);series=read(OUT);state=m['status']
        code=series['state']
        if state in ('failed','blocked_parent','blocked_diagnostic','evaluation_incomplete') or (DIR/'events'/(KEY+'.exit')).exists():
            raise RuntimeError('W4 owner exited, read the unmodified receipt')
        if code in ('worker_exit','peer_departed','W4_completed_training'):raise RuntimeError(code)
        if state=='training' and set(snap['tracks'])==GROUP and code in ('accumulating','complete'):
            if all(snap['tracks'].values()) and snap['tracks']['W4']['epoch']>=3:return snap
        if prev!=(state,code):
            print(now(),state,code,flush=True);prev=(state,code)
        assert psutil.pid_exists(340246)
        if any(wd<0 for wd,_,_ in ch.take()):raise RuntimeError('inotify overflow')

def cost_projection(live,items):
    work=left=0
    for k in JOBS:
        if k in ('P1','P2','W1','F2'):continue
        cfg=items[k]['settings'];start=live[k]['epoch']+1 if k in live else 0
        work+=sum(window(cfg,i) for i in range(start,cfg['epochs']))*cfg['batch_size']*cfg['sim_step_size']
        left+=cfg['epochs']-start
    references={r['phase']:int(r['substeps_hour']) for r in tsv(PUB14/'periods.tsv') if r['phase'] in ('six-P1','five-P2')}
    return dict(remaining_events=left,remaining_substeps=work,training_days={k:work/rate/24 for k,rate in references.items()},
        assumption='No restart of F2 or W1. All remaining budgets, prior five and six job rates, not forecasts of the new mixture. Excludes dependency gaps and final checks.')

def check(snap):
    m=read(JOB);assert m['status']=='training' and m['admission']==KEY and m['seed']==0 and m['batch']==12
    items=read(PUBLIC/'r0/jobs.json')
    parent=review.released('W4',items);p=ROOT/m['training_path']
    assert m['parent']=='W1' and m['parent_training_exit_code']==143 and parent['run_id']==m['parent_run_id']
    assert m['parent_checkpoint_sha256']==sha(p/items['W4']['settings']['resume_from'])==review.BEST
    assert m['parent_review_sha256']==sha(review.CERT)
    assert sha(STATE/'jobs/W1.json')==review.STATE_HASH and sha(review.RUN/'exit.json')==review.EXIT_HASH
    assert m['queue_sha256']==sha(Path(os.environ['W4_KIT'])/'server96/queue96.py')
    assert m['queue_revision']==git(Path(os.environ['W4_KIT']),'rev-parse','HEAD')
    assert m['execution']=='CUDA' and m['mjx']==m['mujoco']=='3.10.0'
    assert m['config_sha256']==sha(p/'configs/no_load_no_gripper_ft.yaml')==items['W4']['config_sha256']
    assert m['dataset_sha256']==items['W4']['dataset_sha256']
    assert sha(p/'train_actuator_diffsim.py')==items['W4']['source_sha256']
    source_ok(p)
    raw=ROOT/'runs'/m['run_id'];assert not (raw/'exit.json').exists()
    check_load_text((raw/'console.log').read_text(errors='replace'),'W4',items['W4']['settings'])
    ev=events(p/'outputs/logs_no_load_no_gripper_ft')
    assert all(math.isfinite(ev[i]['Loss/Train_Total']) for i in range(4))
    assert ev[3]['time']>ev[0]['time'] and 5000 not in ev
    evidence=PUBLIC/'parallel/backfill-20261212/workers'/KEY
    rec=read(evidence/'qualified.json');diag=read(evidence/'diagnostic.json');resources=read(evidence/'resources.json')
    assert rec['passed'] and rec['windows']==[128,192,256] and sha(evidence/'qualified.json')==m['qualification_sha256']
    assert rec['diag_sha256']==sha(DIR/'probes'/KEY/'shape/passed.json')
    assert diag['diagnostic_only'] and diag['parent_checkpoint_sha256']==review.BEST and diag['mjx']=='3.10.0'
    updates=diag['updates']
    assert [x['window'] for x in updates]==[128,128,192,192,256,256]
    assert all(x['backend']=='gpu' and x['grad_finite'] and x['batch']==12 and x['accepted'] and x['x64'] for x in updates)
    assert resources['exit_code']==0 and resources['peaks']['all']['min_free_mib']>=fp.RESERVE
    jobs,hw,used=snapshot()
    assert set(used)==GROUP and snap['pid']==340246 and set(snap['tracks'])==GROUP
    assert package('W2')['authorized_for']=='W2'
    b=fp.budget(jobs,hw,used,False)
    assert b['slots']==0
    os.environ['CUDA_MPS_PIPE_DIRECTORY']=str(PIPE)
    assert servers()=={SID} and clients(SID)=={68857,70067}
    assert control('get_server_status 68876')=='ACTIVE'
    pid,=set(procs())-set(PEERS.values())-{SID}
    proc=psutil.Process(pid);assert Path(proc.cwd())==p and proc.ppid()==read(raw/'live.json')['pid']
    assert 'libmujoco.so.3.10.0' in Path('/proc',str(pid),'maps').read_text()
    ids=dict(PEERS,W4=pid)
    for c,pid in ids.items():
        q=psutil.Process(pid)
        assert Path(q.cwd())==ROOT/jobs[c]['training_path'] and jobs[c]['run_id']==snap['tracks'][c]['run']
        assert bool(q.environ().get('CUDA_MPS_PIPE_DIRECTORY'))==(c in ('F1','U2'))
    for c,dep in [('P1','P2'),('P2','P3')]:
        x=jobs[c];successor=jobs[dep]
        assert x['status']=='complete' and x['training_exit_code']==x['evaluation_exit_code']==0 and x['training_verified']
        assert x['checkpoint_sha256']==successor['parent_checkpoint_sha256']==sha(ROOT/'runs'/x['run_id']/x['checkpoint_file'])
        for variant in ('raw','ema'):
            r=read(PUBLIC/'r2'/c/variant/'result.json')
            assert r['n_tasks']==5 and r['n_steps']==2094 and r['evaluation_exit_code']==0 and r['checkpoint_sha256']==x['checkpoint_sha256']
    receipt=dict(at=now(),feedback_at=snap['at'],git=m['queue_revision'],ticket=KEY,run_id=m['run_id'],source=REV,
        training_started=m['training_started'],parent_run_id=m['parent_run_id'],parent_checkpoint_sha256=m['parent_checkpoint_sha256'],
        preflight_windows=rec['windows'],accepted_gpu_updates=len(updates),preflight_gpu_peak_mib=resources['peaks']['all']['process_mib'],
        preflight_min_free_mib=resources['peaks']['all']['min_free_mib'],qualification_sha256=m['qualification_sha256'],
        first_four_train_losses=[ev[i]['Loss/Train_Total'] for i in range(4)],registered=ids,active_direct=4,active_mps=2,
        active_at_sample={k:dict(epoch=v['epoch'],window=v['horizon'],run_id=v['run']) for k,v in snap['tracks'].items()},
        full_cycle_observation=read(OUT)['state'],budget=b,W2='pending',confirmed_formal_pairs=['P1','P2'],
        sensitivity=cost_projection(snap['tracks'],items))
    write(PUB14/'W4-training.json',receipt)
    print(json.dumps(receipt),flush=True)
if __name__=='__main__':check(wait_for_record())
