"""Read the real W2 worker and compute the same-gpu precompile comparison. No changes to dispatch."""
from common import *
import time,psutil,math
from fu_snapshot import BASE14,PUB14,frozen,checkcpu
from history import events
from w1_lanes import snapshot,fp,AREA,review
from wide_safety import control,clients,servers
from fill_runtime import PIPE,procs
from relay_policy import check_load_text,check_shapes
from copy import deepcopy
KEY='W2-e28e5e46e573'
def verify():
    checkcpu()
    jobs,hw,used=snapshot()
    prior=read(PUB14/'handover.json')
    assert prior['ordinary_resumed'] and prior['mps_ack']=='0'
    assert set(used)==set(prior['remaining'])|{'W2'}
    m=jobs['W2'];p=ROOT/m['training_path'];run=ROOT/'runs'/m['run_id']
    cfgs=read(PUBLIC/'r0/jobs.json');cfg=cfgs['W2']['settings']
    assert m['run_id']=='W2-weight_all_ft1-iulkxoo9' and m['admission']==KEY and m['status']=='training'
    assert m['execution']=='CUDA' and m['mjx']==m['mujoco']=='3.10.0' and m['seed']==0 and m['max_epochs']==30000 and m['batch']==16
    assert m['config_sha256']==sha(p/'configs/weight_all_ft1.yaml')==cfgs['W2']['config_sha256']
    assert m['dataset_sha256']==cfgs['W2']['dataset_sha256'] and sha(p/'train_actuator_diffsim.py')==cfgs['W2']['source_sha256']
    source_ok(p)
    parent=review.released('W2',cfgs)
    assert parent['training_exit_code']==m['parent_training_exit_code']==143 and m['parent']=='W1'
    assert sha(p/cfg['resume_from'])==m['parent_checkpoint_sha256']==review.BEST
    assert m['parent_run_id']==parent['run_id'] and sha(review.CERT)==m['parent_review_sha256']
    check_load_text((run/'console.log').read_text(errors='replace'),'W2',cfg)
    paths=PUBLIC/'parallel/backfill-20261212/workers'/KEY
    proof=read(paths/'qualified.json');probe=read(paths/'diagnostic.json');stats=read(paths/'resources.json')
    assert sha(paths/'qualified.json')==m['qualification_sha256'] and proof['passed'] and stats['exit_code']==0
    assert stats['peaks']['all']['min_free_mib']>=12000 and stats['peaks']['all']['process_mib']<=17408
    assert probe['parent_checkpoint_sha256']==review.BEST and probe['diagnostic_only']
    assert probe['windows']==[128,256,320] and [v['window'] for v in probe['updates']]==[128,128,256,256,320,320]
    assert all(v['accepted'] and v['grad_finite'] and v['finite'] and v['x64'] and v['backend']=='gpu' and v['batch']==16 and v['max_param_delta']>0 for v in probe['updates'])
    acc=PUBLIC/'parallel/accelerate-20261214'
    keys=read(acc/'delivery.json');assert len(keys['read_after_copy'][KEY])==3
    assert set(keys['read_after_copy'][KEY])==set(keys['attempts'][KEY]['entries'])
    base=read(acc/'W2-cache.json')['build']['records']
    cold={r['window']:r['compile_or_load_s'] for r in base}
    table=[]
    for q in probe['updates'][::2]:
        w=q['window'];assert q['xla_temp_bytes']==next(x['temp_bytes'] for x in base if x['window']==w)
        table.append(dict(horizon=w,build_seconds=cold[w],probe_compile_or_load_s=q['xla_compile_s'],
                       delta_s=cold[w]-q['xla_compile_s'],lower_s=q['lower_s'],process_mib=stats['peaks'][str(w)]['process_mib']))
    tab(PUB14/'W2-acceleration.tsv',table)
    pid,=set(procs())-set(prior['remaining'].values())-{68876}
    a=psutil.Process(pid)
    assert a.ppid()==read(run/'live.json')['pid'] and Path(a.cwd())==p and not a.environ().get('CUDA_MPS_PIPE_DIRECTORY')
    assert 'libmujoco.so.3.10.0' in Path('/proc',str(pid),'maps').read_text()
    ds=events(p/'outputs/logs_weight_all_ft1')
    epochs=sorted(i for i,v in ds.items() if 'time' in v)
    assert epochs==list(range(len(epochs))) and len(epochs)>=4
    assert all(math.isfinite(ds[k]['Loss/Train_Total']) for k in epochs)
    prior_rates=read(PUB14/'operator.json')
    peers=prior['remaining'];snap=read(PUBLIC/'parallel/mixing-20261212/feedback.json')
    clock={}
    for k,n in peers.items():
        assert Path(psutil.Process(n).cwd())==ROOT/jobs[k]['training_path']
        assert jobs[k]['status']=='training' and n in procs()
        clock[k]=dict(pid=n,epoch=snap['tracks'][k]['epoch'])
    os.environ['CUDA_MPS_PIPE_DIRECTORY']=str(PIPE)
    assert servers()=={68876} and clients(68876)=={70067} and control('get_server_status 68876')=='ACTIVE'
    assert read(STATE/'jobs/W3.json')['status']=='pending'
    child=check_shapes(cfgs,'W3')
    assert child['parent']=='W2' and child['resume_from']=='outputs/weight_all_ft1_params_best_test.pkl'
    # In-memory eligibility check only. No simulated receipts are installed or counted.
    budget=fp.budget(jobs,hw,used,False)
    sim=deepcopy(jobs);hardware=dict(hw);others=dict(used);hardware['free_mib']+=others.pop('W2')
    sim['W2'].update(status='complete',training_exit_code=0,evaluation_exit_code=0,training_verified=True,
                     selection_rule='best_test',checkpoint_sha256='simulation only')
    planned=fp.plan(sim,hardware,others,False,False,{'P1','P2','U1'},0,False,True,True)
    assert planned['action']=='W3'
    assert read(PUB14/'payload-archive.json')['active']=={'W2':m['run_id']}
    runinfo=dict(at=now(),platform='D54',run_id=m['run_id'],ticket=KEY,pid=pid,source=REV,
      started=m['training_started'],batch=m['batch'],seed=m['seed'],max_epochs=m['max_epochs'],solver=m['mjx'],
      qualification_sha256=sha(paths/'qualified.json'),probe_gpu_peak_mib=stats['peaks']['all']['process_mib'],
      probe_min_free_mib=stats['peaks']['all']['min_free_mib'],preflight_elapsed_s=stats['elapsed_s'],
      actual_cache_load_s=sum(v['probe_compile_or_load_s'] for v in table),cold_build_s=sum(cold.values()),
      compile_delta_s=sum(v['delta_s'] for v in table),windows=probe['windows'],gpu_diagnostic_updates=6,
      parent_run_id=m['parent_run_id'],resume_from=cfg['resume_from'],parent_sha256=m['parent_checkpoint_sha256'],parent_exit=143,
      training_events=len(epochs),last_epoch=epochs[-1],first_four_losses=[ds[i]['Loss/Train_Total'] for i in range(4)],
      formal_status=m['status'],other_live_jobs=clock,current_resources=budget,
      W3_requires='verified W2 best_test with successful original training and both evaluations',W3_entry=child,
      simulated_after_W2_at_current_occupancy=planned['action'],actual_W3_launched=False)
    write(PUB14/'W2-live.json',runinfo)
    print(m['run_id'],pid,len(epochs),runinfo['compile_delta_s'],budget,clock)
if __name__=='__main__':verify()
