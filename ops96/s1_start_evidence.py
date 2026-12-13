"""Check the new S1 after registration and fresh train events. No dispatch or training writes."""
from common import *
from history import events,window
from s1_policy import check_updates
import fill_runtime as rt
import psutil,math
from datetime import datetime
key='S1-8dc03a8e6760'
q=rt.AREA/'probes'/key
pub=PUBLIC/'parallel/w1-finish-20261213'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
m=rt.manifest('S1')
assert m['status']=='training' and m['run_id']!=rt.OLD_ID and m['restart_of']==rt.OLD_ID
assert m['initialization']=='fresh_original_seed' and m['seed']==0 and m['batch']==32 and m['max_epochs']==100000
assert not m['parent'] and not m['parent_checkpoint_sha256'] and m['mjx']==m['mujoco']=='3.10.0'
assert m['admission']==key and m['allocation_fraction']==.28
assert read(rt.AREA/'events'/(key+'.allocated'))['run_id']==m['run_id']
old=PUBLIC/'parallel/expansion-20261212/old-attempts/S1'/rt.OLD_ID/'manifest.json'
assert read(old)['training_exit_code']==1 and sha(old)==sha(STATE/'attempt-history/S1'/rt.OLD_ID/'manifest.json')
old_w1=rt.manifest('W1')
assert old_w1['training_exit_code']==143 and old_w1['training_verified'] is False
assert not (STATE/'backfill310.finished').exists()
pre=read(q/'shape/exit.json')
assert pre['exit_code']==0 and pre['solver_library']=='libmujoco.so.3.10.0'
data=read(q/'shape/passed.json')['updates']
check_updates(data)
assert sha(PUBLIC/'parallel/s1-20261212/gpu-updates.json')==m['gpu_update_receipt']
assert data==read(PUBLIC/'parallel/s1-20261212/gpu-updates.json')
src=ROOT/m['training_path'];source_ok(src)
assert sha(src/'configs/force_sensor.yaml')==m['config_sha256']
assert sha(ROOT/'runs'/m['run_id']/'dependencies.txt')==m['environment_sha256']
w=read(pub/'release.json')['other_gpu_clients_at_request']
ids=rt.procs()
for c,peer in w.items():
    assert peer in ids and Path(psutil.Process(peer).cwd())==ROOT/rt.manifest(c)['training_path']
pid,=[p for p in ids if Path(psutil.Process(p).cwd())==src]
proc=psutil.Process(pid)
assert 'libmujoco.so.3.10.0' in Path('/proc',str(pid),'maps').read_text()
assert 'train_actuator_diffsim.py' in proc.cmdline() and proc.environ().get('JAX_PLATFORMS')=='cuda'
assert not proc.environ().get('CUDA_MPS_PIPE_DIRECTORY')
rows=events(src/'outputs/logs_force_sensor')
e=[i for i,x in sorted(rows.items()) if 'time' in x]
assert e==list(range(len(e))) and len(e)>=3 and all(math.isfinite(rows[i]['Loss/Train_Total']) for i in e)
assert math.isfinite(rows[0]['Loss/Val_Total'])
assert abs(rows[0]['Loss/Train_Total']-data[0]['loss'])<=.001
assert not (ROOT/'runs'/m['run_id']/'exit.json').exists()
summary=[]
for h in (128,256,320):
    a,b=[row for row in data if row['window']==h]
    summary.append(dict(window=h,batch=32,xla_s=a['xla_compile_s'],lower_s=a['lower_s'],first_s=a['update_s'],second_s=b['update_s'],
        max_gpu_process_mib=pre['peaks'][str(h)]['process_mib'],gpu_min_free_mib=pre['peaks'][str(h)]['min_free_mib'],
        accepted=2,nonfinite_skipped=b['total_notfinite']))
rec=dict(at=now(),code='S1',run_id=m['run_id'],gpu_pid=pid,controller_pid=165546,other_training_pids=w,
         upstream_commit=REV,git=m['git'],controller_commit=m['controller_commit'],seed=0,batch_size=32,
         runtime_solver='3.10.0',original_yaml_sha256=m['config_sha256'],dataset_sha256=m['dataset_sha256'],
         environment_sha256=m['environment_sha256'],prior_id=m['restart_of'],old_manifest_sha256=sha(old),fresh_initialization=True,
         training_started=m['training_started'],events=len(e),last_epoch=e[-1],first_loss=rows[0]['Loss/Train_Total'],
         first_val=rows[0]['Loss/Val_Total'],last_loss=rows[e[-1]]['Loss/Train_Total'],current_horizon=window(read(PUBLIC/'r0/jobs.json')['S1']['settings'],e[-1]),
         gpu_diagnostic_only=summary,first_train_event_at=datetime.fromtimestamp(rows[0]['time'],timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
         verified_train_events_finite=True,training_completed=False,formal_gradient_count_available=False,admission_key=key)
print(json.dumps(rec))
if sys.argv[1:]==['publish']:
    assert not (pub/'s1-start.json').exists()
    write(pub/'s1-start.json',rec)
    tab(pub/'s1-qualification.tsv',summary)
