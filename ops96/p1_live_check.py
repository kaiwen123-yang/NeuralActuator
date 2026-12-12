"""Read live D54 GPU identities and the new P1 TensorBoard history. No state changes."""
from common import *
import psutil,math,re
import fill_runtime as rt
from fill_dispatch import verify_mps,OWNERS
from history import events
from measure import procs,check_free
import future_env as fv,p1_retry as p1
def snapshot():
    fv.ownership()
    job=rt.manifest('P1')
    assert job['status']=='training' and job['restart_of']==p1.OLD and job['run_id']!=p1.OLD
    assert job['upstream_commit']==REV and job['git']==rt.REVISION and job['initialization']=='fresh_original_seed'
    assert job['seed']==2 and job['batch']==16 and job['max_epochs']==9000 and job['parent_checkpoint_sha256'] is None
    prior=read(p1.ARCHIVE/'manifest.json')
    assert sha(p1.ARCHIVE/'manifest.json')==sha(p1.HISTORY/'manifest.json')==p1.PRIOR
    assert prior['config_sha256']==job['config_sha256'] and prior['dataset_sha256']==job['dataset_sha256']
    assert sha(ROOT/'runs'/p1.OLD/'console.log')==read(PUBLIC/'parallel/status-20261212-pm/P1-incident.json')['log_sha256']
    for row in tsv(PUBLIC/'parallel/status-20261212-pm/P1-checkpoints.tsv'):
        assert sha(ROOT/prior['output_path']/('franka_lift_hold_params_'+row['role']+'.pkl'))==row['sha256']
    run=ROOT/'runs'/job['run_id'];folder=ROOT/job['training_path']
    source_ok(folder)
    assert sha(folder/'configs/franka_lift_hold.yaml')==sha(run/'original.yaml')==job['config_sha256']
    assert sha(run/'dependencies.txt')==job['environment_sha256']==fv.DIGEST
    log=(run/'console.log').read_text(errors='replace')
    assert 'Random seed: 2' in log and 'Loading pretrained params' not in log and 'Successfully loaded checkpoint' not in log
    cmds=read(run/'launch.json'); assert cmds['cmd']==job['argv']==['bash','scripts/train_franka_lift_hold.sh','0']
    assert cmds['env']['JAX_PLATFORMS']=='cuda' and cmds['env']['NA96_EXPECTED_MJX']=='3.10.0'
    pid,=[i for i in procs() if Path(psutil.Process(i).cwd())==folder]
    child=psutil.Process(pid)
    assert child.ppid()==read(run/'live.json')['pid'] and child.cmdline()[1]=='train_actuator_diffsim_franka.py'
    assert 'libmujoco.so.3.10.0' in Path('/proc',str(pid),'maps').read_text()
    assert all(k not in child.environ() for k in ['CUDA_MPS_PIPE_DIRECTORY','CUDA_MPS_LOG_DIRECTORY'])
    current=rt.current()
    measured=rt.identify(current)
    assert set(measured)==set(OWNERS)|{'P1'}
    for c,num in OWNERS.items():
        assert Path(psutil.Process(num).cwd())==ROOT/current[c]['training_path'] and 'libmujoco.so.3.17.0' in Path('/proc',str(num),'maps').read_text()
    rt_check=rt.observe_plan({'P1'})
    assert rt_check['slots']==0 and rt_check['action'] is None
    ds=events(folder/'outputs/logs_franka_lift_hold')
    epochs=sorted(e for e,v in ds.items() if 'Loss/Train_Total' in v)
    assert epochs==list(range(len(epochs)))
    assert all(math.isfinite(ds[e]['Loss/Train_Total']) for e in epochs)
    vals=sorted(e for e in ds if 'Loss/Val_Total' in ds[e])
    assert all(math.isfinite(ds[e]['Loss/Val_Total']) for e in vals)
    steps=re.findall(r'\|\s*(\d+)/9000\s+\[',log)
    m=dict(at=now(),run_id=job['run_id'],parent_pid=child.ppid(),trainer_pid=pid,original_processes_unchanged=OWNERS,
        existing_mps=verify_mps(),gpu_mib=measured,admission=rt_check,library='libmujoco.so.3.10.0',seed=job['seed'],
        config_sha256=job['config_sha256'],dataset_sha256=job['dataset_sha256'],environment_sha256=job['environment_sha256'],
        ledger_events=len(epochs),last_epoch=epochs[-1] if epochs else None,console_count=int(steps[-1]) if steps else None,
        train_loss=ds[epochs[-1]]['Loss/Train_Total'] if epochs else None,validation_epochs=vals,
        last_val=ds[vals[-1]]['Loss/Val_Total'] if vals else None,
        fatal=log.count('FATAL ERROR'),warnings=log.count('[WARN] NaN'),observed_exit=(run/'exit.json').exists(),
        snapshots_of_failed_run_verified=4,upstream_clean=True,disposable_probe=False)
    print(json.dumps(m,ensure_ascii=False))
    return m
if __name__=='__main__':
    info=snapshot()
    if '--record' in sys.argv:
        assert info['ledger_events']>=3 and info['validation_epochs'] and not info['fatal'] and not info['warnings'] and not info['observed_exit']
        f=p1.PUB/('live-'+str(info['last_epoch'])+'.json')
        assert not f.exists()
        write(f,info)
