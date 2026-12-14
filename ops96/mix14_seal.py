"""One-time read-only D54 F2 completion evidence. No change to the trainer or queue."""
from common import *
import shutil,psutil,stat,time,tempfile
from exit_watch import verify_artifacts,stable,details
from fill_runtime import procs,PIPE,roster
from wide_safety import control,clients,servers
HERE14=ROOT/'mix14'
PUB14=PUBLIC/'parallel/mix-20261214'
F2='F2-no_load_with_gripper-ejbilzih'
TARGET=69057
SID=68876
PEERS={'F1':68857,'U2':70067,'U1':166501,'S1':336007,'P3':373606}
RUN=ROOT/'runs'/F2

def inspect():
    assert sys.flags.optimize==0 and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    m=read(STATE/'jobs/F2.json')
    assert read(PUBLIC/'r2/F2/manifest.json')==m and m['run_id']==F2 and m['status']=='training'
    assert m['execution']=='MPS' and m['training_exit_code'] is None and not (RUN/'exit.json').exists()
    src=RUN/'code/NeuralActuator'
    j=read(PUBLIC/'r0/jobs.json')['F2']
    assert m['config_sha256']==sha(RUN/'original.yaml')==j['config_sha256']==sha(src/'configs/no_load_with_gripper.yaml')
    assert sha(src/'train_actuator_diffsim.py')==j['source_sha256'] and m['upstream_commit']==REV
    assert sha(src/'scripts/train_no_load_with_gripper.sh')==j['script_sha256']
    assert m['environment_sha256']==sha(RUN/'dependencies.txt') and m['dataset_sha256']==j['dataset_sha256']
    assert m['cohort']=='def9b7ff6652' and m['seed']==0 and m['batch']==16
    g=roster()
    assert g['daemon']==68783 and psutil.Process(SID).ppid()==g['daemon']
    assert psutil.Process(SID).name()=='nvidia-cuda-mps-server'
    p=psutil.Process(TARGET);owner=p.parent()
    assert p.ppid()==69056 and owner.ppid()==68910 and read(RUN/'live.json')['pid']==owner.pid
    assert abs(p.create_time()-1797012182.81)<.01 and abs(owner.create_time()-read(RUN/'live.json')['created'])<.01
    assert owner.cmdline()==['bash','scripts/train_no_load_with_gripper.sh','0']==m['argv'] and not p.children()
    assert p.cmdline()==['python','train_actuator_diffsim.py','--train_config','configs/no_load_with_gripper.yaml','--seed','0','--log_dir','outputs/logs_no_load_with_gripper','--model_out','outputs/no_load_with_gripper_params.pkl']
    assert Path(p.cwd())==src==ROOT/m['training_path'] and os.path.samefile(p.exe(),sys.executable)
    assert p.environ()['CUDA_MPS_PIPE_DIRECTORY']==g['pipe']==str(PIPE)
    assert len({os.readlink('/proc/'+str(k)+'/ns/pid') for k in [TARGET,SID,68783,os.getpid()]})==1
    os.environ['CUDA_MPS_PIPE_DIRECTORY']=str(PIPE)
    assert servers()=={SID} and clients(SID)=={68857,TARGET,70067} and control('get_server_status '+str(SID))=='ACTIVE'
    usage=procs()
    assert set(usage)==set(PEERS.values())|{TARGET,SID} and usage[TARGET]>0
    for code,pid in PEERS.items():
        peer=read(STATE/'jobs'/(code+'.json'))
        assert peer['status']=='training' and Path(psutil.Process(pid).cwd())==ROOT/peer['training_path']
    stamps=stable(m)
    assert time.time()-max(s[3] for s in stamps)/1e9>600
    return m,stamps,details((TARGET,),usage[TARGET]/2**20)

def seal():
    m,stamp,first=inspect()
    d=Path(tempfile.mkdtemp(prefix='F2-sealed-',dir=HERE14))
    check=verify_artifacts(m,d)
    assert check['cause']=='author_early_stop' and check['epoch']==16800 and check['events']==16801 and check['tests']==168
    out=ROOT/m['output_path'];folder,=(out/'logs_no_load_with_gripper').glob('run_*')
    hashes={}
    for f in [*out.glob('*.pkl'),*folder.glob('*.pkl'),*folder.glob('events.out.*'),*(RUN/v for v in ('live.json','original.yaml','launch.json','dependencies.txt')),STATE/'jobs/F2.json']:
        assert f.resolve()==f and f.is_file()
        digest=sha(f)
        if (d/f.name).exists():assert sha(d/f.name)==digest
        else:shutil.copyfile(f,d/f.name)
        assert sha(d/f.name)==digest==sha(f)
        hashes['event_stream' if f.name.startswith('events.out.') else f.name]=digest
    assert check['final_sha256']==check['log_copy_sha256'] and check['best_test_sha256']==hashes['best_test_params.pkl']
    assert hashes['no_load_with_gripper_params_last.pkl']==check['final_sha256']
    m2,stamp2,last=inspect()
    assert stamp==stamp2 and m==m2
    item=dict(at=now(),run_id=F2,actor=TARGET,mps_server=SID,peer_pids=PEERS,upstream=REV,
        done_at=datetime.fromtimestamp(stamp[0][3]/1e9,timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        early_stop=check,mirrors=hashes,raw_and_ema_finite=True,first=first,last=last,
        original_exit_available=False,formal_completion=False,signal_sent=False)
    write(d/'sealed.json',item)
    write(HERE14/'reference.json',dict(directory=d.name,sha256=sha(d/'sealed.json'),stamp=stamp))
    write(PUB14/'F2-sealed.json',item)
    print('sealed',check,sha(d/'sealed.json'))
if __name__=='__main__':seal()
