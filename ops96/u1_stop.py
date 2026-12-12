"""D54 one-time operator action, for the identified old U1 process only."""
from common import *
from wide_safety import control,clients,servers
from fill_dispatch import pidfd
from measure import procs
import psutil,os,select,shutil,fcntl,pickle,numpy as np,re,signal,time
from s1_policy import SIX
old=SIX['U1'];pid=69726;server=68876
required={68857,69057,69726,70067}
peers={'W1':41479,'F1':68857,'F2':69057,'P1':159394,'U2':70067}
private=ROOT/'u1-recovery-20261212'
dest=PUBLIC/'parallel/u1-retry-20261212'
run=ROOT/'runs'/old;src=run/'code/NeuralActuator'
record=STATE/'jobs/U1.json'
before='9c258bcd9c7db673413b4097e9d3e0bb5f0fda1608a5815ae9eb567ee270bbfb'
def confirm(fd):
    assert not select.select([fd],[],[],0)[0]
    assert sha(record)==sha(PUBLIC/'r2/U1/manifest.json')==before
    m=read(record)
    assert m['status']=='training' and m['run_id']==old and m['training_exit_code'] is None
    assert m['config_sha256']==sha(src/'configs/lift_hold.yaml')==sha(run/'original.yaml')
    assert (ROOT/m['training_path'])==src and not (run/'exit.json').exists()
    pipe=ROOT/'wide-services/formal-1797012173/pipe'
    assert Path(os.environ['CUDA_MPS_PIPE_DIRECTORY'])==pipe
    assert int((pipe/'nvidia-cuda-mps-control.pid').read_text())==68783
    p=psutil.Process(pid)
    assert p.ppid()==69725 and abs(p.create_time()-1797012194.42)<.001 and Path(p.cwd())==src
    assert p.environ()['CUDA_MPS_PIPE_DIRECTORY']==str(pipe)
    assert p.cmdline()==['python','train_actuator_diffsim.py','--train_config','configs/lift_hold.yaml','--seed','0','--log_dir','outputs/logs_lift_hold','--model_out','outputs/lift_hold_params.pkl']
    assert psutil.Process(server).ppid()==68783 and psutil.Process(server).name()=='nvidia-cuda-mps-server'
    ns=os.readlink('/proc/self/ns/pid')
    assert all(os.readlink('/proc/'+str(x)+'/ns/pid')==ns for x in (pid,server,68783))
    assert servers()=={server} and clients(server)==required and control('get_server_status 68876')=='ACTIVE'
    row,=[x.split() for x in control('ps').splitlines() if x.split() and x.split()[0]==str(pid)]
    assert int(row[2])==server and row[4] in ns and row[5]=='python'
    assert set(procs())==set(peers.values())|{pid,server}
    for c,num in peers.items():
        j=read(STATE/'jobs'/(c+'.json'))
        assert j['status']=='training' and Path(psutil.Process(num).cwd())==ROOT/j['training_path']
    assert not (private/'termination-request.json').exists()
def save():
    source_ok(src)
    assert (PUBLIC/'r2/U1/progress.json').exists()
    text=(run/'console.log').read_text(errors='replace')
    ep=int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',text)[-1])
    assert ep>=6600 and int(re.findall(r'\|\s*(\d+)/100000\s+\[',text)[-1])>ep
    refs=[]
    frozen=private/'frozen-before-stop'
    frozen.mkdir(parents=True,exist_ok=True)
    for role in ('last','best_train','best_val','best_test'):
        a=src/'outputs'/('lift_hold_params_'+role+'.pkl')
        b,=(src/'outputs/logs_lift_hold').glob('run_*/'+role+'_params.pkl')
        digest=sha(a)
        assert sha(b)==digest
        clone=frozen/(digest+'.pkl')
        if not clone.exists():shutil.copyfile(a,clone)
        assert sha(clone)==digest==sha(a)==sha(b)
        ck=pickle.loads(clone.read_bytes())
        assert 'params' in ck and 'ema_params' in ck
        def finite(v):
            if hasattr(v,'items'):return all(finite(t) for t in v.values())
            if isinstance(v,(list,tuple)):return all(finite(t) for t in v)
            return bool(np.isfinite(np.asarray(v)).all())
        assert finite(ck)
        refs.append(dict(role=role,file=a.name,sha256=digest,raw_and_ema_finite=True,mirror_match=True))
    for name in ('original.yaml','dependencies.txt','launch.json'):
        if not (frozen/name).exists():shutil.copyfile(run/name,frozen/name)
        assert sha(frozen/name)==sha(run/name)
    if not (frozen/'manifest.json').exists():shutil.copyfile(record,frozen/'manifest.json')
    assert sha(frozen/'manifest.json')==before
    return dict(at=now(),run_id=old,periodic_epoch=ep,training_manifest_sha256=before,checkpoints=refs)
def stop():
    assert sys.flags.optimize==0
    fd=pidfd(pid)
    with (STATE/'successor-registration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        confirm(fd);saved=save();confirm(fd)
        for entry in psutil.Process(pid).open_files():assert not entry.path.endswith('.pkl')
        write(dest/'preserved.json',saved)
        print('verified and preserved',saved,flush=True)
        write(private/'termination-request.json',dict(at=now(),target=pid,server=server,run_id=old))
        result=control('terminate_client 68876 69726')
        write(private/'termination-response.json',dict(at=now(),response=result))
        print('MPS result',repr(result),flush=True)
        assert result=='0' or result=='CUDA_SUCCESS','No successful MPS acknowledgement. No signal permitted.'
        # Wait for the training process to see the CUDA sticky error. Only
        # after successful server-side termination may the same pidfd be used.
        host_signal=None
        if not select.select([fd],[],[],15)[0]:
            assert psutil.Process(pid).create_time()==1797012194.42 and Path(psutil.Process(pid).cwd())==src
            assert control('get_server_status 68876')=='ACTIVE' and required-{pid}<=clients(server)
            signal.pidfd_send_signal(fd,signal.SIGTERM);host_signal='SIGTERM after successful MPS acknowledgement'
            select.select([fd],[],[])
        alive=clients(server)
        assert alive==required-{pid} and control('get_server_status 68876')=='ACTIVE'
        assert set(peers.values())<=set(procs())
        outcome=dict(at=now(),run_id=old,reason='user requested stop after checkpoint verification',target=pid,server=server,
             mps_response=result,host_signal=host_signal,surviving_mps_clients=sorted(alive),unchanged_trainers=peers)
        write(dest/'mps-stop.json',outcome)
        print('target exited',outcome,flush=True)
if __name__=='__main__':stop()
