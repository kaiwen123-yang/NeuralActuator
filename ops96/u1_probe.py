"""Qualify U1 privately under the same six-slot budget, preserving the P1 supervisor."""
from common import *
from preflight import link_inputs
from audit import audit
from parallel_measure import observe_new
from measure import procs,check_free
from s1_checks import environment
from s1_policy import SIX
import fcntl,psutil,shutil,math
import fill_runtime as rt
import future_env as future
BASE=ROOT/'kits/fill-889d6cda102b'
HOME=ROOT/'u1-recovery-20261212'
PUB=PUBLIC/'parallel/u1-retry-20261212'
OLD=SIX['U1']
PRIOR='27671e9c42c1ec89389ec232e4f73806e255ac5f1e44e4eac21c5cc1f353e345'
EXISTING='889d6cda102bd1a5a8952eaeb1767e9be5e3ce0f'
Q=.094
LIMIT=math.ceil(97887*Q)+1024
PEERS={'F1':68857,'F2':69057,'P1':159394,'U2':70067,'W1':41479}
def verify_old():
    assert sha(STATE/'jobs/U1.json')==sha(PUBLIC/'r2/U1/manifest.json')==PRIOR
    m=read(STATE/'jobs/U1.json');r=ROOT/'runs'/OLD
    assert m['run_id']==OLD and m['training_exit_code']==read(r/'exit.json')['exit_code']==134
    assert not m['training_verified'] and not m['nan_abort'] and not m['resource_exhausted']
    assert 'CUDA_ERROR_MPS_CLIENT_TERMINATED' in (r/'console.log').read_text(errors='replace')
    assert read(PUB/'mps-stop.json')['mps_response']=='0'
    data=read(PUB/'preserved.json')
    assert len(data['checkpoints'])==4 and data['periodic_epoch']==6600
    for x in data['checkpoints']:
        p=ROOT/m['output_path']/x['file']
        assert sha(p)==x['sha256']==sha(HOME/'frozen-before-stop'/(x['sha256']+'.pkl'))
    assert m['config_sha256']==sha(r/'original.yaml')==sha(SRC/'configs/lift_hold.yaml')
    assert m['dataset_sha256']==read(PUBLIC/'r0/jobs.json')['U1']['dataset_sha256']
    assert m['seed']==0 and m['batch']==16 and m['max_epochs']==100000 and not m['parent']
    source_ok(r/'code/NeuralActuator')
    return m
def audit_globals(folder):
    assert sys.flags.optimize==0 and not git(KIT,'status','--porcelain')
    assert not any(k.startswith('CUDA_MPS_') for k in os.environ)
    freeze,_=environment()
    assert freeze==future.FREEZE.read_text() and sha(future.FREEZE)==future.DIGEST
    assert audit(folder)==read(PUBLIC/'r0/jobs.json') and sha(folder/'files.tsv')==read(STATE/'gate.json')['source']
def admission():
    tasks=rt.current()
    rt.roster()
    apps=procs()
    used={c:apps[i]/2**20 for c,i in PEERS.items()}
    hw=check_free()
    assert set(used)==set(PEERS) and set(procs())==set(PEERS.values())|{68876}
    for c,p in PEERS.items():
        assert tasks[c]['status']=='training' and Path(psutil.Process(p).cwd())==ROOT/tasks[c]['training_path']
    assert tasks['P1']['git']==EXISTING and tasks['P1']['run_id']=='P1-franka_lift_hold-2c1knoh5'
    assert psutil.Process(68876).ppid()==68783
    assert all(psutil.Process(PEERS[c]).environ().get('CUDA_MPS_PIPE_DIRECTORY')==str(rt.PIPE) for c in ('F1','F2','U2'))
    held={'F1':14330,'F2':13862,'W1':29526,'U2':9936,'P1':6900}
    cap={c:max(held[c],math.ceil(used[c])) for c in held}
    available=min(hw['total_mib']-1024-sum(cap.values()),hw['free_mib']-sum(cap[c]-used[c] for c in held))
    assert hw['total_mib']==97887 and available>=12000+LIMIT and hw['anon_mib']<55000 and hw['disk_free_gib']>55
    return dict(at=now(),held=cap,free_mib=hw['free_mib'],available_mib=available,fraction=Q,limit_mib=LIMIT,remaining_mib=available-LIMIT)
def main():
    d=HOME/'probe01';d.mkdir()
    verify_old()
    audit_globals(HOME/'audit-before')
    link_inputs(d)
    scope=STATE/'jobs/diagnostics/U1.json'
    with (STATE/'successor-registration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        snap=admission()
        write(PUB/'admission.json',dict(**snap,probe_commit=git(KIT,'rev-parse','HEAD')))
        print(snap,flush=True)
        roster=rt.ROSTER
        before=sha(roster);g=read(roster)
        assert before=='708f5fb8ef498d87076a5e1d15a9b51034a3cfe44ab0a56d2d49adad43aff6ba'
        assert 'diagnostics/U1' not in g['codes'] and not scope.exists()
        shutil.copyfile(roster,HOME/'original-roster.json')
        write(scope,dict(status='diagnostic',formal=False,code='U1',training_path=str(d.relative_to(ROOT)),git=git(KIT,'rev-parse','HEAD'),at=now()))
        # CWD lookup for the original MPS observer only. No MPS client is added.
        g['codes'].append('diagnostics/U1')
        write(roster,g)
        stamp=sha(roster)
        env=dict(os.environ,XLA_PYTHON_CLIENT_PREALLOCATE='true',XLA_CLIENT_MEM_FRACTION=str(Q),
                 NA96_EXPECTED_MJX='3.10.0',JAX_COMPILATION_CACHE_DIR=str(future.AREA/'u1-cache-01'))
        baseline=sorted(procs())
        try:
            res=observe_new([sys.executable,'-B',str(KIT/'ops96/slot_probe.py'),'U1'],d,d,env,baseline,'diagnostic')
        finally:
            assert not any(Path(psutil.Process(i).cwd())==d for i in procs())
            assert sha(roster)==stamp
            write(roster,read(HOME/'original-roster.json'))
            assert sha(roster)==before
        write(PUB/'resources.json',res)
        assert res['exit_code']==0 and res['solver_library']=='libmujoco.so.3.10.0'
        assert res['peaks']['all']['process_mib']<=LIMIT and res['peaks']['all']['min_free_mib']>=12000
        assert not (d/'sampler-errors.log').exists()
        passed=read(d/'passed.json')
        assert passed['job']=='lift_hold' and passed['diagnostic_only'] and passed['mujoco']==passed['mjx']=='3.10.0'
        assert passed['seed']==0 and passed['parent_checkpoint_sha256'] is None and passed['test_epoch']==5000
        assert [v['window'] for v in passed['updates']]==[128,128,256,256,320,320]
        assert all(v['batch']==16 and v['backend']=='gpu' and v['x64'] and v['grad_finite'] and v['finite'] and v['accepted'] and not v['total_notfinite'] and v['max_param_delta']>0 for v in passed['updates'])
        assert all(res['peaks'][str(w)]['process_mib']>0 for w in (128,256,320))
        audit_globals(HOME/'audit-after');verify_old()
        write(PUB/'diagnostic.json',passed)
        write(PUB/'qualified.json',dict(at=now(),passed=True,sha256=sha(d/'passed.json'),environment_sha256=future.DIGEST,
              returned_roster=before,probe_commit=git(KIT,'rev-parse','HEAD'),fraction=Q))
if __name__=='__main__':main()
