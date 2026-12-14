"""One-off D54 handoff for the diagnosed F1 and U1 attempts. No generic process controls."""
from fu_snapshot import *
from wide_safety import control,clients,servers
from fill_runtime import PIPE,procs
from fill_dispatch import pidfd
from w1_lanes import package,snapshot,pick,fp,AREA,GATE,review,g,rt
from copy import deepcopy
import os,select,signal,time,contextlib
ONLY={'F1':(68857,68856,68793,1797012175.87),'U1':(166501,166500,166388,1797066625.26)}
PEERS={k:v for k,v in LIVE.items() if k not in ONLY}
GENERAL=165546
def service():
    assert int((PIPE/'nvidia-cuda-mps-control.pid').read_text())==68783
    assert psutil.Process(68876).ppid()==68783 and psutil.Process(68876).name()=='nvidia-cuda-mps-server'
    assert os.readlink('/proc/self/ns/pid')==os.readlink('/proc/68857/ns/pid')==os.readlink('/proc/68876/ns/pid')==os.readlink('/proc/68783/ns/pid')
    assert servers()=={68876} and clients(68876)=={68857,70067} and control('get_server_status 68876')=='ACTIVE'
    row,=[x.split() for x in control('ps').splitlines() if x.split() and x.split()[0]=='68857']
    assert row[2]=='68876' and row[4] in os.readlink('/proc/self/ns/pid') and row[5]=='python'
def peer_check():
    for c,pid in PEERS.items():
        m=read(STATE/'jobs'/(c+'.json'))
        assert m['status']=='training' and pid in procs()
        assert Path(psutil.Process(pid).cwd())==ROOT/m['training_path'] and not (ROOT/'runs'/m['run_id']/'exit.json').exists()
def identity(c):
    pid,owner,worker,birth=ONLY[c]
    m=read(STATE/'jobs'/(c+'.json'));r=ROOT/'runs'/CASES[c]
    assert m==read(PUBLIC/'r2'/c/'manifest.json') and m['run_id']==CASES[c] and m['status']=='training'
    assert m['training_exit_code'] is None and not (r/'exit.json').exists() and LIVE[c]==pid
    p=psutil.Process(pid);o=p.parent();src=r/'code/NeuralActuator';job=m['job']
    assert p.ppid()==owner and o.ppid()==worker and abs(p.create_time()-birth)<.01 and not p.children()
    assert p.environ().get('CUDA_MPS_PIPE_DIRECTORY')==(str(PIPE) if c=='F1' else None)
    assert m['execution']==('MPS' if c=='F1' else 'CUDA')
    assert o.pid==read(r/'live.json')['pid'] and abs(o.create_time()-read(r/'live.json')['created'])<.01
    assert Path(o.cwd())==src==Path(p.cwd())==ROOT/m['training_path'] and p.pid in procs()
    assert o.cmdline()==['bash','scripts/train_'+job+'.sh','0']==m['argv']
    assert p.cmdline()==['python','train_actuator_diffsim.py','--train_config','configs/'+job+'.yaml','--seed','0',
                        '--log_dir','outputs/logs_'+job,'--model_out','outputs/'+job+'_params.pkl']
    assert not [f.path for f in p.open_files() if f.path.endswith('.pkl')]
    d,s=frozen(c)
    for role,doc in s['hashes'].items():
        assert sha(d/(role+'.pkl'))==doc['sha256']==sha(src/'outputs'/(job+'_params_'+role+'.pkl'))
    assert sha(r/'original.yaml')==s['config_sha256'] and m['dataset_sha256']==s['dataset_sha256']
    tx=(r/'console.log').read_text(errors='ignore')
    assert 'EARLY STOPPING: Target reached!' not in tx and not tx.rstrip().endswith('Done.')
    ep=int(re.findall(r'\|\s*(\d+)/100000\s+\[',tx)[-1])
    assert s['last_epoch']<ep<s['last_epoch']+100
    return ep
def plan():
    checkcpu()
    os.environ['CUDA_MPS_PIPE_DIRECTORY']=str(PIPE)
    service();peer_check()
    assert not (BASE14/'action.request').exists() and not g.outstanding(AREA)
    assert read(PUBLIC/'parallel/accelerate-20261214/delivery.json')['available']==['O1','W2','X1']
    assert package('W2')['checkpoint_sha256']==review.BEST
    assert not list((AREA/'tickets').glob('W2-*.json'))
    general=psutil.Process(GENERAL)
    assert general.cmdline()==['python','-B','-u',str(ROOT/'kits/fill-2e96da14a0a1/ops96/u1_dispatch.py'),'wait']
    assert general.ppid()==165544 and abs(general.create_time()-1797066467.41)<.01
    assert GENERAL not in procs() and 'select' in Path('/proc/165546/wchan').read_text()
    b=read(g.PUB/'feedback.json')
    assert b['pid']==340246 and b['armed'] and b['mode']=='watch' and b['candidate'] is None
    assert str(GATE) in {f.path for f in psutil.Process(340246).open_files()}
    assert set(procs())==set(LIVE.values())|{68876}
    ms,hw,used=snapshot()
    assert set(used)==set(LIVE) and not pick(ms,hw,used) and hw['disk_free_gib']>80 and hw['anon_mib']<49000
    epochs={};evidence={}
    for c in CASES:
        epochs[c]=identity(c);_,s=frozen(c)
        assert all(float(r['Test/Max_deg'])>100 for r in tsv(PUBLIC/'r2'/c/'tests.tsv')[-3:])
        evidence[c]={}
        for ver in ('3.10.0','3.17.0'):
            scores=[]
            for role in ('best_test','last'):
                base=PUB14/(c+'-'+role+'-raw-'+ver)
                v=read(base/'check.json')
                assert v['complete'] and v['diagnostic_only'] and v['exit']==0 and v['run_id']==CASES[c]
                assert v['checkpoint_sha256']==s['hashes'][role]['sha256'] and sha(base/'tasks.tsv')==v['tasks_sha256']
                scores.append(v['max_deg'])
            assert scores[0]<2 and scores[1]>100
            evidence[c][ver]=scores
    budgets={}
    for sub in (('F1',),('U1',),('F1','U1')):
        tasks,h,u=deepcopy(ms),dict(hw),dict(used)
        for c in sub:
            tasks[c].update(status='failed',training_exit_code=143)
            h['free_mib']+=u.pop(c)
        s=fp.budget(tasks,h,u,False)
        selected=pick(tasks,h,u)
        assert (selected is not None)==(len(sub)==2)
        if selected:assert selected['action']=='W2' and selected['fraction']==.16
        budgets['+'.join(sub)]=s['available_mib']-fp.RESERVE
    return dict(at=now(),target_pids={c:v[0] for c,v in ONLY.items()},before=epochs,unchanged=PEERS,
       evidence=evidence,simulated_allocatable_mib=budgets,parent_sha256=review.BEST,cost=17408,
       trigger='one-time operator prioritization after severe repeated divergence',not_early_stop=True,
       resumable=False,formal_completion=False,unchanged_snapshots={k:sha(PUB14/(k+'-snapshot.json')) for k in CASES})
@contextlib.contextmanager
def priority_window(fd):
    # Only the CPU issuer of ordinary tickets is held briefly. Children, queue owner and W2 gate stay running.
    # Separate process resumes the same pidfd if this operator exits or disconnects.
    reader,writer=os.pipe()
    child=os.fork()
    if child==0:
        os.close(writer)
        try:
            select.select([reader],[],[],45)
            signal.pidfd_send_signal(fd,signal.SIGCONT)
        finally:os._exit(0)
    os.close(reader)
    try:
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        deadline=time.monotonic()+2
        while psutil.Process(GENERAL).status()!=psutil.STATUS_STOPPED:
            assert time.monotonic()<deadline
            time.sleep(.02)
        yield
    finally:
        signal.pidfd_send_signal(fd,signal.SIGCONT)
        os.close(writer);os.waitpid(child,0)
def perform():
    checkcpu()
    with (BASE14/'action.lock').open('a') as lock,contextlib.ExitStack() as stack:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fds={}
        for name,p in [('ordinary',GENERAL),('F1',68857),('U1',166501)]:
            fd=pidfd(p);fds[name]=fd;stack.callback(os.close,fd)
        record=plan()
        assert not select.select(list(fds.values()),[],[],0)[0]
        assert not list((AREA/'tickets').glob('W2-*.json'))
        before=PIPE.parent/'logs/server.log';offset=before.stat().st_size
        write(PUB14/'operator.json',record)
        with priority_window(fds['ordinary']):
            assert not g.outstanding(AREA)
            service();peer_check();identity('U1');identity('F1')
            assert not select.select(list(fds.values()),[],[],0)[0]
            with (BASE14/'action.request').open('x') as f:print(now(),CASES,file=f)
            ans=control('terminate_client 68876 68857')
            write(BASE14/'response.json',dict(at=now(),response=ans))
            assert ans in ('0','CUDA_SUCCESS')
            log=before.read_bytes()[offset:].decode(errors='replace')
            assert 'client {PID: 68857, Context ID:' in log and 'Client termination succeeded.' in log
            assert 'fatal' not in log.lower() and control('get_server_status 68876')=='ACTIVE' and 70067 in clients(68876)
            fsignal=None
            if not select.select([fds['F1']],[],[],6)[0]:
                p=psutil.Process(68857)
                assert abs(p.create_time()-ONLY['F1'][3])<.01 and Path(p.cwd())==ROOT/'runs'/CASES['F1']/'code/NeuralActuator'
                signal.pidfd_send_signal(fds['F1'],signal.SIGTERM);fsignal='SIGTERM after confirmed MPS release'
                assert select.select([fds['F1']],[],[],6)[0]
            assert clients(68876)=={70067} and servers()=={68876}
            peer_check();identity('U1')
            assert not select.select([fds['U1']],[],[],0)[0]
            signal.pidfd_send_signal(fds['U1'],signal.SIGTERM)
            assert select.select([fds['U1']],[],[],8)[0]
            deadline=time.monotonic()+12
            while not list((AREA/'tickets').glob('W2-*.json')) and time.monotonic()<deadline:time.sleep(.1)
        peer_check()
        assert psutil.Process(GENERAL).status()!=psutil.STATUS_STOPPED
        summary=dict(at=now(),mps_ack=ans,F1_host_signal=fsignal,U1_host_signal='SIGTERM',ordinary_resumed=True,
            surviving_mps=sorted(clients(68876)),remaining=PEERS,formal_completion=False)
        for c in CASES:
            m=read(STATE/'jobs'/(c+'.json'));r=ROOT/'runs'/m['run_id']
            assert m['run_id']==CASES[c] and m['training_exit_code']==read(r/'exit.json')['exit_code']!=0
            assert not m['training_verified'] and m['status']=='failed'
            summary[c]=dict(run=m['run_id'],training_exit_code=m['training_exit_code'],sha256_exit=sha(r/'exit.json'),
              manifest_sha256=sha(STATE/'jobs'/(c+'.json')),stop_basis='operator interrupted after confirmed regression',not_author_early_stop=True)
        summary['W2_ticket']=[p.stem for p in (AREA/'tickets').glob('W2-*.json')]
        write(PUB14/'handover.json',summary);print(summary,flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['check']:print(plan())
    elif sys.argv[1:]==['F1-U1-priority-W2']:perform()
    else:raise SystemExit(2)
