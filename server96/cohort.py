"""D54 companion group. No change to the already-running W1 or the primary driver's job order."""
from common import *
from measure import procs,check_free
from parallel_measure import observe_new
import psutil,fcntl,traceback,time
PROFILES={'S1':(.28,'24-31'),'F1':(.14,'32-39'),'F2':(.135,'40-47')}
def mps(query):
    assert os.environ['CUDA_MPS_PIPE_DIRECTORY']==str(ROOT/'mps/pipe')
    assert os.environ['CUDA_MPS_LOG_DIRECTORY']==str(ROOT/'mps/logs')
    with (STATE/'private-mps-ui.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        return sp.check_output(['nvidia-cuda-mps-control'],input=query+'\n',text=True,stderr=sp.STDOUT).strip()
mps.serialized=True
def servers():
    reply=mps('get_server_list')
    assert all(x.isdigit() for x in reply.split()),reply
    return set(map(int,reply.split()))
def client_ids(pid):
    reply=mps('get_client_list '+str(pid))
    assert all(x.isdigit() for x in reply.split()),reply
    return set(map(int,reply.split()))
def confirm_resources(cohort):
    info=check_free()
    assert info['gpu']==cohort['gpu'] and info['cpu_max']=='2500000 100000'
    assert info['memory_max']>=120*2**30 and info['disk_free_gib']>45
    assert info['anon_mib']<70000
    assert servers()=={cohort['server']}
    allowed=set()
    for code in ['W1']+cohort['lanes']:
        f=STATE/'jobs'/(code+'.json')
        if f.is_file():
            m=read(f)
            if m.get('training_path'):allowed.add(ROOT/m['training_path'])
    for pid in set(procs())-{cohort['server']}:
        try:assert Path(psutil.Process(pid).cwd()) in allowed,('unrelated GPU process',pid)
        except psutil.NoSuchProcess:pass
    return info
def verify_lane(code):
    assert code in PROFILES and os.environ['NA96_LANE']==code
    name=os.environ['NA96_COHORT']
    assert name.isalnum()
    cohort=read(STATE/('group-'+name+'.json'))
    assert code in cohort['lanes'] and os.getppid()==cohort['coordinator_pid']
    assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']=='true'
    assert float(os.environ['XLA_CLIENT_MEM_FRACTION'])==PROFILES[code][0]
    assert os.environ['JAX_PLATFORMS']=='cuda' and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert git(KIT,'merge-base',cohort['commit'],'HEAD')==cohort['commit'] and cohort['qualified']
    assert not git(KIT,'diff',cohort['commit'],'--name-only','--','server96','offline')
    confirm_resources(cohort)
    return cohort
def observe_lane(cmd,cwd,dest):
    code=os.environ['NA96_LANE']
    c=verify_lane(code)
    m=read(STATE/'jobs'/(code+'.json'))
    assert cwd==ROOT/m['training_path']
    mode=m['status']
    env=os.environ.copy()
    if mode=='training':
        assert cmd==m['argv']==['bash','scripts/train_'+m['job']+'.sh','0']
    else:
        assert mode=='evaluating' and m['training_verified'] and m['training_exit_code']==0
        assert cmd[1]=='evaluate_actuator.py'
        env['XLA_CLIENT_MEM_FRACTION']='0.08'
    return observe_new(cmd,cwd,dest,env,[c['primary_pid']],mode)

def supervise(receipt):
    import secrets
    from qualify import verify
    with (STATE/'companions.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (STATE/'queue.exit').exists()
        assert not git(KIT,'status','--porcelain','--','server96','offline')
        obs=read(STATE/'observer-ready.json')
        assert str(HERE/'watch.py') in psutil.Process(obs['pid']).cmdline()
        latest=verify(receipt)
        assert latest['qualified'] and latest['lanes']==list(PROFILES)
        primary=read(STATE/'jobs/W1.json')
        assert primary['status']=='training' and primary['run_id']==latest['primary_run']
        assert not any((STATE/'jobs'/(k+'.json')).exists() for k in PROFILES)
        leader=latest['primary_pid']
        assert Path(psutil.Process(leader).cwd())==ROOT/primary['training_path']
        server,=servers()
        assert not client_ids(server) and set(procs())=={leader,server}
        name=secrets.token_hex(6)
        group=dict(latest,at=now(),server=server,coordinator_pid=os.getpid(),cohort=name,commit=git(KIT,'rev-parse','HEAD'))
        confirm_resources(group)
        write(STATE/('group-'+name+'.json'),group)
        archive=PUBLIC/'parallel'/name
        write(archive/'start.json',{k:v for k,v in group.items() if k not in ('server','primary_pid','coordinator_pid')})
        jobs={}
        errors={}
        try:
            for code,(fraction,affinity) in PROFILES.items():
                try:
                    env=dict(os.environ,NA96_LANE=code,NA96_COHORT=name,XLA_PYTHON_CLIENT_PREALLOCATE='true',
                         XLA_CLIENT_MEM_FRACTION=str(fraction),JAX_COMPILATION_CACHE_DIR=str(ROOT/'cache'/('formal-'+code)))
                    cmd=['taskset','-c',affinity,sys.executable,'-B',str(HERE/'cohort.py'),'--worker',code]
                    with (ROOT/'logs'/(name+'-'+code+'.log')).open('xb') as log:
                        jobs[code]=sp.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=sp.STDOUT)
                    print(now(),'Started',code,jobs[code].pid)
                except Exception as e:
                    errors[code]=type(e).__name__;traceback.print_exc()
        finally:
            # Reap workers at natural exit, including their own independent evaluation phase.
            codes={code:p.wait() for code,p in jobs.items()}
            write(archive/'workers.json',dict(at=now(),exit_codes=codes,launch_errors=errors))
            print(now(),codes)
            # Only the private daemon can be retired. No system service or other project is touched.
            if servers()=={server} and not client_ids(server):
                print(mps('quit'))
                write(archive/'drained.json',dict(at=now(),operation='private MPS closed after last client'))
            else:raise RuntimeError('MPS control owner or active clients changed')
        return int(bool(errors) or any(codes.values()))
if __name__=='__main__':
    if sys.argv[1]=='--worker':
        from queue96 import schedule
        sys.exit(schedule(only=sys.argv[2]))
    sys.exit(supervise(Path(sys.argv[1])))
