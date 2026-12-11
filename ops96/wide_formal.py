"""Launch the authorized fresh formal attempts. The frozen original author trees and the live W1 are not modified."""
from pathlib import Path
import os,sys,fcntl,time,traceback,hashlib,shutil,threading,concurrent.futures as cf
ROOT0=Path(os.environ['NA_ROOT'])
KIT0=Path(os.environ.get('WIDE_KIT',ROOT0/'project')).resolve()
sys.path.insert(0,str(KIT0/'server96'))
from common import *
from history import events
from measure import procs,check_free
from parallel_measure import observe_new
from wide_plan import groupmeta,PUB
from wide_registry import OWNER
from wide_safety import servers,clients,control
from qualify import check_case
import psutil
ALL=('F1','F2','P1','U1','U2')
PROC_CPUS={'F1':'32-39','F2':'40-47','P1':'24-27','U1':'28-31','U2':'48-51'}
OLD={'F1':'F1-no_load_no_gripper-oy5x3wx8','F2':'F2-no_load_with_gripper-zw1rcl6c'}
NEVER=('weight_all','force_sensor','motor_condition')
def evidence():
    decision=read(PUB/'isolated-replay/decision.json')
    setup=decision['setup'];assert set(setup['codes'])==set(ALL)
    assert decision['selected_width'] in (4,5,6) and not decision['formal_admission']
    assert sha(ROOT/'wide'/decision['group']/'rounds.json')==decision['run_sha256']
    mem={}
    for c in ('P1','U1','U2'):
        q=groupmeta(c,ROOT/'wide'/setup['profiles'][c]);mem[c]=q['peak_mib'];assert q['fraction']==setup['allocation'][c]
    for c in ('F1','F2'):
        q,rows=check_case(ROOT/'parallel'/setup['profiles'][c],c)
        assert q['exit_code']==0
        mem[c]=max(r['process_mib'] for r in rows)
    old=read(STATE/'weight_all.diagnostic.json')['peaks']['all']['process_mib']
    assert 97887-old-sum(mem.values())-1024>=9500
    s=read(STATE/'jobs/S1.json')
    assert s['status']=='failed' and s['training_exit_code']==1
    return decision,mem,old
def validate_retry(c):
    m=read(STATE/'jobs'/(c+'.json'))
    original=OLD[c]
    assert m['run_id']==original and m['status']=='failed' and m['training_exit_code']==134 and m['training_verified'] is False
    inc=read(PUB/(c+'-incident.json'));assert inc['run_id']==original and inc['train_exit']==134
    assert sha(ROOT/'runs'/original/'original.yaml')==m['config_sha256']
    for r in inc['checkpoints']:
        assert sha(ROOT/m['output_path']/r['file'])==r['sha256']
        assert sha(ROOT/'incident-20261212-mps'/c/(r['sha256']+'.pkl'))==r['sha256']
    assert read(ROOT/'runs'/original/'exit.json')['exit_code']==134
    return m
def free_slot(c,ident):
    if c in OLD:
        m=validate_retry(c)
        target=PUB/'old-attempts'/c/m['run_id']
        assert not target.exists();target.parent.mkdir(parents=True,exist_ok=True)
        assert read(PUBLIC/'r2'/c/'manifest.json')['run_id']==m['run_id']
        # Move the old report tree intact into the published attempt history;
        # the run directory (weights, console, TB, trajectories) never moves.
        (PUBLIC/'r2'/c).rename(target)
        saved=STATE/'attempt-history'/c/m['run_id']
        saved.mkdir(exist_ok=False,parents=True)
        (STATE/'jobs'/(c+'.json')).rename(saved/'manifest.json')
        write(saved/'reason.json',dict(at=now(),retry_group=ident,why='user authorized one independent original-seed attempt after MPS incident'))
    else:
        assert not list((ROOT/'runs').glob(c+'-*')) and not (PUBLIC/'r2'/c/'manifest.json').exists()
        p=STATE/'jobs'/(c+'.json')
        if p.exists():
            m=read(p);assert m.get('owner')==OWNER and m['run_id'] is None
            save=STATE/'wide-registry-originals'/(c+'-released-before-'+ident+'.json')
            assert not save.exists();p.rename(save)
def service(g):
    assert Path(os.environ['CUDA_MPS_PIPE_DIRECTORY']).resolve()==Path(g['pipe']) and Path(g['pipe']).resolve().parent.parent==ROOT/'wide-services'
    assert Path(g['pipe']).parent.name.startswith('formal-')
    assert read(Path(g['pipe']).parent/'purpose.json')==dict(purpose='formal_only',disposable_clients_permitted=False)
    assert int((Path(g['pipe'])/'nvidia-cuda-mps-control.pid').read_text())==g['daemon']
    assert str(psutil.Process(g['daemon']).environ().get('CUDA_MPS_PIPE_DIRECTORY'))==g['pipe']
def verify_lane(c):
    name=os.environ['NA96_COHORT'];assert name.isalnum()
    g=read(STATE/('expanded-'+name+'.json'));service(g)
    assert c==os.environ['NA96_LANE'] and c in g['codes'] and c not in PARENTS
    assert os.getppid()==g['coordinator'] and git(KIT,'rev-parse','HEAD')==g['commit']
    assert not git(KIT,'status','--porcelain','--','server96','ops96','offline')
    assert os.environ['JAX_PLATFORMS']=='cuda' and os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']=='true'
    assert float(os.environ['XLA_CLIENT_MEM_FRACTION'])==g['fractions'][c]
    assert sha(PUB/'isolated-replay/decision.json')==g['decision_sha256']
    info=check_free()
    assert info['cpu_max']=='2500000 100000' and info['memory_max']>=120*2**30 and info['disk_free_gib']>35
    assert info['anon_mib']<85000 and g['total_peak_mib']+1024+9500<=info['total_mib']
    ids=servers()
    assert len(ids)<=1
    known=set()
    for k in ['W1']+g['codes']:
        f=STATE/'jobs'/(k+'.json')
        if f.exists():
            m=read(f)
            if m.get('training_path'):known.add(ROOT/m['training_path'])
    for pid in set(procs())-ids:
        try:
            cwd=Path(psutil.Process(pid).cwd()).resolve()
            assert any(cwd==d or cwd.is_relative_to(d) for d in known),('foreign GPU process',pid)
        except psutil.NoSuchProcess:pass
    return g
def observe_lane(cmd,cwd,dest):
    c=os.environ['NA96_LANE'];g=verify_lane(c)
    m=read(STATE/'jobs'/(c+'.json'));assert cwd==ROOT/m['training_path']
    env=dict(os.environ)
    if m['status']=='training':
        assert cmd==['bash','scripts/train_'+m['job']+'.sh','0'] and not m['parent']
    else:
        assert m['status']=='evaluating' and m['training_exit_code']==0 and m['training_verified']
        expected='evaluate_actuator_franka.py' if c=='P1' else 'evaluate_actuator.py'
        assert cmd[1]==expected
        env['XLA_CLIENT_MEM_FRACTION']=str(min(.060,g['fractions'][c]))
    return observe_new(cmd,cwd,dest,env,[g['primary_pid']],m['status'])
def prime_cache(code,ident):
    dst=ROOT/'cache'/('formal-'+ident+'-'+code)
    dst.mkdir(exist_ok=False)
    orig=ROOT/'cache'/('formal-'+code) if code in OLD else ROOT/'cache'/('wide-'+code)
    copied=[]
    if orig.is_dir():
        for p in orig.glob('*-cache'):
            if p.is_symlink() or not p.is_file() or p.stat().st_size==0:continue
            target=dst/p.name
            shutil.copy2(p,target)
            assert sha(target)==sha(p)
            copied.append(dict(file=p.name,sha256=sha(target),bytes=target.stat().st_size))
    write(STATE/(ident+'-'+code+'-compiler-cache.json'),dict(source=orig.name,created=now(),copied=copied))
    return dst

def worker(c):
    import cohort,queue96
    cohort.verify_lane=verify_lane
    cohort.observe_lane=observe_lane
    original_record=queue96.record
    def record(m):
        m['launch_generation']='isolated-formal-20261212'
        m['restart_of']=OLD.get(c)
        m['initialization']='fresh_original_seed'
        original_record(m)
    queue96.record=record
    return queue96.schedule(only=c)
def wait_registration(c,p,g):
    from signals96 import Changes,CLOSE,MOVED
    ch=Changes();ch.add(STATE/'jobs',CLOSE|MOVED)
    # This is solely an admission check, never a deadline on a training process.
    import select
    start=time.monotonic()
    while p.poll() is None:
        f=STATE/'jobs'/(c+'.json')
        if f.exists():
            m=read(f)
            if m.get('training_path') and m['status']=='training':
                members=set()
                for s in servers():members.update(clients(s))
                for pid in members:
                    try:
                        pr=psutil.Process(pid)
                        if Path(pr.cwd()).resolve()==ROOT/m['training_path'] and 'train_actuator_diffsim' in ' '.join(pr.cmdline()):
                            return pid
                    except psutil.NoSuchProcess:pass
        if time.monotonic()-start>180:raise RuntimeError('No MPS registration; preserve running task and hold any further admission')
        if select.select([ch.fd],[],[],1)[0]:list(ch.take())
    return None
def main():
    import secrets
    decision,mem,primary_peak=evidence()
    assert not (STATE/'queue.exit').exists() and not (ROOT/'wide-services/real-shapes-isolated-2/pipe/nvidia-cuda-mps-control.pid').exists()
    # Refuse to mix experiments from a test service with any formal client.
    assert Path(os.environ['CUDA_MPS_PIPE_DIRECTORY']).parent.name.startswith('formal-')
    assert not servers() or all(not clients(s) for s in servers())
    p=read(STATE/'jobs/W1.json')
    assert p['status']=='training' and psutil.pid_exists(41479) and Path(psutil.Process(41479).cwd())==ROOT/p['training_path']
    assert set(procs())-servers()=={41479}
    gpath=Path(os.environ['CUDA_MPS_PIPE_DIRECTORY'])
    with (STATE/'expanded-formal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for c in OLD:validate_retry(c)
        assert not list((STATE/'attempt-history/F1').glob('*')) and not list((STATE/'attempt-history/F2').glob('*'))
        assert all(not list((ROOT/'runs').glob(c+'-*')) for c in ('P1','U1','U2'))
        ident=secrets.token_hex(6)
        slots=decision['additional_slots'];assert 3<=slots<=5
        fractions=decision['setup']['allocation']
        g=dict(at=now(),name=ident,commit=git(KIT,'rev-parse','HEAD'),coordinator=os.getpid(),primary_pid=41479,
          pipe=str(gpath),daemon=int((gpath/'nvidia-cuda-mps-control.pid').read_text()),codes=list(ALL),slots=slots,
          fractions=fractions,total_peak_mib=primary_peak+sum(sorted(mem.values(),reverse=True)[:slots]),
          decision_sha256=sha(PUB/'isolated-replay/decision.json'))
        service(g);write(STATE/('expanded-'+ident+'.json'),g)
        receipt=PUB/'production';receipt.mkdir(exist_ok=True)
        write(receipt/'launch.json',{k:v for k,v in g.items() if k not in ('daemon','coordinator','primary_pid','pipe')})
        pending=list(ALL);processes={};outcomes={};pool=cf.ThreadPoolExecutor(max_workers=slots)
        futures={}
        try:
            while pending or futures:
                while pending and len(futures)<slots:
                    c=pending.pop(0)
                    cache=prime_cache(c,ident)
                    free_slot(c,ident)
                    env=dict(os.environ,NA96_COHORT=ident,NA96_LANE=c,XLA_PYTHON_CLIENT_PREALLOCATE='true',
                         XLA_CLIENT_MEM_FRACTION=str(fractions[c]),JAX_COMPILATION_CACHE_DIR=str(cache))
                    with (ROOT/'logs'/(ident+'-'+c+'.log')).open('xb') as log:
                        proc=sp.Popen(['taskset','-c',PROC_CPUS[c],sys.executable,'-B',str(Path(__file__).resolve()),'--worker',c],
                                      cwd=ROOT,env=env,stdout=log,stderr=sp.STDOUT)
                    processes[c]=proc;futures[pool.submit(proc.wait)]=c
                    app=wait_registration(c,proc,g)
                    print(now(),c,'MPS training process',app,flush=True)
                if futures:
                    finished,_=cf.wait(futures,return_when=cf.FIRST_COMPLETED)
                    for future in finished:
                        c=futures.pop(future);outcomes[c]=future.result()
                        write(receipt/'worker-exits.json',dict(at=now(),observed=outcomes))
        except BaseException:
            (ROOT/'logs'/(ident+'-supervisor-error.txt')).write_text(traceback.format_exc())
            raise
        finally:
            for c,proc in processes.items():outcomes[c]=proc.wait()
            pool.shutdown(wait=True)
            write(receipt/'worker-exits.json',dict(at=now(),observed=outcomes))
            assert all(not clients(s) for s in servers())
            print(control('quit'),flush=True)
            write(receipt/'drained.json',dict(at=now(),stopped_after_all_owned_clients=not pending))
        return int(any(outcomes.values()))
if __name__=='__main__':
    sys.exit(worker(sys.argv[2]) if len(sys.argv)>1 and sys.argv[1]=='--worker' else main())
