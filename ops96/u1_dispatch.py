"""Single-use U1 replacement and event-driven scheduling with the existing P1 worker.

The shared execution layer is the immutable server96 from 889d6cd. Its common,
queue, audit, telemetry and evaluation code runs as-is. The new ops96 extension
is separately identified on tickets, reports and the new run manifest.
"""
from common import *
import fcntl,contextlib,shutil,psutil,select
from signals96 import Changes,CLOSE,MOVED
import fill_runtime as rt
import future_env as future
import fill_policy as fp
from fill_dispatch import Dispatcher,future_state
from fill_worker import Driver,verify
from queue96 import schedule
from relay_policy import require
from u1_probe import OLD,HOME,PUB,BASE,EXISTING,Q,LIMIT,PRIOR,PEERS,admission,verify_old
KEY='U1-reseed-'+git(future.EXTENSION,'rev-parse','--short=12','HEAD')
REVISION=git(future.EXTENSION,'rev-parse','HEAD')
ARCHIVE=PUBLIC/'parallel/expansion-20261212/old-attempts/U1'/OLD
HISTORY=STATE/'attempt-history/U1'/OLD
def kit_check():
    assert future.WITH_U1 and sys.flags.optimize==0 and rt.REVISION==EXISTING
    assert BASE==KIT and future.EXTENSION!=KIT
    assert Path(sys.modules['queue96'].__file__).resolve()==BASE/'server96/queue96.py'
    assert Path(sys.modules['fill_worker'].__file__).resolve()==future.EXTENSION/'ops96/fill_worker.py'
    assert not git(KIT,'status','--porcelain') and not git(future.EXTENSION,'status','--porcelain')
    assert future.worker_env('U1')['NA96_EXPECTED_MJX']=='3.10.0'
    assert sha(future.FREEZE)==future.DIGEST
    assert read(rt.AREA/'enabled.json')['git']==EXISTING
    future.ownership()
def gate():
    assert (HOME/'probe.exit').read_text().strip()=='0'
    q=read(PUB/'qualified.json');r=read(PUB/'resources.json')
    assert q['passed'] and q['environment_sha256']==future.DIGEST and q['fraction']==Q
    assert q['sha256']==sha(PUB/'diagnostic.json')==sha(HOME/'probe01/passed.json')
    probe_kit=ROOT/'kits'/('fill-'+q['probe_commit'][:12])
    assert git(probe_kit,'rev-parse','HEAD')==q['probe_commit']
    for name in ('slot_probe.py','u1_probe.py'):
        assert sha(probe_kit/'ops96'/name)==sha(future.EXTENSION/'ops96'/name)
    d=read(PUB/'diagnostic.json')
    item=read(PUBLIC/'r0/jobs.json')['U1']
    assert d['seed']==0 and d['job']=='lift_hold' and d['config_sha256']==item['config_sha256']
    assert d['mujoco']==d['mjx']=='3.10.0' and d['parent_checkpoint_sha256'] is None and d['diagnostic_only']
    assert [v['window'] for v in d['updates']]==[128,128,256,256,320,320]
    assert all(v['accepted'] and v['x64'] and v['backend']=='gpu' and v['batch']==16 and v['grad_finite']
               and v['finite'] and v['max_param_delta']>0 and v['total_notfinite']==0 for v in d['updates'])
    assert r['exit_code']==0 and r['solver_library']=='libmujoco.so.3.10.0'
    assert r['peaks']['all']['min_free_mib']>=fp.RESERVE and r['peaks']['all']['process_mib']<=LIMIT
    return q
def old_view():
    kit=read(rt.AREA/'enabled.json')
    assert kit['git']==EXISTING and kit['pid']==157522
    assert psutil.Process(157633).ppid()==157522 and psutil.Process(159394).ppid()==159393
    assert rt.manifest('P1')['run_id']=='P1-franka_lift_hold-2c1knoh5'
    assert read(STATE/'jobs/U1.json')['run_id']==OLD
    assert all(rt.manifest(c)['status']=='training' for c in PEERS)
    assert all(not rt.manifest(c) for c in future.RESERVED if c!='U1')
    assert not (HOME/'claimed.json').exists() and not HISTORY.exists() and not ARCHIVE.exists()
    assert list((ROOT/'runs').glob('U1-*'))==[ROOT/'runs'/OLD]
    return verify_old()
def transfer():
    # Only after the real probe and checksum gates. Preserve the original
    # state file and public results before replacing the single job entry.
    prior=old_view();proof=gate()
    assert sha(rt.ROSTER)==proof['returned_roster']
    assert rt.observe_plan()['action'] is None
    measured=admission()
    assert measured['remaining_mib']>=fp.RESERVE
    write(HOME/'claimed.json',dict(at=now(),code='U1',key=KEY,controller_commit=REVISION))
    HISTORY.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(STATE/'jobs/U1.json',HISTORY/'manifest.json')
    assert sha(HISTORY/'manifest.json')==PRIOR
    record=dict(at=now(),ticket=KEY,run_id=OLD,exit_code=prior['training_exit_code'],operator_stop=True,
        old_manifest_sha256=PRIOR,reason='authorized controlled U1 stop and one original-seed retry on 3.10.0',
        controller_commit=REVISION,execution_commit=EXISTING)
    write(HISTORY/'reason.json',record)
    ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
    (PUBLIC/'r2/U1').rename(ARCHIVE)
    assert sha(ARCHIVE/'manifest.json')==PRIOR and sha(STATE/'jobs/U1.json')==PRIOR
    write(PUB/'archive.json',record)
    write(STATE/'jobs/U1.json',future.reservation('U1'))
    future.require_pending('U1')
class Fresh(Driver):
    def check(self):
        self.allowed()
        future.require_pending('U1')
        assert self.code=='U1' and self.ck is None and self.q==Q
        assert read(HOME/'claimed.json')['key']==KEY
        assert sha(HISTORY/'manifest.json')==sha(ARCHIVE/'manifest.json')==PRIOR
        assert not (PUBLIC/'r2/U1/manifest.json').exists() and list((ROOT/'runs').glob('U1-*'))==[ROOT/'runs'/OLD]
        assert not self.items['U1']['settings'].get('resume_from') and self.items['U1']['seed']==0
        assert sha(self.public/'qualified.json')==sha(PUB/'qualified.json')
        gate()
    def metadata(self):
        return dict(super().metadata(),restart_of=OLD,initialization='fresh_original_seed',
                    probe_commit=read(PUB/'qualified.json')['probe_commit'],controller_commit=REVISION)
    def observe(self,cmd,cwd,dest):
        if rt.manifest('U1')['status']=='training':
            assert cmd==['bash','scripts/train_lift_hold.sh','0'] and not list((cwd/'outputs').glob('*.pkl'))
            assert '--seed 0' in (cwd/cmd[1]).read_text()
        return super().observe(cmd,cwd,dest)
    def dispatch(self):
        self.cache=rt.AREA/'u1-cache-01'
        assert self.cache.is_dir() and self.cache==Path(read(HOME/'probe01/launch.json')['env']['JAX_COMPILATION_CACHE_DIR'])
        assert self.code=='U1' and self.q==fp.FRACTIONS['U1']==Q
        future.check_install('U1')
        verify(self.items,self.private/'before')
        gate()
        shutil.copyfile(PUB/'qualified.json',self.public/'qualified.json')
        transfer()
        return schedule(only='U1',future_worker=self)
def worker():
    kit_check()
    ticket=read(rt.AREA/'tickets'/(KEY+'.json'))
    assert ticket['parent_pid']==os.getppid() and ticket['controller_commit']==REVISION and ticket['git']==EXISTING
    with (STATE/'successor-registration.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        job=Fresh(ticket);job.lock=handle
        return job.dispatch()
def wait_for_gate():
    # Subscribe before checking the receipt. No clock trigger.
    ch=Changes();ch.add(HOME,CLOSE|MOVED)
    try:
        while not (HOME/'probe.exit').exists() or not (HOME/'probe.exit').read_text().strip():list(ch.take())
    finally:os.close(ch.fd)
    return gate()
class Extension(Dispatcher):
    def __init__(self):
        super().__init__()
        # The prior parent and worker retain the actual P1 process. The
        # existing registration lock and the changed run identity protect
        # against a second assignment from that supervisor.
        self.skip={'P1'}
    def launch_u1(self):
        from fill_dispatch import pidfd
        hw=admission()
        ticket=dict(at=now(),key=KEY,action='U1',fraction=Q,git=EXISTING,controller_commit=REVISION,
                    total_mib=97887,available_mib=hw['available_mib'],parent_pid=os.getpid(),old_run=OLD)
        path=rt.AREA/'tickets'/(KEY+'.json')
        assert not path.exists()
        write(path,ticket)
        cmd=['taskset','-c',fp.AFFINITY['U1'],sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker']
        with (ROOT/'logs'/('fill-'+KEY+'.log')).open('xb') as log:
            p=sp.Popen(cmd,cwd=ROOT,env=future.worker_env('U1'),stdout=log,stderr=sp.STDOUT)
        self.workers['U1']=(p,pidfd(p.pid),ticket)
        self.note('U1',event='authorized single seed-0 restart',ticket=ticket)
        future_state('starting_U1',candidate='U1',ticket=KEY)
    def run(self):
        self.launch_u1()
        while self.waiting():
            self.wait_event()
            self.harvest()
        if rt.manifest('U1').get('restart_of')!=OLD:
            future_state('U1_not_started',ticket=KEY)
            raise RuntimeError('inspect worker log, no automatic training retry')
        write(PUB/'handoff.json',dict(at=now(),controller_pid=os.getpid(),run_id=rt.manifest('U1')['run_id'],
              ticket=KEY,controller_commit=REVISION,git=EXISTING,old_run=OLD,peer_trainers=PEERS,
              original_p1_supervisor=157522,slots=6,waiting_for='file events and child exit'))
        super().run()
def main(mode):
    kit_check()
    if mode=='worker':return worker()
    assert mode in ('check','wait')
    with (STATE/'u1-replacement.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old_view()
        assert not git(future.EXTENSION,'status','--porcelain')
        assert rt.manifest('S1')['run_id']==rt.OLD_ID
        assert not (rt.AREA/'tickets'/(KEY+'.json')).exists()
        assert all(x.stem=='P1-590b557e8c6d' for x in (rt.AREA/'tickets').glob('*.json'))
        assert not (STATE/'queue.exit').exists() and not (STATE/'backfill310.finished').exists()
        print('verified identities, old receipts and six-slot policy',REVISION,EXISTING,flush=True)
        if mode=='check':return 0
        future_state('awaiting_U1_probe',ticket=KEY)
        wait_for_gate()
        Extension().run()
        return 0
if __name__=='__main__':sys.exit(main(sys.argv[1]))
