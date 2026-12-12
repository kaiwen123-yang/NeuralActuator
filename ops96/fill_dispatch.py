"""D54 single owner of future allocations. Never signals training, eval or MPS processes."""
from common import *
import ctypes,platform,fcntl,psutil,select,signal,traceback,contextlib,uuid
from signals96 import Changes,MOVED,CLOSE
import fill_runtime as rt
import fill_policy as fp
from relay_policy import require
import s1_retry as s1
from s1_checks import OVERLAY
from measure import procs,check_free
from fill_worker import Driver
WARDENS={
    87780:(1797040957.22,87778,'relay-P','relay-8ad061b7aa26','relay.py',['wait','P']),
    87789:(1797040957.23,87784,'relay-W','relay-8ad061b7aa26','relay.py',['wait','W']),
    97458:(1797043447.71,97455,'s1-retry-01','s1-550717315fa7','s1_retry.py',['wait'])}
OWNERS={'W1':41479,'F1':68857,'F2':69057,'P1':69328,'U1':69726,'U2':70067}
def pidfd(pid):
    if hasattr(os,'pidfd_open'):return os.pidfd_open(pid)
    # D54 Python 3.10 lacks os.pidfd_open. Read the installed Linux ABI.
    require(platform.machine()=='x86_64' and platform.system()=='Linux','platform')
    header=Path('/usr/include/x86_64-linux-gnu/asm/unistd_64.h')
    nr,=[int(x.split()[-1]) for x in header.read_text().splitlines() if x.startswith('#define __NR_pidfd_open ')]
    fd=ctypes.CDLL(None,use_errno=True).syscall(nr,pid,0)
    if fd<0:raise OSError(ctypes.get_errno(),'pidfd_open')
    return fd
def verify_mps():
    # Read the original formal server's client list in a separate CPU process.
    env=dict(os.environ,CUDA_MPS_PIPE_DIRECTORY=str(rt.PIPE),CUDA_MPS_LOG_DIRECTORY=str(rt.PIPE.parent/'logs'))
    query='from wide_safety import servers,clients; s,=servers(); print(s,*sorted(clients(s)))'
    ids=list(map(int,sp.check_output([sys.executable,'-B','-c',query],env=env,text=True).split()))
    require(ids==[68876,68857,69057,69328,69726,70067] and not set(ids)&set(WARDENS),'MPS clients changed')
    return ids
def handed_off(pid):
    if pid not in (87780,87789):return False
    code='P' if pid==87780 else 'W'
    path=STATE/('next-'+code+'-01.exit')
    if not path.is_file():return False
    require(not psutil.pid_exists(pid) and path.read_text().strip()=='143','legacy receiver not released')
    require(not any(rt.manifest(k) for k in fp.PARENTS),'legacy successor started')
    return True
def check_waiter(pid):
    birth,ppid,lock,kit,script,args=WARDENS[pid]
    p=psutil.Process(pid)
    require(abs(p.create_time()-birth)<.001 and p.ppid()==ppid and Path(p.cwd())==ROOT,'waiter identity')
    require(p.cmdline()==['python','-B','-u',str(ROOT/'kits'/kit/'ops96'/script),*args],'unexpected command')
    require(p.status()==psutil.STATUS_SLEEPING and not p.children() and pid not in procs(),'not a sleeping CPU-only waiter')
    require(str(STATE/(lock+'.lock')) in [x.path for x in p.open_files()],'missing lock')
    require(any(os.readlink(f)=='anon_inode:inotify' for f in Path('/proc',str(pid),'fd').iterdir()),'not on inotify')
    require(not (s1.LOCAL/'claimed').exists() and all(rt.manifest(k)['status']=='training' for k in fp.SIX),'work already assigned')
    require(not any(rt.manifest(k) for k in fp.PARENTS) and rt.manifest('S1')['run_id']==rt.OLD_ID,'old workload changed')
def env_for(code):
    env=dict(os.environ)
    if code=='S1':
        env['PYTHONPATH']=str(OVERLAY)+':'+env['PYTHONPATH']
        env['JAX_COMPILATION_CACHE_DIR']=str(s1.LOCAL/'cache')
    return env
def checks():
    require(not (rt.AREA/'enabled.json').exists(),'already enabled')
    for sub in ('events','tickets','rosters','probes'):(rt.AREA/sub).mkdir(parents=True,exist_ok=True)
    rt.PUB.mkdir(parents=True,exist_ok=True)
    require(not (s1.LOCAL/'claimed').exists() and read(s1.STATUS)['stage']=='waiting_for_release','S1 no longer waiting')
    require(sha(s1.LOCAL/'freeze.txt')==read(s1.PUB/'environment.json')['environment_sha256'],'private environment changed')
    require(not git(KIT,'status','--porcelain') and sys.flags.optimize==0 and os.environ['JAX_PLATFORMS']=='cuda','runtime')
    for p in WARDENS:
        if handed_off(p):continue
        check_waiter(p);fd=pidfd(p)
        try:signal.pidfd_send_signal(fd,0)
        finally:os.close(fd)
    verify_mps()
    items=rt.shape_evidence()
    sp.run([sys.executable,'-B','-u',str(KIT/'ops96/s1_retry.py'),'check'],env=env_for('S1'),check=True)
    live=rt.current()
    for c,pid in OWNERS.items():
        require(pid in procs() and Path(psutil.Process(pid).cwd())==ROOT/live[c]['training_path'],'owner changed')
        require(live[c]['config_sha256']==items[c]['config_sha256'] and live[c]['dataset_sha256']==items[c]['dataset_sha256'],'identity changed')
    snap=rt.observe_plan()
    require(set(snap['owners'])==set(fp.SIX) and snap['slots']==0 and not snap['action'],'busy card must select no action')
    print('Verified active owners. Current admission',snap)
    return snap
def replace_waiters(stack):
    with (STATE/'successor-registration.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        handles={};retired=[]
        for pid in WARDENS:
            if handed_off(pid):
                name=WARDENS[pid][2]
                lock=stack.enter_context((STATE/(name+'.lock')).open('a'))
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                retired.append(pid)
                continue
            fd=pidfd(pid);stack.callback(os.close,fd)
            check_waiter(pid)
            signal.pidfd_send_signal(fd,0)
            require(not select.select([fd],[],[],0)[0],'waiter already exited')
            handles[pid]=fd
        mps=verify_mps()
        before=rt.observe_plan()
        require(not before['action'] and set(before['owners'])==set(fp.SIX),'state changed')
        require(not any(Path(rt.AREA/'tickets').iterdir()),'pending ticket')
        for pid,fd in handles.items():
            check_waiter(pid)
            signal.pidfd_send_signal(fd,signal.SIGTERM)
            select.select([fd],[],[])
            name=WARDENS[pid][2]
            lock=stack.enter_context((STATE/(name+'.lock')).open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(set(OWNERS.values())<=set(procs()),'unexpected GPU change')
        write(rt.PUB/'handoff.json',dict(at=now(),git=rt.REVISION,retired_cpu_waiters=list(WARDENS),
              already_released=retired,active_unchanged=OWNERS,original_mps_server_and_clients=mps,prior_s1=read(s1.STATUS),previous_roster_sha256=sha(rt.ROSTER),
              scope='waiting CPU event listeners only; no trainers, active evaluations, MPS or original queue'))
def future_state(stage,**more):
    payload=dict(at=now(),git=rt.REVISION,supervisor_pid=os.getpid(),stage=stage,trigger='inotify and pidfd',**more)
    write(rt.PUB/'status.json',payload)
    print(payload,flush=True)
class Dispatcher:
    def __init__(self):
        self.ch=Changes()
        self.wd=self.ch.add(STATE,MOVED|CLOSE)
        self.jd=self.ch.add(STATE/'jobs',MOVED|CLOSE)
        self.ed=self.ch.add(rt.AREA/'events',MOVED|CLOSE)
        self.workers={};self.skip=set();self.floor=0;self.current=None;self.defer=False
    def note(self,job,**info):
        with (rt.PUB/'dispatch.jsonl').open('a') as f:
            print(json.dumps(dict(at=now(),job=job,**info),allow_nan=False),file=f)
    def harvest(self):
        for code,(p,fd,t) in list(self.workers.items()):
            if p.poll() is None:continue
            rc=p.wait();os.close(fd);del self.workers[code]
            key=t['key'];m=rt.manifest('W1' if code=='replay' else code)
            outcome=dict(key=key,worker_exit=rc,reported=m.get('status'),run_id=m.get('run_id'))
            write(rt.AREA/'events'/(key+'.exit'),outcome)
            self.note(code,event='worker_exit',**outcome)
            # Exit 75 only precedes any GPU work and rechecks the changed roster.
            if rc==75:
                self.defer=True
                continue
            if code=='S1' and rc==76 and m['run_id']==rt.OLD_ID:
                self.floor=.23 if t['fraction']<.23 else (.28 if t['fraction']<.28 else .60)
                s1.state('waiting_for_larger_pool',failed_probe=key,minimum_fraction=self.floor)
                continue
            self.skip.add(code)
            if code=='S1':
                if m['run_id']==rt.OLD_ID:s1.state('preflight_error',worker_exit=rc,key=key)
                else:s1.state('worker_exited',worker_exit=rc,run_id=m['run_id'],reported=m['status'],
                     training_exit_code=m['training_exit_code'],evaluation_exit_code=m['evaluation_exit_code'])
    def launch(self,t):
        c=t['action'];require(c not in self.workers and c not in self.skip,'duplicate worker')
        key=c+'-'+uuid.uuid4().hex[:12]
        t=dict(t,key=key,git=rt.REVISION,parent_pid=os.getpid(),skip=sorted(self.skip),floor=self.floor,at=now())
        write(rt.AREA/'tickets'/(key+'.json'),t)
        cmd=['taskset','-c',fp.AFFINITY[c],sys.executable,'-B','-u',str(KIT/'ops96/fill_worker.py'),key]
        with (ROOT/'logs'/('fill-'+key+'.log')).open('xb') as log:
            p=sp.Popen(cmd,cwd=ROOT,stdout=log,stderr=sp.STDOUT,env=env_for(c))
        self.workers[c]=(p,pidfd(p.pid),t)
        self.note(c,event='admitted for qualification',ticket=t)
        future_state('checking_candidate',candidate=c,ticket=key,allocation_fraction=t['fraction'])
    def waiting(self):
        return [k for k,(_,_,t) in self.workers.items() if not (rt.AREA/'events'/(t['key']+'.allocated')).exists()]
    def wait_event(self):
        while True:
            fds=[self.ch.fd]+[v[1] for v in self.workers.values()]
            ready=select.select(fds,[],[])[0]
            if self.ch.fd not in ready:return
            changes=list(self.ch.take())
            if any(key!=self.wd or name in ('expanded-formal-01.exit','queue.exit','events.jsonl','report-ready.json') for key,mask,name in changes):return
    def decide(self):
        pending=rt.manifest('S1')['run_id']==rt.OLD_ID and 'S1' not in self.skip and 'S1' not in self.workers
        if pending and not s1.availability()['blocked_by']:
            return dict(action='S1',solo=True,fraction=.60,total_mib=check_free()['total_mib'])
        try:
            snap=rt.observe_plan(self.skip|set(self.workers),self.floor)
        except (ValueError,psutil.Error,FileNotFoundError,ProcessLookupError) as exc:
            # Release responsibility to the original queue once it owns the card.
            return dict(action=None,guard=type(exc).__name__,legacy_active=rt.manifest('W1')['status'])
        if pending and not snap['action']:
            detail=(tuple(sorted(snap['committed_mib'])),snap['slots'],self.floor)
            if detail!=self.current:
                self.current=detail
                s1.state('waiting_for_capacity',trigger='inotify and pidfd',active=sorted(snap['committed_mib']),
                     free_mib=snap['free_mib'],after_peak_reservations_mib=snap['available_mib'],
                     reserve_mib=fp.RESERVE,minimum_pool=max(.195,self.floor),slot_limit=6,all_six_exit_required=False)
        return snap
    def run(self):
        last=None
        while True:
            self.harvest()
            if self.defer:
                # A disappearing peer is not a failed training attempt. Wait for
                # a fresh external state change, not our own ticket completion.
                self.defer=False
                list(self.ch.take()) if select.select([self.ch.fd],[],[],0)[0] else None
                self.wait_event()
                continue
            if not self.waiting():
                snap=self.decide()
                if snap.get('action'):
                    self.launch(snap)
                else:
                    status=(tuple(sorted(snap.get('committed_mib',{}))),snap.get('guard'),tuple(sorted(self.workers)),tuple(sorted(self.skip)),self.floor)
                    if status!=last:
                        last=status
                        future_state('watching',admission=snap,workers=sorted(self.workers),finished_or_held=sorted(self.skip))
            if (STATE/'queue.exit').exists() and not self.workers and 'S1' in self.skip:
                future_state('ended',reason='legacy driver exited and all fill workers exited')
                return
            self.wait_event()
def main(mode):
    require(mode in ('check','takeover'),'unsupported operation')
    with contextlib.ExitStack() as stack:
        lock=stack.enter_context((STATE/'backfill-20261212.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checks()
        dispatcher=Dispatcher()
        if mode=='check':return
        replace_waiters(stack)
        write(rt.AREA/'enabled.json',dict(at=now(),pid=os.getpid(),git=rt.REVISION))
        dispatcher.run()
if __name__=='__main__':main(sys.argv[1])
