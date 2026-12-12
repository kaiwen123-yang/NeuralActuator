"""D54 single owner of future allocations. Never signals training, eval or MPS processes."""
from common import *
import ctypes,platform,fcntl,psutil,select,signal,traceback,contextlib,uuid
from signals96 import Changes,MOVED,CLOSE
import fill_runtime as rt
import fill_policy as fp
from relay_policy import require
import s1_retry as s1
import future_env as future
from future_env import worker_env as env_for
from measure import procs,check_free
from fill_worker import Driver
import p1_retry as p1
PREVIOUS=145780
PREV_ROOT=rt.AREA
PREV_GIT=future.ORIGINAL_RESERVATION_KIT
OWNERS={'W1':41479,'F1':68857,'F2':69057,'U1':69726,'U2':70067}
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
    require(ids==[68876,68857,69057,69726,70067] and PREVIOUS not in ids,'MPS clients changed')
    return ids
def incumbent_check():
    require(not any((PREV_ROOT/'tickets').iterdir()) and not any((rt.AREA/'tickets').iterdir()),'allocated ticket')
    require(not (s1.LOCAL/'claimed').exists() and read(s1.STATUS)['stage']=='waiting_for_capacity','S1 already assigned')
    require(not (STATE/'queue.exit').exists() and not (STATE/'backfill310.finished').exists(),'queue exit')
    require(set(rt.current())==set(fp.SIX)|{'S1'},'unexpected job')
    require(read(PREV_ROOT/'enabled.json')['git']==PREV_GIT,'wrong former controller')
    live=rt.current()
    for code,pid in OWNERS.items():
        require(live[code]['run_id']==fp.SIX[code] and live[code]['status']=='training','incumbent changed')
        require(pid in procs() and Path(psutil.Process(pid).cwd())==ROOT/live[code]['training_path'],'owner changed')
        require(live[code]['environment_sha256']==future.ORIGINAL and 'libmujoco.so.3.17.0' in Path('/proc',str(pid),'maps').read_text(),'live runtime changed')
    future.ownership()
    for code in future.RESERVED:future.require_pending(code)
    p1.previous()
    require(all(not list((ROOT/'runs').glob(code+'-*')) for code in future.RESERVED),'unclaimed worktree')
def check_listener():
    p=psutil.Process(PREVIOUS)
    require(abs(p.create_time()-1797049133.48)<.001 and p.ppid()==145778 and Path(p.cwd())==ROOT,'previous dispatcher identity')
    require(p.cmdline()==['python','-B','-u',str(ROOT/'kits'/('fill-'+PREV_GIT[:12])/'ops96/fill_dispatch.py'),'takeover'],'unexpected command')
    require(p.status()==psutil.STATUS_SLEEPING and not p.children() and PREVIOUS not in procs(),'not a sleeping CPU-only dispatcher')
    require(str(STATE/'backfill-20261212.lock') in [x.path for x in p.open_files()],'missing owner lock')
    require(any(os.readlink(f)=='anon_inode:inotify' for f in Path('/proc',str(PREVIOUS),'fd').iterdir()),'not on inotify')
    require(read(rt.PUB/'status.json')['workers']==[],'active worker')
def checks(mode):
    require(not (p1.PUB/'handoff.json').exists(),'already enabled')
    for sub in ('events','tickets','rosters','probes'):(rt.AREA/sub).mkdir(parents=True,exist_ok=True)
    require(not git(KIT,'status','--porcelain') and sys.flags.optimize==0 and os.environ['JAX_PLATFORMS']=='cuda','runtime')
    require(sha(s1.LOCAL/'freeze.txt')==future.DIGEST==read(s1.PUB/'environment.json')['environment_sha256'],'S1 freeze')
    incumbent_check();check_listener();verify_mps()
    fd=pidfd(PREVIOUS)
    try:signal.pidfd_send_signal(fd,0)
    finally:os.close(fd)
    items=rt.shape_evidence()
    for c in OWNERS:
        m=rt.manifest(c)
        require(m['config_sha256']==items[c]['config_sha256'] and m['dataset_sha256']==items[c]['dataset_sha256'],'identity changed')
    sp.run([sys.executable,'-B','-u',str(KIT/'ops96/s1_retry.py'),'check'],env=env_for('S1'),check=True)
    snap=rt.observe_plan()
    require(set(snap['owners'])==set(OWNERS) and snap['slots']==1 and not snap['action'],'current dispatch changed')
    tasks=rt.current()
    test=fp.plan(tasks,check_free(),rt.identify(tasks),False,False,owned=True,p1_retry=True)
    require(test.get('action')=='P1' and test['fraction']==.06 and test['available_mib']-test['cost_mib']>=fp.RESERVE,'P1 capacity changed')
    if mode=='check':
        rows=future.verify_routes()
        write(rt.AREA/('checked-P1-'+rt.REVISION+'.json'),dict(at=now(),git=rt.REVISION,rows=rows))
    receipt=read(rt.AREA/('checked-P1-'+rt.REVISION+'.json'))
    require(receipt['git']==rt.REVISION and sha(future.FREEZE)==future.DIGEST,'run the checks from this kit')
    require([x['code'] for x in receipt['rows']]==[*future.FUTURE,'replay'],'route check incomplete')
    print('import routes',[(r['code'],r['mjx']) for r in receipt['rows']],snap,flush=True)
    return receipt
def replace_idle_dispatcher(stack,receipt):
    # The legacy W1 driver and all original GPU clients are left running.
    with (STATE/'successor-registration.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fd=pidfd(PREVIOUS);stack.callback(os.close,fd)
        check_listener();incumbent_check()
        mps=verify_mps()
        require(not select.select([fd],[],[],0)[0],'dispatcher changed')
        check_listener()
        signal.pidfd_send_signal(fd,signal.SIGTERM)
        select.select([fd],[],[])
        for name in ('backfill-mjx310','backfill-20261212','relay-P','relay-W','s1-retry-01'):
            lock=stack.enter_context((STATE/(name+'.lock')).open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        incumbent_check()
        require(mps==verify_mps(),'unexpected service change')
        future.ownership()
        write(p1.PUB/'previous-controller.json',read(rt.AREA/'enabled.json'))
        write(rt.AREA/'enabled.json',dict(at=now(),pid=os.getpid(),git=rt.REVISION,p1_retry_of=p1.OLD))
        write(p1.PUB/'routes.json',receipt)
        tab(p1.PUB/'routes.tsv',receipt['rows'])
        write(p1.PUB/'handoff.json',dict(at=now(),git=rt.REVISION,previous=PREVIOUS,
             controller=os.getpid(),old_p1=p1.OLD,unchanged=OWNERS,mps=mps,incumbent_version='3.17.0',future_version=future.VERSION,
             environment_sha256=future.DIGEST,incumbent_environment_sha256=future.ORIGINAL,
             pending_reservations={code:sha(STATE/'jobs'/(code+'.json')) for code in future.RESERVED},
             s1_previous_run=rt.OLD_ID,owner=future.SCOPE,slot_limit=6))
def future_state(stage,**more):
    payload=dict(at=now(),git=rt.REVISION,controller_commit=git(future.EXTENSION,'rev-parse','HEAD'),supervisor_pid=os.getpid(),stage=stage,trigger='inotify and pidfd',**more)
    write((PUBLIC/'parallel/u1-retry-20261212/dispatcher.json') if future.WITH_U1 else (rt.PUB/'status.json'),payload)
    print(payload,flush=True)
class Dispatcher:
    def __init__(self):
        self.ch=Changes()
        self.wd=self.ch.add(STATE,MOVED|CLOSE)
        self.jd=self.ch.add(STATE/'jobs',MOVED|CLOSE)
        self.ed=self.ch.add(rt.AREA/'events',MOVED|CLOSE)
        self.workers={};self.skip=set();self.floor=0;self.current=None;self.defer=False;self.watcher=None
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
            if code=='S1' and rc==76 and m['run_id']==rt.OLD_ID and t['fraction']<.60:
                self.floor=next(v for v in (.23,.28,.36,.60) if v>t['fraction'])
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
        t=dict(t,key=key,git=rt.REVISION,controller_commit=git(future.EXTENSION,'rev-parse','HEAD'),parent_pid=os.getpid(),skip=sorted(self.skip),floor=self.floor,at=now())
        write(rt.AREA/'tickets'/(key+'.json'),t)
        cmd=['taskset','-c',fp.AFFINITY[c],sys.executable,'-B','-u',str(future.EXTENSION/'ops96/fill_worker.py'),key]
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
        try:
            snap=rt.observe_plan(self.skip|set(self.workers),self.floor)
        except (ValueError,psutil.Error,FileNotFoundError,ProcessLookupError) as exc:
            # Do not admit on uncertain ownership or a transitioning W1 evaluation.
            return dict(action=None,guard=type(exc).__name__,legacy_active=rt.manifest('W1')['status'])
        if pending and not snap['action']:
            detail=(tuple(sorted(snap['committed_mib'])),snap['slots'],self.floor)
            if detail!=self.current:
                self.current=detail
                s1.state('waiting_for_capacity',trigger='inotify and pidfd',active=sorted(snap['committed_mib']),
                     free_mib=snap['free_mib'],after_peak_reservations_mib=snap['available_mib'],
                     reserve_mib=fp.RESERVE,minimum_pool=max(.195,self.floor),slot_limit=6,all_six_exit_required=False)
        return snap
    def maintain_observer(self):
        if not (STATE/'queue.exit').exists() or self.watcher is not None:return
        if future.WITH_U1 and psutil.pid_exists(157522):return  # original P1 owner keeps the observer
        # The first observer terminates on legacy queue.exit. Its successor
        # watches the final joint receipt, preserving the original exit code.
        if psutil.pid_exists(47033):
            try:
                if psutil.Process(47033).cmdline()[-1]==str(ROOT/'project/server96/watch.py'):
                    fd=pidfd(47033)
                    try:select.select([fd],[],[])
                    finally:os.close(fd)
            except (psutil.NoSuchProcess,ProcessLookupError,IndexError):pass
        with (ROOT/'logs'/'watch-mjx310.log').open('ab') as log:
            self.watcher=sp.Popen([sys.executable,'-B','-u',str(HERE/'watch.py'),'--joined'],cwd=ROOT,stdout=log,stderr=sp.STDOUT)
    def finish_if_settled(self):
        if self.workers or not (STATE/'queue.exit').is_file():return False
        future.ownership()
        tasks=rt.current()
        if any(v['status'] in fp.ACTIVE for v in tasks.values()):return False
        status={c:m['status'] for c,m in tasks.items()}
        if 'S1' not in self.skip or 'P1' not in self.skip:return False
        if tasks['S1']['run_id']==rt.OLD_ID:status['S1']='retry_held'
        for c in future.RESERVED:
            if c not in tasks and c in self.skip:status[c]='held_before_training'
        for _ in range(len(fp.PARENTS)):
            for c,p in fp.PARENTS.items():
                if c not in status and p in status and status[p]!='complete':status[c]='blocked_parent'
        if set(status)!=set(JOBS):return False
        result=dict(at=now(),git=rt.REVISION,scope='D54 only',outside='R2-M',statuses=status,
                    legacy_exit=(STATE/'queue.exit').read_text().strip(),verified=sum(v=='complete' for v in status.values()))
        write(future.RECEIPTS/'joint-exit.json',result)
        write(STATE/'backfill310.finished',result)
        if self.watcher:self.watcher.wait()
        future_state('ended',verified=result['verified'],scope='D54 only')
        return True
    def run(self):
        last=None
        while True:
            self.harvest()
            self.maintain_observer()
            if self.finish_if_settled():return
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
            self.wait_event()
def main(mode):
    require(mode in ('check','takeover'),'unsupported operation')
    with contextlib.ExitStack() as stack:
        lock=stack.enter_context((STATE/'franka-retry-310.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=checks(mode)
        dispatcher=Dispatcher()
        if mode=='check':return
        replace_idle_dispatcher(stack,receipt)
        dispatcher.run()
if __name__=='__main__':main(sys.argv[1])
