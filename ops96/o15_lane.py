"""D54, O1 only. File-event dispatch when one of the current four slots becomes available.
No timer and no signals to trainers, evaluation workers, GPU clients, or the MPS service."""
from o15_admit import *
from signals96 import Changes,MOVED,CLOSE,MODIFY
from fill_dispatch import pidfd
import select,contextlib,time,traceback
PARENT=165546
CONTROLLER=340246
EXT=ROOT/'kits/fill-2e96da14a0a1'
WATCH=ROOT/'kits/fill-6a199fed86d0'
FEEDBACK=PUBLIC/'parallel/mixing-20261212/feedback.json'
TICKET=rt.AREA/'tickets'/(TOKEN+'.json')
ALLOC=rt.AREA/'events'/(TOKEN+'.allocated')
EXIT=rt.AREA/'events'/(TOKEN+'.exit')
def state(mode,**extra):
    rec=dict(at=now(),mode=mode,pid=os.getpid(),trigger='inotify',lane='O1',key=TOKEN,
        resume_from=None,fresh_seed=1,priority='W2 -> W3',maximum_after_admission=4,**extra)
    write(OUT/'admission.json',rec)
    with (OUT/'changes.jsonl').open('a') as f:print(json.dumps(rec,allow_nan=False),file=f)
    print(rec,flush=True)
def outstanding():
    return [read(p) for p in (rt.AREA/'tickets').glob('*.json') if not any(
        (rt.AREA/'events'/(p.stem+s)).exists() for s in ('.allocated','.exit'))]
def owners(lock=GATE):
    ino=lock.stat().st_ino
    return [(int(x[-4]),'->' in x) for s in Path('/proc/locks').read_text().splitlines()
            if 'FLOCK' in s and f':{ino} ' in s for x in [s.split()]]
def roots():
    for pid,birth,pp,script,arg in [(PARENT,1797066467.41,165544,EXT/'ops96/u1_dispatch.py','wait'),
                                    (CONTROLLER,1797171267.89,3336,WATCH/'ops96/w1_entry.py','activate')]:
        p=psutil.Process(pid)
        assert abs(p.create_time()-birth)<.01 and p.ppid()==pp and Path(p.cwd())==ROOT
        assert p.cmdline()==['python','-B','-u',str(script),arg]
        assert p.is_running()
    assert not (STATE/'backfill310.finished').exists()
def identify():
    roots()
    fb=read(FEEDBACK);tickets=outstanding();ls=owners()
    if not ls or ls[0]!=(CONTROLLER,False) or fb['pid']!=CONTROLLER or fb['mode']!='watch' or not fb['armed']:return None
    if not tickets and len(ls)==1 and fb['candidate'] is None:
        p=psutil.Process(PARENT)
        if 'select' not in Path(f'/proc/{PARENT}/wchan').read_text():return None
        return p.pid,'idle_cpu_issuer'
    if len(tickets)!=1 or len(ls)!=2 or not ls[1][1]:return None
    t=tickets[0]
    if t['action']!='X1' or t['parent_pid']!=PARENT or fb['ticket']!=t['key'] or fb['reason']!='extended_deferred_for_core':return None
    if not re.fullmatch('X1-[a-f0-9]{12}',t['key']) or (rt.AREA/'probes'/t['key']).exists():return None
    future.require_pending('X1')
    p=psutil.Process(ls[1][0])
    assert p.ppid()==PARENT and not p.children() and Path(p.cwd())==ROOT
    assert p.cmdline()==[sys.executable,'-B','-u',str(EXT/'ops96/fill_worker.py'),t['key']]
    assert p.pid not in rt.procs() and 'lock' in Path('/proc',str(p.pid),'wchan').read_text()
    return p.pid,t['key']
def resume(fd):
    try:signal.pidfd_send_signal(fd,signal.SIGCONT)
    except ProcessLookupError:pass
@contextlib.contextmanager
def brief(fd,subject,seconds=60):
    # Fail-safe resumes the exact same pidfd on loss of this CPU supervisor.
    r,w=os.pipe()
    guard=os.fork()
    if guard==0:
        os.close(w)
        try:
            select.select([r],[],[],seconds)
            resume(fd)
        finally:os._exit(0)
    os.close(r)
    try:
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        end=time.monotonic()+2
        while psutil.Process(subject).status()!=psutil.STATUS_STOPPED:
            assert time.monotonic()<end
            time.sleep(.01)
        yield
    finally:
        resume(fd);os.close(w);os.waitpid(guard,0)
def record_exit(child):
    rc=child.wait()
    m=rt.manifest('O1')
    rec=dict(key=TOKEN,worker_exit=rc,reported=m.get('status'),run_id=m.get('run_id'))
    assert not EXIT.exists()
    write(EXIT,rec)
    state('exited',**{k:v for k,v in rec.items() if k!='key'},training_exit_code=m.get('training_exit_code'),evaluation_exit_code=m.get('evaluation_exit_code'))
    return rc
def worker_env():
    env=future.worker_env('O1')
    env.update(CUDA_VISIBLE_DEVICES='0',JAX_PLATFORMS='cuda',JAX_PLATFORM_NAME='gpu',OPENBLAS_NUM_THREADS='2',
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONFAULTHANDLER='1')
    return env
def issue(ch,plan,subject):
    who,label=subject;fd=pidfd(who);child=None
    cpu_start=time.monotonic()
    try:
        assert identify()==subject and who not in rt.procs()
        assert not any(f.exists() for f in (TICKET,ALLOC,EXIT))
        assert not select.select([fd],[],[],0)[0]
        with brief(fd,who):
            # A suspended, not-yet-admitted X1 waiter must no longer be queued on flock.
            assert owners()==[(CONTROLLER,False)]
            live=outstanding()
            assert ([t['key'] for t in live]==([] if who==PARENT else [label]))
            new,reason=capacity()
            assert new and new['owners']==plan['owners'] and new['action']=='O1'
            assert read(REG)['qualification_sha256']==sha(rt.PUB/'workers'/TOKEN/'qualified.json')
            ticket=dict(new,git=rt.REVISION,controller_commit=git(EXT,'rev-parse','HEAD'),key=TOKEN,at=now(),
                        parent_pid=os.getpid(),skip=['P1','P2','P3','U1'],floor=0,approval=sha(REG))
            cmd=['taskset','-c','58-63',sys.executable,'-B','-u',str(CODE)]
            with (BASE/'formal-worker.log').open('xb') as out:
                write(TICKET,ticket)
                try:child=sp.Popen(cmd,cwd=ROOT,env=worker_env(),stdout=out,stderr=sp.STDOUT)
                except Exception:
                    write(EXIT,dict(key=TOKEN,worker_exit=None,reported='launch_error',run_id=None))
                    raise
            state('registering',worker=child.pid,held_cpu=label)
            pfd=pidfd(child.pid)
            try:
                deadline=cpu_start+55
                while child.poll() is None and time.monotonic()<deadline:
                    if ALLOC.is_file() and owners()==[(CONTROLLER,False)]:break
                    if ch.fd in select.select([ch.fd,pfd],[],[],max(.01,deadline-time.monotonic()))[0]:
                        list(ch.take())
                if child.poll() is not None:
                    record_exit(child)
                    child=None
                    # Let the original gate regain ownership before re-enabling the waiting issuer.
                    while owners()!=[(CONTROLLER,False)] and time.monotonic()<deadline:
                        if select.select([ch.fd],[],[],max(.01,deadline-time.monotonic()))[0]:list(ch.take())
            finally:os.close(pfd)
    finally:os.close(fd)
    if child is None:return 2
    state('worker_active',worker=child.pid,measured_allocation=ALLOC.is_file(),held_cpu_seconds=round(time.monotonic()-cpu_start,3))
    return record_exit(child)
def arm():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert not any(x.exists() for x in (TICKET,ALLOC,EXIT))
    guard=(BASE/'lane.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    auth=setup('verify');roots()
    ch=Changes()
    for p in (STATE/'jobs',rt.AREA/'events',rt.AREA/'tickets',STATE,FEEDBACK.parent,PUBLIC/'r2/W2'):
        ch.add(p,CLOSE|MOVED)
    last=None
    while True:
        if TICKET.exists() or EXIT.exists() or rt.manifest('O1'):
            state('other_owner_or_spent');return 0
        roots()
        try:
            plan,why=capacity()
            ready=identify() if plan else None
            if plan and ready is None:why='gate_busy'
        except (ValueError,FileNotFoundError,psutil.NoSuchProcess,ProcessLookupError):
            plan=None;ready=None;why='transient_change'
        if ready is not None:
            setup('verify')
            if identify()==ready:return issue(ch,plan,ready)
        if why!=last:
            active=sorted(c for c,m in rt.current().items() if m['status'] in fp.ACTIVE)
            state('waiting',reason=why,active=active,dual_check=auth['diag_sha256']);last=why
        while True:
            changes=list(ch.take())
            if any(i<0 for i,_,_ in changes):raise RuntimeError('lost inotify event')
            if any(n.endswith(('.json','.exit','.allocated','.finished')) for _,_,n in changes):break
if __name__=='__main__':
    assert sys.argv[1:]==['arm']
    try:rc=arm()
    except Exception as exc:
        traceback.print_exc()
        state('blocked',error=type(exc).__name__)
        rc=2
    sys.exit(rc)
