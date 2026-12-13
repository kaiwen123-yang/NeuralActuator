"""Install the D54 CPU admission listener only after a full, quiet six-job snapshot."""
from common import *
import contextlib,fcntl,select,signal,time
from admission_flow import full,note
from w1_lanes import WithPayload as Flow,start_check,PIDS,PUB as LOG,rt,g
g.PRESET=PIDS
g.FIRST=datetime.fromisoformat('2026-12-13T21:15:07+08:00').timestamp()

OLD=271786
OLD_REV='21d9c1869a6402b354eee9ece6eddf1a25e16d7b'
GATE=STATE/'successor-registration.lock'
GUARD=STATE/'throughput-feedback.lock'

def verify_previous():
    p=g.psutil.Process(OLD)
    old=ROOT/'kits'/('fill-'+OLD_REV[:12])
    assert p.ppid()==3336 and abs(p.create_time()-1797084567.19)<.01
    assert p.cmdline()==['python','-B','-u',str(old/'ops96/activate_flow.py')]
    assert p.nice()==18 and p.cpu_affinity()==[86,87] and Path(p.cwd())==ROOT
    env=p.environ()
    assert env.get('CUDA_VISIBLE_DEVICES')=='' and env.get('JAX_PLATFORMS')=='cpu'
    assert p.status()==g.psutil.STATUS_SLEEPING and not p.children() and OLD not in rt.procs()
    assert 'select' in Path('/proc',str(OLD),'wchan').read_text()
    assert {str(GATE),str(GUARD)}<={f.path for f in p.open_files()}
    assert not g.outstanding(rt.AREA)
    previous=read(g.PUB/'feedback.json')
    assert previous['pid']==OLD and previous['armed'] and previous['mode']=='watch'
    assert previous['reason'] in ('steady','building_baseline') and previous['candidate'] is None
    assert previous['git']==OLD_REV and previous['controller']==g.CTRL
    assert set(previous['tracks'])==set(g.PRESET) and all(previous['tracks'].values())
    assert time.time()-datetime.fromisoformat(previous['at']).timestamp()<180
    return previous

def run():
    assert not sys.flags.optimize and not git(Path(__file__).resolve().parents[1],'status','--porcelain')
    checks=read(LOG/'checks.json')
    assert checks['git']==g.HERE_GIT and checks['cpu_only'] and len(checks['checks'])>=16 and checks['parent_reviewed']==['W2','W4']
    assert not (LOG/'activation.json').exists()
    with contextlib.ExitStack() as stack:
        single=stack.enter_context((ROOT/'tmp'/'payload-upgrade.lock').open('a'))
        fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
        supervisor=start_check()
        assert checks['supervisor']==supervisor
        old_fd=g.pidfd(OLD);stack.callback(os.close,old_fd)
        fd=g.pidfd(supervisor);stack.callback(os.close,fd)
        guard=stack.enter_context(GUARD.open('a'))
        handle=stack.enter_context(GATE.open('a'))
        client=Flow(g.Lease(handle),supervisor)
        stack.callback(os.close,client.ch.fd)
        active,changing=client.snapshot()
        assert not changing and set(active)==set(g.PRESET)
        # Decode the TensorBoard files before touching the old listener.
        snap=g.sample(active,client.cfg,g.FIRST)
        assert all(snap.values()) and min(v['ts'] for v in snap.values())>time.time()-g.SILENCE
        assert supervisor==start_check()
        previous=verify_previous()
        assert all(previous['tracks'][k]['run']==v['run'] for k,v in snap.items())
        assert not select.select([old_fd,fd],[],[],0)[0]
        # Keep failed pre-switch checks retryable without replacing receipts.
        if (LOG/'previous.json').exists():
            archived=read(LOG/'previous.json')
            assert archived['pid']==OLD and archived['git']==OLD_REV
        else:write(LOG/'previous.json',previous)
        before=sorted(rt.procs())
        verify_previous()
        # Only the identified CPU leaf. No process group, trainer, dispatcher
        # or MPS client is signalled. Closing this observer always frees its lock.
        signal.pidfd_send_signal(old_fd,signal.SIGINT)
        assert select.select([old_fd],[],[],15)[0]
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not g.outstanding(rt.AREA)
        client.lease.arm()
        try:
            assert client.lease.locked and before==sorted(rt.procs())
            assert start_check()==supervisor
            client.tick()
            assert client.lease.locked and read(LOG/'admission.json')['resources']['slots']==0
            write(LOG/'activation.json',dict(at=now(),pid=os.getpid(),previous_cpu_pid=OLD,
                git=g.HERE_GIT,supervisor=supervisor,controller=g.CTRL,upstream=REV,
                owners=g.PRESET,gpu_processes_unchanged=True,armed=True,
                baseline=snap,baseline_ready=full(client.baseline),checks_sha256=sha(LOG/'checks.json')))
            note('armed',pid=os.getpid(),supervisor=supervisor,owners=g.PRESET)
            client.loop(fd)
        finally:
            client.lease.release()
            client.emit('open','observer_exit',{})

if __name__=='__main__':run()
