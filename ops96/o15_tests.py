"""Run negative receipt tests, exercise kernel lock handoff on private fixtures only, never touch a real PID."""
from o15_lane import *
from o15_resource import KEY,validate_resource
from o15_guard import validate
from copy import deepcopy
import tempfile
def offline_lock():
    with tempfile.TemporaryDirectory(dir=BASE) as folder:
        gate=Path(folder)/'fixture.lock'
        with gate.open('a') as h:
            fcntl.flock(h,fcntl.LOCK_EX)
            child=sp.Popen([sys.executable,'-B','-c',
                    "import sys,fcntl;f=open(sys.argv[1],'a');fcntl.flock(f,fcntl.LOCK_EX);print('done')",str(gate)],stdout=sp.PIPE)
            fd=pidfd(child.pid)
            try:
                deadline=time.monotonic()+5
                while owners(gate)!=[(os.getpid(),False),(child.pid,True)]:
                    assert child.poll() is None and time.monotonic()<deadline
                    time.sleep(.01)
                with brief(fd,child.pid,6):
                    assert owners(gate)==[(os.getpid(),False)],owners(gate)
                    fcntl.flock(h,fcntl.LOCK_UN)
                    with gate.open('a') as replacement:
                        fcntl.flock(replacement,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        assert owners(gate)==[(os.getpid(),False)]
                    fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                deadline=time.monotonic()+3
                while owners(gate)!=[(os.getpid(),False),(child.pid,True)]:
                    assert time.monotonic()<deadline
                    time.sleep(.01)
            finally:
                fcntl.flock(h,fcntl.LOCK_UN);resume(fd);os.close(fd)
            assert child.communicate(timeout=4)[0].strip()==b'done' and child.returncode==0
        p=sp.Popen([sys.executable,'-B','-c',"import sys;sys.stdin.buffer.read(1)"],stdin=sp.PIPE)
        fd=pidfd(p.pid)
        try:
            with brief(fd,p.pid,.25):
                end=time.monotonic()+2
                while psutil.Process(p.pid).status()==psutil.STATUS_STOPPED:
                    assert time.monotonic()<end
                    time.sleep(.02)
                assert p.poll() is None
        finally:
            resume(fd);os.close(fd);p.communicate(input=b'x',timeout=3)
        assert p.returncode==0
def main():
    roots();proof=dual()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert not any(f.exists() for f in (TICKET,EXIT,ALLOC))
    checks=[]
    def check(label,condition):
        assert condition,label
        checks.append(label)
    jobs=rt.current()
    check('four running, held',allowed_status(jobs)=='four_active' and capacity()==(None,'four_active'))
    spare=deepcopy(jobs);spare['U2']['status']='complete'
    check('natural vacancy',allowed_status(spare)=='eligible')
    race=deepcopy(spare);race['W2']['status']='complete'
    check('W3 first',allowed_status(race)=='W3_first')
    for phase in ['preparing','evaluating']:
        race['W3']={'status':phase};check('no '+phase,allowed_status(race)=='transition')
    race['W3']={'status':'training'};check('W3 established',allowed_status(race)=='eligible')
    race['X1']={'status':'training'};check('other lane',allowed_status(race)=='other_active')
    for c in ['S1','W4','U2']:
        t=deepcopy(jobs);t[c].update(status='complete',training_exit_code=0)
        hardware=rt.check_free();used=rt.identify(jobs);hardware['free_mib']+=used.pop(c)
        snap=fp.plan(t,hardware,used,False,False,{'U1','P1','P2','P3'},0,False,True,True)
        check('original plan after '+c,snap['action']=='O1' and snap['cost_mib']==COST and snap['available_mib']>=COST+12000)
    x=read(rt.PUB/'workers'/KEY/'public-resource.json')
    rc=read(rt.PUB/'workers'/KEY/'resources.json')
    validate_resource(x,rc)
    for k,bad in [('backend','cpu'),('grad_finite',False),('accepted',False),('batch',8),('max_param_delta',0),('skip_delta',1),('effective',False),('ema_finite',False),('batch_sha256','invalid')]:
        y=deepcopy(x);y['updates'][4][k]=bad
        try:validate_resource(y,rc)
        except AssertionError:checks.append('reject '+k)
        else:raise AssertionError(k)
    for k,bad in [('min_free_mib',11999),('process_mib',12772),('other_mib',100)]:
        r=deepcopy(rc);r['peaks']['320'][k]=bad
        try:validate_resource(x,r)
        except AssertionError:checks.append('reject '+k)
        else:raise AssertionError(k)
    check('explicit independent diagnostics',proof['formal_parent'] is None and proof['formal_seed']==1 and not proof['strict_random_shortcut_passed'])
    offline_lock()
    check('private lock release and watchdog',True)
    check('no real launch',not any(f.exists() for f in (TICKET,EXIT,ALLOC)))
    print(checks)
    write(OUT/'tests.json',dict(at=now(),passed=checks,gpu_work=False,production_signals=False,actual_training_runs=0))
if __name__=='__main__':main()
