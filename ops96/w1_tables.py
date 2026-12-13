"""Transfer the supplementary CPU analysis lock to the parent-aware code only when idle."""
from cpu_shared import *
import psutil,select,signal
from fill_dispatch import pidfd
import cpu_reports as mod
from w1_parent import released,PUB
OLD=187692

def check():
    p=psutil.Process(OLD)
    assert p.ppid()==3336 and abs(p.create_time()-1797074050.92)<.01
    assert p.cmdline()==['python','-B','-u',str(ROOT/'kits/fill-b3a359f68bb8/ops96/cpu_reports.py'),'listen']
    assert Path(p.cwd())==ROOT and p.nice()==18 and p.cpu_affinity()==list(range(88,94))
    assert str(ROOT/'tmp/cpu-worker-analysis.lock') in {f.path for f in p.open_files()}
    env=p.environ()
    assert env['JAX_PLATFORMS']=='cpu' and env['CUDA_VISIBLE_DEVICES']==''
    assert len(p.children())==6
    for v in [p,*p.children()]:
        assert v.status()==psutil.STATUS_SLEEPING and v.environ()['CUDA_VISIBLE_DEVICES']==''
    assert read(OUT/'analysis.json')['pid']==p.pid and not read(OUT/'analysis.json')['errors']
    assert not END.exists()

def run():
    tool=mod.REVISION=setup()
    for c in ('W2','W4'):released(c,read(PUBLIC/'r0/jobs.json'))
    assert read(PUB/'activation.json')['git']==tool
    assert len(mod.tasks(force=True))==8
    with exclusive('analysis-transfer'):
        fd=pidfd(OLD)
        try:
            check()
            signal.pidfd_send_signal(fd,signal.SIGINT)
            assert select.select([fd],[],[],30)[0]
        finally:os.close(fd)
        with exclusive('analysis'):
            write(PUB/'tables.json',dict(at=now(),pid=os.getpid(),git=tool,previous_cpu_pid=OLD,gpu_work=False))
            mod.listen(tool)

if __name__=='__main__':run()
