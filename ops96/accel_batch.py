"""Finite one-time ahead-of-time build batch. Never launches any training or mutates a job receipt."""
from common import *
from accel_driver import BASE,OUT,check
from fill_dispatch import pidfd
import fcntl,select,traceback,psutil

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and sys.flags.optimize==0
    stages={}
    with (BASE/'batch.lock').open('a') as singleton:
        fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
        emit(dict(W2='waiting_for_existing_builder'))
        for c in ('W2','O1','X1'):
            try:
                act=c+'-b1'
                if c=='W2':
                    # The first build is already a child of tmux, never duplicate it.
                    done=BASE/act/'build-exit.json'
                    if not done.is_file():
                        p=psutil.Process(388364)
                        assert p.cmdline()[-4:]==[str(BASE/'accel_driver.py'),'W2',act,'build'] and Path(p.cwd())==ROOT
                        fd=pidfd(p.pid)
                        try:select.select([fd],[],[])
                        finally:os.close(fd)
                    assert read(done)['exit_code']==0
                else:
                    check(c)
                    assert not (BASE/act).exists()
                    stages[c]='building'
                    emit(stages)
                    action(c,act,'build')
                check(c)
                stages[c]='reloading'
                emit(stages)
                action(c,act,'recheck')
                sp.run([sys.executable,'-B','-u',str(BASE/'accel_deliver.py'),'certify',c],check=True)
                stages[c]='verified'
            except Exception as e:
                traceback.print_exc();stages[c]='not published: '+type(e).__name__
            emit(stages)
        emit(stages,True)
def action(c,act,stage):
    with (BASE/(act+'-'+stage+'.log')).open('xb') as f:
        sp.run([sys.executable,'-B','-u',str(BASE/'accel_driver.py'),c,act,stage],stdout=f,stderr=sp.STDOUT,check=True)
def emit(stages,ended=False):
    write(OUT/'builds.json',dict(at=now(),ended=ended,results=stages,training_updates=0,pid=os.getpid()))
    print(now(),stages,flush=True)
if __name__=='__main__':run()
