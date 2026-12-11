"""Join only jobs that failed before worktree creation; preserve every previous receipt."""
from pathlib import Path
import sys,os,fcntl,select,shutil,traceback,psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server96'))
from common import *
import cohort
from signals96 import Changes,CLOSE,MOVED
from measure import procs

_original_control=cohort.mps
def serialized_control(query):
    with (STATE/'private-mps-ui.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        return _original_control(query)
if not getattr(_original_control,'serialized',False):
    cohort.mps=serialized_control

def pidfd(pid):
    if hasattr(os,'pidfd_open'):return os.pidfd_open(pid)
    import ctypes,platform,re
    assert platform.machine()=='x86_64'
    header=Path('/usr/include/x86_64-linux-gnu/asm/unistd_64.h').read_text()
    number=int(re.search(r'(?m)^#define __NR_pidfd_open\s+(\d+)',header)[1])
    fd=ctypes.CDLL(None,use_errno=True).syscall(number,int(pid),0)
    if fd<0:raise OSError(ctypes.get_errno(),'pidfd_open')
    return fd

def validate_failed(code):
    before=read(STATE/'jobs'/(code+'.json'))
    assert before==read(PUBLIC/'r2'/code/'manifest.json')
    assert before['status']=='failed' and before['failure_type']=='CalledProcessError'
    assert not before['run_id'] and before['training_exit_code'] is None
    assert not list((ROOT/'runs').glob(code+'-*'))
    error=(STATE/(code+'-first-error.txt')).read_text()
    assert 'get_server_list' in error and 'nvidia-cuda-mps-control' in error
    return before

def join(first):
    import secrets
    from qualify import verify
    with (STATE/'recover-before-start.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev=read(STATE/('group-'+first+'.json'))
        assert prev['qualified'] and prev['cohort']==first
        assert psutil.pid_exists(prev['coordinator_pid'])
        original_fd=pidfd(prev['coordinator_pid'])
        assert read(STATE/'jobs/F2.json')['status']=='training'
        assert read(STATE/'jobs/W1.json')['status']=='training'
        assert cohort.servers()=={prev['server']}
        checked=verify(STATE/'admit1.json')
        assert checked['qualified'] and checked['checks']==prev['checks']
        assert checked['measured_speed_ratio']==prev['measured_speed_ratio']
        cohort.confirm_resources(prev)
        jobs={};slots=('S1','F1')
        old={c:validate_failed(c) for c in slots}
        cid=secrets.token_hex(6)
        group=dict(prev,cohort=cid,at=now(),joining=first,coordinator_pid=os.getpid(),commit=git(KIT,'rev-parse','HEAD'))
        write(STATE/('group-'+cid+'.json'),group)
        out=PUBLIC/'parallel'/first
        for code in slots:
            write(out/(code+'-before-training.json'),old[code])
        write(out/'join.json',dict(at=now(),cohort=cid,commit=group['commit'],jobs=list(slots),
              reason='Concurrent control queries failed before either author process existed. Serialize control access.'))
        for code in slots:
            fraction,affinity=cohort.PROFILES[code]
            assert validate_failed(code)==old[code]
            receipt=STATE/'jobs'/(code+'.json')
            backup=STATE/(first+'-'+code+'-before-training.json')
            assert not backup.exists()
            receipt.rename(backup)
            env=dict(os.environ,NA96_LANE=code,NA96_COHORT=cid,XLA_PYTHON_CLIENT_PREALLOCATE='true',
                     XLA_CLIENT_MEM_FRACTION=str(fraction),JAX_COMPILATION_CACHE_DIR=str(ROOT/'cache'/('formal-'+code)))
            cmd=['taskset','-c',affinity,sys.executable,'-B',str(Path(__file__).resolve()),'--worker',code]
            with (ROOT/'logs'/(cid+'-'+code+'.log')).open('xb') as log:
                jobs[code]=sp.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=sp.STDOUT)
            print(now(),code,jobs[code].pid)
            # Make the next worker wait for its predecessor's training subprocess.
            changed=Changes()
            changed.add(STATE/'jobs',MOVED|CLOSE)
            procfd=pidfd(jobs[code].pid)
            while True:
                if receipt.exists() and read(receipt)['status']!='preparing':break
                events=select.select([changed.fd,procfd],[],[])[0]
                if procfd in events:break
                list(changed.take())
            os.close(procfd)
            if not receipt.exists():write(receipt,old[code])
        results={code:p.wait() for code,p in jobs.items()}
        write(out/'joined-workers.json',dict(at=now(),result=results))
        # Do not retire the shared project service while its first owner still needs it.
        select.select([original_fd],[],[])
        os.close(original_fd)
        if (ROOT/'mps/pipe/control').is_socket() and cohort.servers()=={group['server']}:
            assert not cohort.client_ids(group['server'])
            print(cohort.mps('quit'))
        write(out/'joined-drained.json',dict(at=now(),operation='all clients exited'))
        return int(any(results.values()))

if __name__=='__main__':
    if sys.argv[1]=='--worker':
        from queue96 import schedule
        sys.exit(schedule(only=sys.argv[2]))
    sys.exit(join(sys.argv[1]))
