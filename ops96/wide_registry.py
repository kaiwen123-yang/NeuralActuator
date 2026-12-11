"""Local, auditable path reservations for authorized candidate jobs. Never create training exits."""
from pathlib import Path
import os,sys,fcntl
root=Path(os.environ['NA_ROOT'])
kit=Path(os.environ.get('WIDE_KIT',root/'project'))
sys.path.insert(0,str(kit/'server96'))
from common import *
CODES=('P1','U1','U2','O1','X1')
OWNER='wide-qualification-20261212'
def reserve(code,path,phase):
    assert code in CODES and code not in PARENTS and not list((ROOT/'runs').glob(code+'-*'))
    path=Path(path).resolve()
    assert path.is_dir() and path.is_relative_to(ROOT/'wide')
    assert not (PUBLIC/'r2'/code/'manifest.json').exists()
    with (STATE/'wide-registry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        job=STATE/'jobs'/(code+'.json')
        if job.exists():assert read(job).get('owner')==OWNER and read(job)['run_id'] is None
        write(job,dict(code=code,job=JOBS[code][0],phase=phase,status='preparing',owner=OWNER,run_id=None,
              training_path=str(path.relative_to(ROOT)),training_exit_code=None,evaluation_exit_code=None,
              note='Reservation for isolated diagnostic working directory only; no official training started.',at=now()))
        folder=STATE/'wide-registry-originals';folder.mkdir(exist_ok=True)
        for group in (STATE/'group-c635d9e7a9f1.json',STATE/'group-f975fa845e31.json'):
            g=read(group)
            if code not in g['lanes']:
                origin=folder/group.name
                if not origin.exists():origin.write_bytes(group.read_bytes())
                assert g['qualified'] and g['server']==44048
                g['lanes'].append(code)
                write(group,g)
def release(code):
    assert code in CODES
    with (STATE/'wide-registry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=STATE/'jobs'/(code+'.json')
        if not p.exists():return
        m=read(p)
        assert m.get('owner')==OWNER and m['run_id'] is None and m['status']=='preparing'
        assert not any((ROOT/'runs').glob(code+'-*'))
        saved=STATE/'wide-registry-originals'/(code+'-'+str(os.getpid())+'.json')
        assert not saved.exists()
        p.rename(saved)
if __name__=='__main__':
    if sys.argv[1]=='reserve':reserve(sys.argv[2],sys.argv[3],sys.argv[4])
    elif sys.argv[1]=='release':release(sys.argv[2])
