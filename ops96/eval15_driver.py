"""One-shot GPU cache reload for four live jobs. No scheduler changes, no extra training."""
from common import *
from measure import procs,check_free
import fill_runtime as rt,fill_policy as fp
from future_env import FREEZE,DIGEST
from mix_gate import outstanding
from w1_lanes import snapshot
import time,psutil,fcntl,tempfile
BASE=ROOT/'eval15'
OUT=PUBLIC/'parallel/compile-20261215'
LIVE={'W2':422913,'W4':383014,'S1':336007,'U2':70067}
def check():
    assert sys.flags.optimize==0 and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert sha(FREEZE)==DIGEST and sha(PUBLIC/'r0/jobs.json')==read(STATE/'gate.json')['jobs']
    source_ok()
    tasks,hw,used=snapshot()
    budget=fp.budget(tasks,hw,used,False)
    assert set(used)==set(LIVE) and set(procs())==set(LIVE.values())|{68876}
    assert not any(m['status'] in ('evaluating','preparing') for m in tasks.values())
    for c,n in LIVE.items():
        assert tasks[c]['status']=='training' and Path(psutil.Process(n).cwd())==ROOT/tasks[c]['training_path']
    assert budget['available_mib']>=12771+fp.RESERVE and hw['free_mib']>12771+fp.RESERVE
    assert hw['anon_mib']<45000 and hw['disk_free_gib']>80
    assert read(STATE/'jobs/O1.json')['status']==read(STATE/'jobs/W3.json')['status']=='pending'
    assert read(PUBLIC/'parallel/o1-20261215/admission.json')['mode']=='waiting'
    p=outstanding(rt.AREA)
    if p:
        assert len(p)==1 and p[0]['action']=='X1'
        fb=read(PUBLIC/'parallel/mixing-20261212/feedback.json')
        assert fb['reason']=='extended_deferred_for_core' and fb['ticket']==p[0]['key'] and fb['armed']
        assert not (rt.AREA/'probes'/p[0]['key']).exists()
    return budget
def once(c):
    assert c in ('W2','O1')
    with (BASE/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=check()
        assert not (OUT/(c+'-loaded.json')).exists()
        work=Path(tempfile.mkdtemp(prefix=c+'-',dir=BASE))
        cache=work/'cache';cache.mkdir(mode=0o700)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',JAX_PLATFORM_NAME='gpu',JAX_PLATFORMS='cuda',
                XLA_CLIENT_MEM_FRACTION='0.12',XLA_PYTHON_CLIENT_PREALLOCATE='false',
                JAX_COMPILATION_CACHE_DIR=str(cache),NA96_EXPECTED_MJX='3.10.0',
                OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        env['PYTHONPATH']=str(ROOT/'s1-investigation/versions/paper310')+':'+env['PYTHONPATH']
        assert not any(k.startswith('CUDA_MPS_') for k in env)
        peers=set(procs());start=time.monotonic()
        with (work/'log').open('xb') as log:
            worker=sp.Popen([sys.executable,'-uB',str(BASE/'eval15_warm.py'),c,str(work)],env=env,cwd=work,stdout=log,stderr=sp.STDOUT)
            proc=psutil.Process(worker.pid)
            peak=0;rss=0;low=1e6;changed=False
            while worker.poll() is None:
                used=procs();hw=check_free()
                changed|=set(used)-{worker.pid}!=peers
                peak=max(peak,(used.get(worker.pid) or 0)/2**20);low=min(low,hw['free_mib'])
                try:rss=max(rss,proc.memory_info().rss/2**20)
                except psutil.NoSuchProcess:pass
                time.sleep(.2)
        summary=dict(at=now(),code=c,stage=work.name,exit_code=worker.returncode,seconds=round(time.monotonic()-start,3),
             peak_mib=peak,min_free_mib=low,rss_mib=round(rss,1),peers_changed=changed,initial=before,
             checker_sha256=sha(BASE/'eval15_keys.py'),warm_sha256=sha(BASE/'eval15_warm.py'),driver_sha256=sha(__file__))
        write(work/'exit.json',summary);print(summary,flush=True)
        if worker.returncode:
            print((work/'log').read_text(errors='replace')[-1450:]);raise SystemExit(1)
        assert not changed and set(procs())==peers and 0<peak<=12771 and low>fp.RESERVE
        doc=read(work/'verified.json')
        assert all(r['loaded'] for r in doc['records']) and doc['training_steps']==doc['scored_tasks']==0
        assert not any(b in (work/'log').read_text(errors='replace') for b in ['RESOURCE_EXHAUSTED','out of memory','CUDA_ERROR'])
        summary['reload']=doc
        write(OUT/(c+'-loaded.json'),summary)
        print([(r['phase'],r['reload_s'],r['original_compile_s'])for r in doc['records']])
        source_ok()
if __name__=='__main__':
    if sys.argv[1:]==['status']:print(check())
    else:once(sys.argv[1])
