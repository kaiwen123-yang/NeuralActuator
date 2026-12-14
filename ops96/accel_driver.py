"""Private D54 build process. No access to a production MPS server. No training launcher."""
from common import *
import os,fcntl,psutil,tempfile,shutil,time,re
import fill_runtime as rt,fill_policy as fp,future_env as env310
from w1_lanes import snapshot,package
from mix_gate import outstanding
from cpu_cache import safe
from measure import check_free,procs
BASE=ROOT/'accel14'
OUT=PUBLIC/'parallel/accelerate-20261214'
LIVE={'W4':383014,'P3':373606,'S1':336007,'U1':166501,'F1':68857,'U2':70067}
def check(c):
    assert sys.flags.optimize==0 and os.environ['CUDA_VISIBLE_DEVICES']=='' and not any(k.startswith('CUDA_MPS_') for k in os.environ)
    ms,hw,use=snapshot();budget=fp.budget(ms,hw,use,False)
    assert set(LIVE)==set(use) and not outstanding(rt.AREA) and not budget['slots']
    assert budget['available_mib']>=fp.RESERVE+2300 and hw['free_mib']>fp.RESERVE+3000
    assert hw['anon_mib']<44000 and hw['disk_free_gib']>80 and sha(STATE/'freeze.txt')==env310.ORIGINAL
    assert set(procs())==set(LIVE.values())|{68876}
    for key,pid in LIVE.items():
        assert ms[key]['status']=='training' and Path(psutil.Process(pid).cwd())==ROOT/ms[key]['training_path']
        assert not (ROOT/'runs'/ms[key]['run_id']/'console.log').read_bytes()[-160:].rstrip().endswith(b'Done.')
    if c=='W2':package(c)
    elif c!='S1':env310.require_pending(c)
    return ms,budget
def main(c,folder,stage):
    assert c in ['S1','O1','W2','X1'] and stage in ('build','recheck')
    with (BASE/'compiler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks,b=check(c)
        work=BASE/folder;assert work.parent==BASE and work.resolve()==work and work.name.startswith(c+'-')
        cache=work/'cache'
        if stage=='build':
            work.mkdir(mode=0o700);cache.mkdir(mode=0o700)
            if c=='S1':
                m=tasks[c];src=rt.AREA/'probes'/m['admission']/'cache';safe(src)
                assert Path(psutil.Process(LIVE[c]).environ()['JAX_COMPILATION_CACHE_DIR'])==src
                f,=src.glob('jit_train_step-f60673e356bb*-cache')
                assert f.resolve()==f and f.stat().st_nlink==1 and sha(f).startswith('c65cbe1e08')
                g,=src.glob('jit_train_step-9756a5761ddb*-cache')
                assert g.resolve()==g and sha(g).startswith('533bb1f7bb')
                shutil.copyfile(g,cache/g.name)
                shutil.copyfile(f,cache/f.name)
                assert sha(f)==sha(cache/f.name)
        if c!='S1' and stage=='recheck':
            from accel_native import cache_file
            staged=work/'shadow'
            staged.mkdir(mode=0o700)
            for row in read(work/'build/result.json')['records']:
                f=cache/row['cache_file']
                assert f.is_file() and f.resolve()==f and sha(f)==row['sha256']
                target=cache_file(work/'inputs'/f.name.removesuffix('-cache'),staged)
                assert not os.path.lexists(staged/target)
                shutil.copyfile(f,staged/target)
                assert sha(staged/target)==row['sha256']
            cache=staged
        physical=cache
        if c=='S1':
            cache=rt.AREA/'probes'/tasks[c]['admission']/'cache'
            assert Path(psutil.Process(LIVE[c]).environ()['JAX_COMPILATION_CACHE_DIR'])==cache
        safe(cache);safe(physical)
        guards={f.name:sha(f) for f in cache.glob('jit_*-cache')}
        assert not (work/stage).exists()
        py=env310.worker_env(c)
        py.update(JAX_PLATFORMS='cuda',JAX_PLATFORM_NAME='gpu',CUDA_VISIBLE_DEVICES='0',
             XLA_CLIENT_MEM_FRACTION=str(tasks['S1']['allocation_fraction'] if c=='S1' else fp.FRACTIONS[c]),XLA_PYTHON_CLIENT_PREALLOCATE='false',
             JAX_COMPILATION_CACHE_DIR=str(cache),OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
             OMP_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2')
        assert not any(k.startswith('CUDA_MPS_') for k in py)
        cmd=[sys.executable,'-B','-u',str(BASE/'accel_compile.py'),c,str(work),stage]
        before=sorted(procs());start=time.monotonic()
        with (work/(stage+'.log')).open('xb') as log:
            proc=sp.Popen(cmd,env=py,cwd=work,stdout=log,stderr=sp.STDOUT)
            peak=0;low=1e6;rss=0;peer_change=False
            while proc.poll() is None:
                used=procs();hw=check_free()
                peak=max(peak,(used.get(proc.pid) or 0)/2**20);low=min(low,hw['free_mib'])
                peer_change|=sorted(set(used)-{proc.pid})!=before
                try:rss=max(rss,psutil.Process(proc.pid).memory_info().rss/2**20)
                except psutil.NoSuchProcess:pass
                time.sleep(.5)
            rc=proc.wait()
        result=dict(code=c,stage=stage,at=now(),pid=proc.pid,exit_code=rc,seconds=round(time.monotonic()-start,2),peak_mib=peak,
                  free_min_mib=low,rss_mib=round(rss,1),peers_changed=peer_change,gpu_updates=0,tool=sha(BASE/'accel_compile.py'))
        write(work/(stage+'-exit.json'),result)
        print(result,flush=True)
        if rc:print((work/(stage+'.log')).read_text(errors='replace')[-1620:]);raise SystemExit(1)
        assert all(sha(cache/n)==k for n,k in guards.items())
        assert not any(v in (work/(stage+'.log')).read_text(errors='replace') for v in ('RESOURCE_EXHAUSTED','out of memory',"Can't reduce memory use below"))
        assert not peer_change and low>fp.RESERVE and 0<peak<=b['available_mib']-fp.RESERVE
        data=read(work/stage/'result.json')
        assert data['training_updates']==0
        print(data['records'],flush=True)
        check(c)
if __name__=='__main__':main(*sys.argv[1:])
