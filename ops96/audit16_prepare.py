"""Bounded cache preparation using the existing idle-memory and admission interlock, no live writes."""
from audit16_capture import *
import eval15_driver as guard
import time,fcntl,psutil,tempfile
def once(c,phase):
    assert c in ('W2','W4') and phase in ('build','verify')
    with (guard.BASE/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=guard.check()
        task=psutil.Process(guard.LIVE[c]);m=getread(c)
        target=ROOT/'backfill-mjx310/probes'/m['admission']/'cache'
        assert task.environ()['JAX_COMPILATION_CACHE_DIR']==str(target)
        assert m['environment_sha256']==guard.DIGEST
        initial={f.name:sha(f) for f in target.glob('jit_*-cache')}
        assert all('jit_train_step' not in name or (target/name).is_file() for name in initial)
        assert not (OUT/f'{c}-{phase}.json').exists()
        if phase=='build':
            folder=Path(tempfile.mkdtemp(prefix='finish-'+c+'-',dir=WORK))
        else:
            base=read(OUT/f'{c}-build.json');folder=WORK/base['stage']
            assert base['exit_code']==0 and base['pid_stable'] and base['source_sha256']==sha(WORK/'audit16_warm.py')
            assert read(folder/'build/receipt.json')==base['graph']
        assert folder.parent==WORK and folder.resolve()==folder
        work=folder/phase;work.mkdir(mode=0o700)
        cache=work/'cache';cache.mkdir(mode=0o700)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',JAX_PLATFORM_NAME='gpu',JAX_PLATFORMS='cuda',
              XLA_CLIENT_MEM_FRACTION='0.06',XLA_PYTHON_CLIENT_PREALLOCATE='false',
              JAX_COMPILATION_CACHE_DIR=str(cache),NA96_EXPECTED_MJX='3.10.0')
        assert not any(k.startswith('CUDA_MPS_') or k in ('JAX_ENABLE_X64','XLA_FLAGS') for k in env)
        peers=set(guard.procs());start=time.monotonic()
        with (work/'log').open('xb') as log:
            worker=sp.Popen([sys.executable,'-uB',str(WORK/'audit16_warm.py'),str(work),c,phase],env=env,cwd=work,stdout=log,stderr=sp.STDOUT)
            peak=0;low=1e6;stable=True
            while worker.poll() is None:
                used=guard.procs();hw=guard.check_free()
                stable&=set(used)-{worker.pid}==peers
                peak=max(peak,(used.get(worker.pid) or 0)/2**20);low=min(low,hw['free_mib'])
                time.sleep(.2)
        report=dict(at=now(),code=c,phase=phase,stage=folder.name,exit_code=worker.returncode,seconds=time.monotonic()-start,
             peak_mib=peak,min_free_mib=low,pid_stable=stable,initial=before,cache_before=initial,
             source_sha256=sha(WORK/'audit16_warm.py'),driver_sha256=sha(__file__),keys_sha256=sha(guard.BASE/'eval15_keys.py'))
        write(work/'exit.json',report)
        print(c,phase,'rc',worker.returncode,'peak',peak,'free',low,'seconds',report['seconds'],flush=True)
        if worker.returncode:
            print((work/'log').read_text(errors='replace')[-1100:]);raise SystemExit(1)
        guard.check()
        assert stable and set(guard.procs())==peers and 0<peak<6100 and low>guard.fp.RESERVE
        assert initial=={f.name:sha(f) for f in target.glob('jit_*-cache')}
        assert not any(v in (work/'log').read_text(errors='replace') for v in ['RESOURCE_EXHAUSTED','out of memory','CUDA_ERROR'])
        v=read(work/'receipt.json');assert v['steps']==v['trajectories']==0
        print('graph',v['compile_or_load_s'],'existing',v.get('exists_at_target'),flush=True)
        write(OUT/f'{c}-{phase}.json',dict(report,graph=v))
if __name__=='__main__':once(sys.argv[1],sys.argv[2])
