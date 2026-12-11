"""Diagnostic only. Keep one state, executable cache, MJX model and sampler per job."""
from common import *
import time, resource, numpy as np, yaml, jax
job=sys.argv[1]
jax.config.update('jax_compilation_cache_dir',str(ROOT/'cache'/'diagnostics'/job))
assert job in ('weight_all','force_sensor')
dest=Path.cwd()
sys.path.insert(0,str(dest))
import train_actuator_diffsim as trainer
cfg=yaml.safe_load(Path('configs',job+'.yaml').read_text())
assert (cfg['curriculum_steps'],cfg['curriculum_epochs'],cfg['rollout_steps'])==([128,256],[2000,5000],320)
assert cfg['batch_size']==(16 if job=='weight_all' else 32)
device=jax.devices()[0]
assert jax.default_backend()=='gpu' and device.platform=='gpu'
results=[]
def phase(s):
    f=dest/'phase.tmp'
    f.write_text(str(s))
    f.replace(dest/'phase')
def log(**kw):
    with (dest/'events.jsonl').open('a') as out:
        print(json.dumps(dict(at=now(),pid=os.getpid(),**kw),allow_nan=False),file=out)
class Windows:
    def __init__(self,it,*a,**kw):
        assert len(it)==cfg['epochs'] and kw['desc']=='Training'
    def set_postfix(self,*a,**kw): pass
    def __iter__(self):
        for h,e in ((128,1),(256,2001),(320,5001)):
            phase(h)
            log(event='enter',window=h,diagnostic_index=e)
            start=len(results)
            for offset in range(1,225):
                index=e-1+offset
                if index%10==0:continue
                yield index
                assert results[-1]['window']==h
                if sum(r['accepted'] for r in results[start:])>=2:break
                if int(results[-1]['notfinite_count'])>=200:break
            accepted=[r for r in results[start:] if r['accepted']]
            assert len(accepted)==2, 'No pair of finite parameter updates at window '+str(h)
            jax.block_until_ready(trainer._EMA_PARAMS)
            log(event='complete',window=h,attempts=len(results)-start,accepted=len(accepted))
        raise Finished
class Finished(Exception):pass
class JaxProxy:
    def __getattr__(self,k):return getattr(jax,k)
    def jit(self,fn,*a,**kw):
        original=jax.jit(fn,*a,**kw)
        if fn.__name__!='train_step':return original
        executables={}
        def update(*args):
            state=args[0]
            b,h=args[4].shape[:2]
            assert b==cfg['batch_size'] and h==int((dest/'phase').read_text())
            jax.block_until_ready(args)
            assert all(x.device.platform=='gpu' for x in jax.tree.leaves(state.params))
            repeat=1+sum(r['window']==h for r in results)
            info=dict(window=h,batch=b,repeat=repeat,step_before=int(state.step),backend=jax.default_backend())
            if h not in executables:
                start=time.perf_counter()
                lowered=original.lower(*args)
                stop=time.perf_counter()
                executables[h]=lowered.compile()
                done=time.perf_counter()
                info.update(lower_s=stop-start,xla_compile_s=done-stop)
                stats=executables[h].memory_analysis()
                if stats:info['xla_temp_bytes']=int(stats.temp_size_in_bytes)
                log(event='compiled',**info)
            t=time.perf_counter()
            result=executables[h](*args)
            jax.block_until_ready(result)
            elapsed=time.perf_counter()-t
            new,loss,aux=result
            leaves=jax.tree.leaves(jax.device_get((new.params,new.opt_state,loss,aux)))
            finite=all(np.isfinite(x).all() for x in leaves)
            delta=max(float(np.max(np.abs(x-y))) for x,y in zip(jax.tree.leaves(jax.device_get(state.params)),jax.tree.leaves(jax.device_get(new.params))))
            info.update(update_s=elapsed,step_after=int(new.step),loss=float(loss) if np.isfinite(loss) else None,
                finite=bool(finite),max_param_delta=delta if np.isfinite(delta) else None,
                peak_allocator_bytes=device.memory_stats().get('peak_bytes_in_use'),rss_high_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            grad_finite=bool(new.opt_state.last_finite)
            info.update(grad_finite=grad_finite,accepted=bool(finite and delta>0 and grad_finite),
                notfinite_count=int(new.opt_state.notfinite_count),total_notfinite=int(new.opt_state.total_notfinite),
                x64=bool(jax.config.jax_enable_x64),nan_in_outputs=any(bool(np.isnan(x).any()) for x in leaves))
            log(event='synchronized',**info)
            assert int(new.step)==int(state.step)+1 and np.isfinite(delta)
            assert grad_finite or delta==0, 'unexpected change on a rejected step'
            results.append(info)
            write(dest/'updates.json',results)
            return result
        return update

if __name__=='__main__':
    log(event='gpu',gpu=device.device_kind,job=job,config_sha256=sha(Path('configs',job+'.yaml')))
    trainer.tqdm=Windows
    trainer.jax=JaxProxy()
    sys.argv=['train_actuator_diffsim.py','--train_config','configs/'+job+'.yaml','--seed','0',
              '--log_dir','diagnostic-logs','--model_out','diagnostic-outputs/params.pkl']
    try:trainer.main()
    except Finished:
        assert [r['window'] for r in results if r['accepted']]==[128,128,256,256,320,320]
        assert [r['step_after'] for r in results]==list(range(1,len(results)+1))
        log(event='passed',updates=len(results))
        write(dest/'passed.json',dict(at=now(),job=job,process=os.getpid(),updates=results))
    else:raise RuntimeError('Unexpected end of diagnostic')
