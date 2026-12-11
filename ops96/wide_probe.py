"""Accelerator-only qualification. CWD is a fresh diagnostic directory, never a formal run."""
from pathlib import Path
import os,sys
root=Path(os.environ['NA_ROOT']).resolve()
kit=Path(os.environ.get('WIDE_KIT',root/'project')).resolve()
sys.path.insert(0,str(kit/'server96'))
from common import *
import json,time,math,resource,yaml,numpy as np
from preflight import link_inputs,attempt
from measure import procs,check_free
from parallel_measure import observe_new
from importlib import import_module
SPECS={'F1':('no_load_no_gripper','',.14,'32-39'),'F2':('no_load_with_gripper','',.135,'40-47'),'P1':('franka_lift_hold','franka',.086,'24-27'), 'U1':('lift_hold','',.095,'28-31'),
       'U2':('pick_place','',.095,'48-51'),'O1':('so101_weight','so101',.13,'24-27'),'X1':('so101_extended','so101',.12,'52-55')}
def spec(code):
    job,suffix,fraction,cpus=SPECS[code]
    if 'WIDE_FRACTION' in os.environ:fraction=float(os.environ['WIDE_FRACTION'])
    return job,suffix,fraction,cpus
def child(code):
    from wide_safety import require_diagnostic_service
    require_diagnostic_service()
    import jax
    job,suffix,frac,cpus=spec(code)
    dest=Path.cwd()
    sys.path.insert(0,str(dest))
    trainer=import_module('train_actuator_diffsim'+('_'+suffix if suffix else ''))
    cfg=yaml.safe_load(Path('configs',job+'.yaml').read_text())
    assert not cfg.get('resume_from') and cfg['batch_size']==16 and jax.default_backend()=='gpu'
    windows=cfg.get('curriculum_steps',[])+[cfg['rollout_steps']]
    boundaries=[0]+cfg.get('curriculum_epochs',[])
    assert len(windows)==len(boundaries)
    jax.config.update('jax_compilation_cache_dir',str(ROOT/'cache'/('wide-'+code)))
    from wide_safety import registered,safe_boundary,synchronize,CooperativeStop
    device=jax.devices()[0];registered()
    results=[];sources={}
    def log(**kw):
        with (dest/'events.jsonl').open('a') as f:print(json.dumps(dict(at=now(),pid=os.getpid(),**kw),allow_nan=False),file=f)
    def phase(h):
        p=dest/'phase.tmp';p.write_text(str(h));p.replace(dest/'phase')
    class Done(Exception):pass
    class Loop:
        def __init__(self,iterator,*a,**kw):assert len(iterator)==cfg['epochs'] and kw['desc']=='Training'
        def set_postfix(self,*a,**kw):pass
        def __iter__(self):
            schedule=list(zip(windows,boundaries))
            if os.environ.get('WIDE_COMPILE_ONLY')=='1':schedule=schedule[-1:]
            for h,e in schedule:
                phase(h);log(event='enter',window=h)
                start=len(results)
                for i in range(230):
                    safe_boundary()
                    ep=(e or (cfg['eval_interval'] if len(windows)==1 else 0))+i
                    first_eval=(os.environ.get('WIDE_TIMED')!='1' and h==windows[-1] and i==0)
                    if ep%10==0 and not first_eval:continue
                    yield ep
                    if sum(r['accepted'] for r in results[start:])>=2:break
                    if results[-1].get('notfinite_count',0)>=200:break
                rr=results[start:]
                ok=sum(r['accepted'] for r in rr)
                assert ok>=2,(h,ok,len(rr))
                jax.block_until_ready(trainer._EMA_PARAMS)
                log(event='complete',window=h,attempts=len(rr),accepted=ok)
            if os.environ.get('WIDE_TIMED')=='1':
                from wide_timing import replay
                replay(code,dest,sources,device)
            raise Done
    class Jax:
        def __getattr__(self,k):return getattr(jax,k)
        def jit(self,fn,*a,**kw):
            original=jax.jit(fn,*a,**kw)
            if fn.__name__!='train_step':return original
            executables={}
            def step(*args):
                state=args[0]
                b,h=args[4].shape[:2]
                assert b==cfg['batch_size'] and h==int((dest/'phase').read_text())
                assert jax.config.jax_enable_x64 and all(v.device.platform=='gpu' for v in jax.tree.leaves(state.params))
                jax.block_until_ready(args)
                info=dict(window=h,batch=b,repeat=1+sum(r['window']==h for r in results),step_before=int(state.step),backend='gpu',x64=True)
                if h not in executables:
                    t=time.perf_counter();lowered=original.lower(*args);t1=time.perf_counter()
                    executables[h]=lowered.compile();t2=time.perf_counter()
                    info.update(lower_s=t1-t,compile_s=t2-t1,xla_temp_bytes=int(executables[h].memory_analysis().temp_size_in_bytes))
                    log(event='compiled',**info)
                    if os.environ.get('WIDE_COMPILE_ONLY')=='1':
                        write(dest/'compiled-only.json',dict(at=now(),code=code,job=job,window=h,
                            config_sha256=sha(Path('configs',job+'.yaml')),temp_bytes=info['xla_temp_bytes'],
                            lower_s=info['lower_s'],compile_s=info['compile_s'],no_update_or_training_credit=True))
                        raise Done
                t=time.perf_counter();out=executables[h](*args);jax.block_until_ready(out);elapsed=time.perf_counter()-t
                new,loss,aux=out
                leaves=jax.tree.leaves(jax.device_get((new.params,new.opt_state,loss,aux)))
                finite=all(np.isfinite(x).all() for x in leaves)
                delta=max(float(np.max(np.abs(u-v))) for u,v in zip(jax.tree.leaves(jax.device_get(state.params)),jax.tree.leaves(jax.device_get(new.params))))
                assert int(state.step)+1==int(new.step)
                grad=bool(new.opt_state.last_finite) if hasattr(new.opt_state,'last_finite') else None
                info.update(update_s=elapsed,step_after=int(new.step),loss=float(loss) if np.isfinite(loss) else None,
                  finite=bool(finite),max_param_delta=delta if np.isfinite(delta) else None,grad_finite=grad,
                  accepted=bool(finite and delta>0 and grad is not False),
                  notfinite_count=int(getattr(new.opt_state,'notfinite_count',0)),allocator_peak_bytes=device.memory_stats().get('peak_bytes_in_use'))
                log(event='synchronized',**info);results.append(info);write(dest/'updates.json',results)
                if info['accepted'] and (h not in sources):sources[h]=(executables[h],args,float(loss),delta)
                return out
            return step
    trainer.tqdm=Loop;trainer.jax=Jax()
    log(event='gpu',job=job,code=code,device=device.device_kind,seed=cfg.get('seed',0),config_sha256=sha(Path('configs',job+'.yaml')))
    sys.argv=[trainer.__file__,'--train_config','configs/'+job+'.yaml','--log_dir','diag-logs','--model_out','diag-outputs/params.pkl']
    try:trainer.main()
    except CooperativeStop:
        log(event='cooperative_stop',reason='file request',synchronized=True)
        raise SystemExit(75)
    except Done:
        if os.environ.get('WIDE_COMPILE_ONLY')=='1':
            assert (dest/'compiled-only.json').is_file()
            return
        assert set(sources)==set(windows)
        write(dest/'passed.json',dict(job=job,code=code,at=now(),windows=windows,updates=results))
        log(event='passed',windows=windows)
    else:raise RuntimeError('Diagnostic did not finish its windows')
    finally:synchronize()
def launch(code):
    from wide_safety import require_diagnostic_service
    require_diagnostic_service()
    job,suffix,fraction,cpus=spec(code)
    cpus=os.environ.get('WIDE_CPUS',cpus)
    src=SRC;source_ok(src)
    assert sha(src/'configs'/(job+'.yaml'))==read(PUBLIC/'r0/jobs.json')[code]['config_sha256']
    reservation=STATE/'jobs'/(code+'.json')
    if os.environ.get('WIDE_DIAGNOSTICS_ONLY')=='1':
        assert Path(os.environ['CUDA_MPS_PIPE_DIRECTORY']).resolve().is_relative_to(ROOT/'wide-services')
    elif reservation.exists():assert read(reservation).get('owner')=='wide-qualification-20261212' and read(reservation)['run_id'] is None
    else:assert not any((ROOT/'runs').glob(code+'-*'))
    dest=attempt(ROOT/'wide',code)
    link_inputs(dest)
    # Old shared-service reservations are historical data only.
    # A disposable client is never admitted to a formal MPS service.
    baseline=[int(x) for x in os.environ['WIDE_INCUMBENTS'].split(',')]
    assert all(Path('/proc',str(i)).exists() for i in baseline)
    from wide_safety import servers
    allowed=set(baseline)|servers()
    for pid in set(procs())-allowed:
        from psutil import Process,NoSuchProcess
        try:assert Path(Process(pid).cwd()).is_relative_to(ROOT/'wide'),pid
        except NoSuchProcess:pass
    env=dict(os.environ,XLA_CLIENT_MEM_FRACTION=str(fraction),XLA_PYTHON_CLIENT_PREALLOCATE='false' if os.environ.get('WIDE_COMPILE_ONLY')=='1' else 'true',
             JAX_COMPILATION_CACHE_DIR=str(ROOT/'cache'/('wide-'+code)),WIDE_FRACTION=str(fraction))
    if 'WIDE_BENCH_DIR' in os.environ:
        write(Path(os.environ['WIDE_BENCH_DIR'])/(code+'.dir.json'),dict(directory=dest.name,at=now()))
    print(dest,flush=True)
    r=observe_new(['taskset','-c',cpus,sys.executable,'-B',str(Path(__file__).resolve()),'--child',code],
         dest,dest,env,baseline,'compiler estimate' if os.environ.get('WIDE_COMPILE_ONLY')=='1' else 'timing' if os.environ.get('WIDE_TIMED')=='1' else 'qualification')
    print(now(),code,r['exit_code'],r['peaks'].get('all'),flush=True)
    sys.exit(r['exit_code'])
if __name__=='__main__':
    child(sys.argv[2]) if sys.argv[1]=='--child' else launch(sys.argv[1])
