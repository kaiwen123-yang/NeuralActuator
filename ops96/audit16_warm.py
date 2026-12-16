"""Lower only the standalone author's test evaluator, never call an executable or a trainer."""
from audit16_capture import *
import time,importlib.metadata as md
from preflight import link_inputs
from eval15_keys import bind,safe,AREA
class Lowered(Exception):pass
def graph(work,job,phase):
    assert not sys.flags.optimize and job in ('W2','W4') and phase in ('build','verify')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['JAX_PLATFORMS']=='cuda'
    assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']=='false' and os.environ['XLA_CLIENT_MEM_FRACTION']=='0.06'
    assert md.version('mujoco-mjx')==md.version('mujoco')=='3.10.0'
    assert work.resolve()==work and work.parent.parent==WORK
    m=getread(job);assert m['status']=='training'
    target=AREA/'probes'/m['admission']/'cache';safe(target,True)
    stage=work/'cache';safe(stage,True)
    assert Path(os.environ['JAX_COMPILATION_CACHE_DIR'])==stage and not list(stage.glob('jit_*'))
    folder=work/'src';folder.mkdir();link_inputs(folder);os.chdir(folder);sys.path.insert(0,str(SRC))
    import jax,evaluate_actuator as ev
    assert jax.default_backend()=='gpu' and not jax.config.jax_enable_x64
    assert Path(ev.__file__).resolve()==SRC/'evaluate_actuator.py'
    item=read(OUT/'capture.json')['weights'][job+'-best_test']
    assert item['run_id']==m['run_id'] and item['job']==m['job']
    check=read(OUT/'cases'/(job+'-best_test-params')/'verified.json')
    assert sha(ev.__file__)==check['evaluator_sha256'] and check['sha256']==item['sha256']
    path=DATA/(job+'-best_test.pkl');assert sha(path)==item['sha256']
    config='configs/'+m['job'].split('_ft')[0]+'.yaml'
    cfg=yaml.safe_load(Path(config).read_text())
    train=yaml.safe_load(Path('configs/'+m['job']+'.yaml').read_text())
    assert sha('configs/'+m['job']+'.yaml')==item['config_sha256']
    assert split(SRC,cfg)[2]==split(SRC,train)[2]
    ck=pickle.loads(path.read_bytes());norm=content({k:ck[k] for k in ('feature_mean','feature_std')})
    assert norm==item['norm'] and content(ck['params'])==item['params']
    sys.argv=[ev.__file__,'--config',config,'--model_path',str(path),'--output',str(work/'unused.json'),'--dump_rollout',str(work/'unused')]
    if phase=='verify':
        ref=work.parent/'build'/'cache'
        hits=bind(work,stage,ref,target,{'jit_eval_single_task'})
    record=dict(at=now(),job=job,phase=phase,source=REV,run_id=m['run_id'],admission=m['admission'],
        config_sha256=sha(config),evaluator_sha256=sha(ev.__file__),dynamics_sha256=sha(cfg['mjcf_path']),
        shape_checkpoint_sha256=item['sha256'],normalization=norm,steps=0,trajectories=0,x64=jax.config.jax_enable_x64,
        device=jax.devices()[0].device_kind,solver=md.version('mujoco-mjx'),jax=jax.__version__)
    class TraceOnly:
        def __getattr__(self,k):return getattr(jax,k)
        def jit(self,func,*a,**kw):
            fn=jax.jit(func,*a,**kw)
            if func.__name__!='eval_single_task':return fn
            def stop(*inputs):
                assert len(inputs)==5
                t0=time.monotonic();lo=fn.lower(*inputs);t1=time.monotonic()
                exe=lo.compile();t2=time.monotonic()
                f,=stage.glob('jit_eval_single_task-*-cache')
                mem=exe.memory_analysis();assert 0<mem.temp_size_in_bytes<2**30
                record.update(lower_s=t1-t0,compile_or_load_s=t2-t1,compiled_sha256=sha(f),staged=f.name,
                    temp_bytes=mem.temp_size_in_bytes,shapes=[list(x.shape) for x in jax.tree_util.tree_leaves(inputs)],
                    signature=hashlib.sha256(lo.as_text().encode()).hexdigest())
                if phase=='verify':
                    parent=read(work.parent/'build'/'receipt.json')
                    row,=hits
                    assert row['loaded'] and row['source']==parent['staged'] and row['sha256']==parent['compiled_sha256']==sha(f)
                    assert row['staging']==f.name and row['alternate'].startswith('jit_eval_single_task-')
                    assert row['source']!=row['alternate'] and row['staging']!=row['alternate']
                    assert parent['shapes']==record['shapes']
                    record.update(key=row,exists_at_target=(target/row['alternate']).exists())
                raise Lowered()
            return stop
    ev.jax=TraceOnly()
    try:ev.main()
    except Lowered:pass
    else:raise RuntimeError('missed evaluation warmup boundary')
    finally:ev.jax=jax
    assert not (work/'unused.json').exists() and not (work/'unused').exists() and getread(job)['status']=='training'
    assert not list(stage.glob('jit_train*'))
    jax.effects_barrier()
    write(work/'receipt.json',record)
if __name__=='__main__':graph(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
