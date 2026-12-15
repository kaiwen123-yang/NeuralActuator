"""Demand-load the original JAX evaluation programs in a fresh scope, without invoking a training step."""
from common import *
from preflight import link_inputs
import inspect,importlib,importlib.metadata as md,shutil,time,pickle
import numpy as np
from eval15_keys import bind,BASE,OUT,AREA,safe
import jax
class Context(Exception):pass
class Ready(Exception):pass
def capture(*a,**kw):
    assert kw['desc']=='Training'
    raise Context(inspect.currentframe().f_back.f_locals.copy())
def build(c,work):
    assert c in ('W2','O1') and not sys.flags.optimize and work.resolve()==work and work.parent==BASE
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['JAX_PLATFORMS']=='cuda'
    assert not any(k.startswith('CUDA_MPS_') for k in os.environ)
    assert not set(os.environ)&{'XLA_FLAGS','JAX_ENABLE_X64','JAX_DEFAULT_MATMUL_PRECISION','JAX_DISABLE_JIT'}
    assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']=='false' and os.environ['XLA_CLIENT_MEM_FRACTION']=='0.12'
    assert md.version('mujoco')==md.version('mujoco-mjx')=='3.10.0'
    assert md.version('jaxlib')==md.version('jax')=='0.6.2'
    stage=work/'cache';assert os.environ['JAX_COMPILATION_CACHE_DIR']==str(stage)
    safe(stage,True)
    assert not list(stage.iterdir())
    source_ok()
    spec=read(PUBLIC/'r0/jobs.json')[c];cfg=spec['settings'];job=spec['job']
    suffix='_so101' if c=='O1' else ''
    mod='train_actuator_diffsim'+suffix;testmod='evaluate_actuator'+suffix
    loc=work/'src';loc.mkdir();link_inputs(loc);os.chdir(loc);sys.path.insert(0,str(loc))
    cfgpath='configs/'+job+'.yaml'
    assert sha(cfgpath)==spec['config_sha256'] and sha(mod+'.py')==spec['source_sha256']
    assert sha(cfg['mjcf_path'])==spec['dynamics_sha256']
    assert cfg['batch_size']==16
    assert (cfg['history_length'],cfg['rollout_steps'])==(8,320)
    m=read(STATE/'jobs'/f'{c}.json')
    parent=None
    if c=='W2':
        assert m['status']=='training' and m['run_id']=='W2-weight_all_ft1-iulkxoo9'
        assert m['admission']=='W2-e28e5e46e573' and read(STATE/'jobs/W3.json')['status']=='pending'
        w1=ROOT/m['training_path']/cfg['resume_from']
        from w1_parent import released,BEST
        assert released('W2',read(PUBLIC/'r0/jobs.json'))['checkpoint_sha256']==sha(w1)==m['parent_checkpoint_sha256']==BEST
        parent=BEST;(loc/'outputs').mkdir();shutil.copyfile(w1,loc/cfg['resume_from'])
        assert sha(loc/cfg['resume_from'])==BEST
        ref=AREA/'probes'/m['admission']/'cache'
        alternate=work/'isolated'
        names={'jit_eval_single_task'}
    else:
        assert not cfg.get('resume_from') and m['status']=='pending' and spec['seed']==1
        ref=AREA/'probes/O1-guard-20261215/cache'
        alternate=AREA/'probes'/read(PUBLIC/'parallel/o1-20261215/approval.json')['key']/'cache'
        names={'jit_eval_single_task','jit_validate_step'}
    safe(ref,True)
    jax.config.update('jax_raise_persistent_cache_errors',True)
    jax.config.update('jax_compilation_cache_dir',str(stage))
    dev,=jax.devices()
    assert dev.platform==jax.default_backend()=='gpu' and 'RTX PRO 6000' in dev.device_kind
    tr=importlib.import_module(mod);ev=importlib.import_module(testmod)
    assert tr.mujoco.__version__=='3.10.0'
    assert Path(tr.__file__).resolve()==SRC/(mod+'.py') and Path(ev.__file__).resolve()==SRC/(testmod+'.py')
    assert 'libmujoco.so.3.10.0' in Path('/proc/self/maps').read_text()
    assert tr.evaluate_batch_mjx is ev.evaluate_batch_mjx
    hits=bind(work,stage,ref,alternate,names)
    tr.tqdm=capture
    sys.argv=[tr.__file__,'--train_config',cfgpath,'--log_dir','logs','--model_out','unused.pkl']
    prev=sys.stdout
    try:tr.main()
    except Context as stop:z=stop.args[0]
    finally:sys.stdout=prev
    assert int(z['state'].step)==0 and z['seed']==spec['seed'] and jax.config.jax_enable_x64
    zcfg=z['train_config']
    stats=tr._NORM_STATS
    assert len(stats)==2 and all(np.isfinite(i).all() for i in stats)
    if parent:
        obj=pickle.loads((loc/cfg['resume_from']).read_bytes())
        for x,k in zip(stats,['feature_mean','feature_std'],strict=True):np.testing.assert_array_equal(x,obj[k])
    norm=hashlib.sha256(b''.join(np.asarray(i).tobytes() for i in stats)).hexdigest()
    records=[]
    def check(fun,params,phase,n):
        index=len(hits);t0=time.monotonic();lower=fun.lower(*params);t1=time.monotonic()
        # Load cached executable. No call to the executable and no gradients.
        executable=lower.compile();t2=time.monotonic()
        assert len(hits)==index+1 and hits[-1]['loaded']
        row=hits[-1]
        assert row['sha256']==sha(ref/row['source'])==sha(stage/row['staging'])
        assert row['name']==('jit_validate_step' if phase=='validation' else 'jit_eval_single_task')
        memory=executable.memory_analysis()
        assert memory and memory.temp_size_in_bytes>0
        records.append(dict(row,phase=phase,paths=n,lower_s=t1-t0,reload_s=t2-t1,
            xla_temp_bytes=memory.temp_size_in_bytes,stablehlo_sha256=hashlib.sha256(lower.as_text().encode()).hexdigest()))
        print('verified',phase,records[-1],flush=True)
        write(work/'progress.json',records)
    if c=='O1':
        import jax.numpy as jnp
        ix,st=tr.sample_valid_indices(z['val_boundaries'],8,320,16,rng=z['np_rng'])
        inds=np.asarray(ix)[:,None]+np.arange(320)[None,:]
        batch=[jnp.asarray(np.asarray(z['val_'+k])[inds+d]) for k,d in [('gt_pos_jax',1),('data_values_jax',0),('gt_force_jax',1),('force_valid_jax',1),('cond_gt_jax',1)]]
        batch.append((batch[0]-jnp.asarray(np.asarray(z['val_gt_pos_jax'])[inds]))/z['data_dt'])
        args=(z['state'],z['rng'],jnp.asarray(ix),jnp.asarray(st),*batch)
        check(z['validate_step'],args,'validation',len(z['val_boundaries']))
    backend=ev.jax
    class TraceOnly:
        def __getattr__(self,name):return getattr(backend,name)
        def jit(self,fn,*a,**kw):
            result=backend.jit(fn,*a,**kw)
            if fn.__name__!='eval_single_task':return result
            def stop_at_warmup(*inputs):
                check(result,inputs,group,len(sample));raise Ready()
            return stop_at_warmup
    ev.jax=TraceOnly()
    try:
        for group in ['train_eval_datasets','test_datasets']:
            sample=[]
            for name,file in z[group].items():
                args=[file]
                if c=='O1':args.append(zcfg.get('current_source','load'))
                args.append(float(zcfg.get('current_lowpass_alpha',0.0)))
                sample.append((name,tr.load_csv_data(*args)))
            assert len(sample)==(6 if c=='O1' else (5 if group=='train_eval_datasets' else 9))
            ev.clear_eval_cache()
            try:tr.evaluate_batch_mjx(z['model'],z['state'].params,sample,zcfg,z['mj_model'],verbose=False,norm_stats=stats)
            except Ready:pass
            else:raise RuntimeError('expected an original evaluation graph')
    finally:ev.jax=backend
    assert len(records)==len(hits)==(3 if c=='O1' else 2)
    assert int(z['state'].step)==0 and sha(cfgpath)==spec['config_sha256']
    jax.effects_barrier()
    write(work/'verified.json',dict(at=now(),code=c,source=REV,records=records,seed=spec['seed'],job=job,
        original_config=spec['config_sha256'],dataset_sha256=spec['dataset_sha256'],parent_sha256=parent,
        trainer_sha256=spec['source_sha256'],evaluator_sha256=sha(ev.__file__),norm_sha256=norm,
        device=dev.device_kind,solver='3.10.0',jax=jax.__version__,training_steps=0,scored_tasks=0,cache_only=True))
if __name__=='__main__':build(sys.argv[1],Path(sys.argv[2]))
