"""Compile only the author's exact training steps. Never call an executable or return to the training loop."""
from common import *
import time,importlib,importlib.metadata as md,shutil,re,os,json
from preflight import link_inputs
from relay_policy import check_load_text
from w1_parent import released,CK,BEST
from future_env import OVERLAY,DIGEST,FREEZE
BASE=ROOT/'accel14'
allowed={'S1':(32,[128,256,320]),'W2':(16,[128,256,320]),'O1':(16,[128,256,320]),'X1':(16,[128,256,320])}
class Complete(Exception):pass
class Miss(Exception):pass

def prepare(code,work,reuse):
    assert code in allowed and work.is_relative_to(BASE) and work.resolve()==work and not sys.flags.optimize
    assert not any(k.startswith('CUDA_MPS_') for k in os.environ)
    assert os.environ['JAX_PLATFORMS']=='cuda' and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert not set(os.environ)&{'XLA_FLAGS','JAX_ENABLE_X64','JAX_DEFAULT_MATMUL_PRECISION','JAX_DISABLE_JIT'}
    cache=work/('shadow' if reuse and code!='S1' else 'cache')
    if code=='S1':
        cache=ROOT/'backfill-mjx310/probes/S1-8dc03a8e6760/cache'
        assert (cache/'xla_gpu_per_fusion_autotune_cache_dir').is_dir()
    fraction={'S1':'0.28','W2':'0.16','O1':'0.12','X1':'0.12'}[code]
    assert os.environ['XLA_CLIENT_MEM_FRACTION']==fraction and os.environ['JAX_COMPILATION_CACHE_DIR']==str(cache)
    assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']=='false'
    assert sha(FREEZE)==DIGEST and sha(PUBLIC/'r0/jobs.json')==read(STATE/'gate.json')['jobs']
    source_ok()
    items=read(PUBLIC/'r0/jobs.json');spec=items[code];cfg=spec['settings'];job=spec['job']
    module='train_actuator_diffsim'+('_so101' if code in ('O1','X1') else '')
    filename='configs/'+job+'.yaml'
    assert spec['config_sha256']==sha(SRC/filename) and sha(SRC/(module+'.py'))==spec['source_sha256']
    assert sha(SRC/cfg['mjcf_path'])==spec['dynamics_sha256']
    assert cfg['skip_nonfinite_updates'] and cfg['batch_size']==allowed[code][0]
    assert cfg['curriculum_steps']+[cfg['rollout_steps']]==[128,256,320]
    if code=='W2':
        ref=released(code,items)
        assert ref['checkpoint_sha256']==sha(CK)==BEST
    else:assert not cfg.get('resume_from')
    import jax
    from jax._src import compiler,compilation_cache
    # Use the native target's compile options. Keep all executable I/O in a private
    # staging directory until a second Python process reloads each named executable.
    cache=work/('shadow' if reuse and code!='S1' else 'cache')
    if code!='S1' and not reuse:
        from accel_native import bind
        bind(work,cache,work/'shadow')
    get_store=compilation_cache.get_file_cache
    compilation_cache.get_file_cache=lambda path:get_store(str(cache))
    assert jax.__version__==md.version('jaxlib')=='0.6.2'
    assert jax.default_backend()=='gpu' and 'RTX PRO 6000' in jax.devices()[0].device_kind
    assert md.version('mujoco-mjx')==md.version('mujoco')=='3.10.0'
    assert all(md.distribution(k).locate_file('')==OVERLAY for k in ('mujoco','mujoco-mjx'))
    dest=work/('recheck' if reuse else 'build')
    dest.mkdir(mode=0o700)
    link_inputs(dest)
    if code=='W2':
        (dest/'outputs').mkdir();target=dest/cfg['resume_from']
        shutil.copyfile(CK,target);assert sha(target)==BEST
    os.chdir(dest);sys.path.insert(0,str(dest))
    tr=importlib.import_module(module)
    assert Path(tr.__file__).resolve()==SRC/(module+'.py') and tr.mujoco.__version__=='3.10.0'
    assert 'libmujoco.so.3.10.0' in Path('/proc/self/maps').read_text()
    reads=[];records=[];writers=[]
    old=compiler._cache_read
    gate={'only_hit':False}
    def see(module_name,cache_key,*args,**kwargs):
        answer=old(module_name,cache_key,*args,**kwargs)
        if module_name=='jit_train_step':
            assert re.fullmatch('jit_train_step-[0-9a-f]{64}',cache_key)
            reads.append((cache_key+'-cache',answer[0] is not None,answer[1]))
            print('native cache key',cache_key,'read',answer[0] is not None,flush=True)
            if gate['only_hit'] and answer[0] is None:raise Miss(cache_key)
        return answer
    compiler._cache_read=see
    orig_write=compiler._cache_write
    def publish(cache_key,compile_time_secs,module_name,backend,executable,host_callbacks):
        if code=='S1':
            if module_name!='jit_train_step':return
            assert len(records)==2 and not reuse
            assert all(v['hit'] for v in records) and not os.path.lexists(cache/(cache_key+'-cache'))
            assert reads[-1]==(cache_key+'-cache',False,reads[-1][-1])
        return orig_write(cache_key,compile_time_secs,module_name,backend,executable,host_callbacks)
    compiler._cache_write=publish
    writer=tr.SummaryWriter
    def make_writer(*a,**kw):
        w=writer(*a,**kw);writers.append(w);return w
    def emit():
        write(dest/'result.json',dict(code=code,at=now(),source=REV,job=job,solver='3.10.0',note='AOT only; no forward rollout, optimizer, or training credit',
            config_sha256=spec['config_sha256'],dataset_sha256=spec['dataset_sha256'],trainer_sha256=spec['source_sha256'],
            parent_sha256=BEST if code=='W2' else None,training_updates=0,verified_reloads=reuse,records=records))
    class Capture:
        def __getattr__(self,k):return getattr(jax,k)
        def jit(self,fun,*a,**kw):
            step=jax.jit(fun,*a,**kw)
            if fun.__name__!='train_step':return step
            def before_update(*values):
                assert jax.config.jax_enable_x64 and len(values)==10 and int(values[0].step)==0
                assert values[4].shape[:2]==(cfg['batch_size'],320)
                if code=='W2':
                    log,=(dest/'logs').glob('run_*/log.txt')
                    check_load_text(log.read_text(),code,cfg)
                after=None
                for h in allowed[code][1]:
                    gate['only_hit']=reuse or (code=='S1' and h<320)
                    args=list(values)
                    for i in range(4,10):
                        if args[i] is None:continue
                        x=args[i]
                        assert x.shape[:2]==(cfg['batch_size'],320)
                        if h!=320:args[i]=x[:,:h]
                    if after is not None:args[0]=after
                    n=len(reads);t=time.monotonic()
                    lowered=step.lower(*args);mid=time.monotonic()
                    exe=lowered.compile();stop=time.monotonic()
                    assert len(reads)==n+1,reads
                    key,hit,prior=reads[-1]
                    entry=cache/key
                    assert entry.resolve()==entry and entry.is_file() and entry.stat().st_nlink==1
                    if code=='S1' and h<320:assert hit and key.startswith('jit_train_step-'+('9756a5761ddb' if h==128 else 'f60673e356bb'))
                    if reuse:assert hit
                    stats=exe.memory_analysis();assert stats.temp_size_in_bytes>0
                    row=dict(window=h,batch=cfg['batch_size'],cache_file=key,hit=hit,original_compile_s=prior,
                        lower_s=round(mid-t,3),compile_or_load_s=round(stop-mid,3),temp_bytes=stats.temp_size_in_bytes,
                        sha256=sha(entry),bytes=entry.stat().st_size)
                    records.append(row);emit();print('AOT',code,row,flush=True)
                    if after is None:
                        def exemplar(x,y):
                            if hasattr(x,'dtype') and x.shape==y.shape and x.dtype==y.dtype and getattr(x,'weak_type',False)==y.weak_type:return x
                            z=jax.numpy.zeros(y.shape,dtype=y.dtype)
                            if y.weak_type and not y.shape:z=jax.numpy.array(0)
                            return z
                        sig=step.eval_shape(*args)[0]
                        after=jax.tree.map(exemplar,args[0],sig)
                    del exe,lowered
                raise Complete()
            return before_update
    def at_max(epochs,**kw):
        assert kw['desc']=='Training' and len(epochs)==cfg['epochs']
        return [cfg['curriculum_epochs'][-1]+1]
    tr.tqdm=at_max;tr.jax=Capture();tr.SummaryWriter=make_writer
    sys.argv=[tr.__file__,'--train_config',filename,'--log_dir','logs','--model_out','unused.pkl']
    if code=='S1':sys.argv.extend(['--seed','0'])
    try:tr.main()
    except Complete:pass
    else:raise RuntimeError('unexpected continuation')
    finally:
        compiler._cache_read=old;compiler._cache_write=orig_write
        for w in writers:w.close()
        from wide_safety import synchronize
        synchronize()
    assert [r['window'] for r in records]==allowed[code][1] and not (dest/'unused.pkl').exists()
    assert sha(dest/filename)==spec['config_sha256']
    print('AOT complete',code,reuse,flush=True)
if __name__=='__main__':prepare(sys.argv[1],Path(sys.argv[2]),sys.argv[3]=='recheck')
