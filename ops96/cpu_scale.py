"""D54 isolated CPU scaling of a frozen U1 seed-zero training step. No formal writes."""
from gradient_check import *
import resource,time,statistics,copy

def fingerprint(tree):
    h=hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        a=np.asarray(leaf)
        assert np.isfinite(a).all()
        h.update(repr((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.hexdigest()

def measure():
    affinity=sorted(os.sched_getaffinity(0))
    assert affinity in [list(range(100,104)),list(range(92,104))]
    assert code=='U1' and case=='evening-more' and os.environ['JAX_PLATFORM_NAME']=='cpu'
    assert jax.default_backend()=='cpu' and tr.mujoco.__version__=='3.10.0'
    assert Path(tr.mujoco.__file__).is_relative_to(ROOT/'s1-investigation/versions/paper310')
    m=read(STATE/'jobs/U1.json')
    assert identity['run_id']==m['run_id'] and m['seed']==0
    s=init()
    h=cfg['curriculum_steps'][0]
    assert h==128 and s['batch_size']==16 and not s['vel_loss_weight'] and s['ema_decay']>0
    rng=s['np_rng']
    state=s['state']
    assert int(state.step)==0
    saved=copy.deepcopy(rng.bit_generator.state)
    lat=[]
    for i in range(2000):
        t=time.perf_counter_ns()
        starts=tr.sample_valid_indices(s['train_boundaries'],s['history_length'],h,16,rng=rng)
        lat.append(time.perf_counter_ns()-t)
    rng.bit_generator.state=saved
    ix,first=tr.sample_valid_indices(s['train_boundaries'],s['history_length'],h,16,rng=rng)
    def assemble():
        # Same shifts, shapes and jnp stacking as the pinned OMX author loop.
        arrays=[jnp.array([s[k][q+shift:q+shift+h] for q in ix]) for k,shift in
                [('gt_pos_jax',1),('data_values_jax',0),('gt_force_jax',1),('force_valid_jax',1),('cond_gt_jax',1)]]
        _,key=jax.random.split(s['rng'])
        return key,jnp.array(ix),jnp.array(first),*arrays,None
    args=assemble();jax.block_until_ready(args)
    assembly=[]
    for i in range(30):
        t=time.perf_counter();jax.block_until_ready(assemble());assembly.append(time.perf_counter()-t)
    assert args[3].shape[:2]==(16,128)
    ref=float(tsv(PUBLIC/'r2/U1/milestones.tsv')[0]['Loss/Train_Total'])
    stamp=fingerprint((state.params,args))
    trials=[]
    for i in range(4):
        t=time.perf_counter();cpu=time.process_time()
        result,loss,aux=s['train_step'](state,*args)
        ema=s['_ema_update'](tr._EMA_PARAMS,result.params)
        jax.block_until_ready((result,loss,aux,ema))
        used=time.process_time()-cpu;elapsed=time.perf_counter()-t
        assert int(result.step)==1 and bool(result.opt_state.last_finite) and not int(result.opt_state.total_notfinite)
        val=float(loss)
        record=dict(call=i,cold=i==0,seconds=elapsed,process_cpu_s=used,avg_cores=used/elapsed,
                    loss=val,abs_gpu_loss_gap=abs(val-ref),output_sha256=fingerprint((result,loss,aux,ema)),
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print('STEP',record,flush=True)
        trials.append(record)
        assert record['abs_gpu_loss_gap']<.001
        assert fingerprint((state.params,args))==stamp and int(state.step)==0
        write(work/'scaling.json',dict(at=now(),diagnostic_only=True,backend='cpu',code=code,run_id=m['run_id'],
              source=REV,source_sha256=item['source_sha256'],config_sha256=m['config_sha256'],dataset_sha256=m['dataset_sha256'],
              solver=tr.mujoco.__version__,jax=jax.__version__,x64=bool(jax.config.jax_enable_x64),
              seed=0,epoch=0,horizon=h,batch=16,cpus=affinity,original_gpu_loss=ref,input_sha256=stamp,
              sampler_count=len(lat),sampler_median_us=statistics.median(lat)/1000,
              cpu_assembly_median_ms=1000*statistics.median(assembly),calls=trials))
    assert len({r['output_sha256'] for r in trials})==1

if __name__=='__main__':measure()
