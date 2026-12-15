"""O1 CPU-only differential replay of the recorded synthetic progression. No formal states."""
from common import *
import inspect, math, tempfile, pickle, numpy as np
from preflight import link_inputs
BASE=ROOT/'o15'
PUB=PUBLIC/'parallel/o1-20261215'
ORIG=ROOT/'backfill-mjx310/probes/O1-4defcc0977b4/shape'
class Capture(Exception):pass
def capture(*a,**kw):
    assert kw['desc']=='Training'
    raise Capture(inspect.currentframe().f_back.f_locals.copy())
def launch():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    source_ok()
    work=Path(tempfile.mkdtemp(prefix='cpu-',dir=BASE));link_inputs(work);os.chdir(work)
    sys.path.insert(0,str(work))
    import train_actuator_diffsim_so101 as tr
    import jax,jax.numpy as jnp
    assert jax.default_backend()=='cpu' and tr.mujoco.__version__=='3.10.0'
    spec=read(PUBLIC/'r0/jobs.json')['O1']
    assert sha(tr.__file__)==spec['source_sha256'] and sha('configs/so101_weight.yaml')==spec['config_sha256']
    tr.tqdm=capture
    sys.argv=[tr.__file__,'--train_config','configs/so101_weight.yaml','--log_dir','diagnostic-logs','--model_out','diagnostic-outputs/params.pkl']
    (work/'diagnostic-outputs').mkdir()
    prev=sys.stdout
    try:tr.main()
    except Capture as stop:z=stop.args[0]
    finally:sys.stdout=prev
    assert z['seed']==1 and z['batch_size']==16 and z['history_length']==8 and jax.config.jax_enable_x64
    cfg=z['train_config'];assert cfg['curriculum_epochs']==[6000,12000]
    state=z['state'];key=z['rng'];rows=[]
    for step,h in enumerate([128,128,256]):
        ib,st=tr.sample_valid_indices(z['train_boundaries'],8,h,16,rng=z['np_rng'])
        ix=np.asarray(ib)[:,None]+np.arange(h)[None,:]
        q=z['gt_pos_jax']
        data=[jnp.asarray(np.asarray(z[k])[ix+d]) for k,d in [('gt_pos_jax',1),('data_values_jax',0),('gt_force_jax',1),('force_valid_jax',1),('cond_gt_jax',1)]]
        data.append((data[0]-jnp.asarray(np.asarray(q)[ix]))/z['data_dt'])
        args=(jnp.asarray(ib),jnp.asarray(st),*data)
        assert all(np.isfinite(np.asarray(x)).all() for x in args)
        key,sub=jax.random.split(key)
        if step==2:
            orig=state.params
            with (work/'inputs.pkl').open('xb') as f:pickle.dump(jax.device_get((orig,sub,args)),f)
            write(BASE/'cpu-input.json',dict(path=work.name,sha256=sha(work/'inputs.pkl')))
        new,loss,aux=z['train_step'](state,sub,*args);jax.block_until_ready((new,loss,aux))
        delta=max(float(np.max(np.abs(a-b))) for a,b in zip(jax.tree.leaves(new.params),jax.tree.leaves(state.params)))
        row=dict(at=now(),index=step,horizon=h,loss=float(loss),ref_loss=read(ORIG/'updates.json')[step]['loss'],
                finite=bool(new.opt_state.last_finite),delta=delta,total=int(new.opt_state.total_notfinite),batch_sha256=hashlib.sha256(np.asarray(ib).tobytes()+np.asarray(st).tobytes()+np.asarray(sub).tobytes()).hexdigest())
        rows.append(row);print(row,flush=True);write(PUB/'cpu-replay.json',dict(diagnostic=True,backend='cpu',rows=rows))
        state=new
    keys=jax.vmap(lambda k:jax.random.split(k,256))(jax.random.split(sub,16))
    def contribution(p,k,*a):
        v=z['loss_fn'](p,True,k[None],*[x[None] for x in a])[0]
        return v/16
    @jax.jit
    def per_row(p,k,*xs):
        val,grad=jax.value_and_grad(contribution)(p,k,*xs)
        return val,jnp.stack([jnp.abs(a).max().astype(jnp.float64) for a in jax.tree.leaves(grad)])
    samples=[]
    for i in range(16):
        val,arr=per_row(orig,keys[i],*(a[i] for a in args))
        arr=np.asarray(arr);good=np.isfinite(arr)
        v=dict(row=i,loss_contribution=float(val),bad_leaves=int((~good).sum()),max_finite_component=float(arr[good].max()) if good.any() else None)
        samples.append(v);print(v,flush=True)
        write(PUB/'row-replay.json',dict(at=now(),diagnostic=True,seed=1,horizon=256,training_updates=0,samples=samples))
if __name__=='__main__':launch()
