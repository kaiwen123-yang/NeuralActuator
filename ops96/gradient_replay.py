"""Read-only batch replays on CPU. No model updates survive the diagnostic."""
from gradient_check import *
import time,resource
from history import events,window
def stream(s,end):
    keys=s['rng'];sampler=s['np_rng']
    for e in range(end+1):
        h=window(cfg,e)
        sampled=tr.sample_valid_indices(s['train_boundaries'],8,h,16,rng=sampler)
        keys,key=jax.random.split(keys)
        yield e,(key,*[np.asarray(a) for a in sampled],h)
        if e%cfg['val_interval']==0:
            tr.sample_valid_indices(s['val_boundaries'],8,cfg['rollout_steps'],16,rng=sampler)
            keys,_=jax.random.split(keys)
def prepare(s,batch):
    key,ix,starts,*rest=batch;h=rest[-1]
    if franka:
        arrays=s['prepare_batch'](ix,rest[0],s['gt_pos_jax'],s['data_values_jax'],s['gt_force_jax'],s['cond_gt_jax'])
    else:
        assert not s['vel_loss_weight']
        indexes=ix[:,None]+np.arange(h)[None,:]
        arrays=[jnp.asarray(np.asarray(s[k])[indexes+offset]) for k,offset in [('gt_pos_jax',1),('data_values_jax',0),
                  ('gt_force_jax',1),('force_valid_jax',1),('cond_gt_jax',1)]]+[None]
    return (key,jnp.asarray(ix),jnp.asarray(starts),*arrays)
def keys_for(key,b,h):
    return jax.vmap(lambda k:jax.random.split(k,h))(jax.random.split(key,b))
def run_full():
    s=init()
    if not franka:
        for a,b in zip(tr._NORM_STATS,[load('last')['feature_mean'],load('last')['feature_std']]):np.testing.assert_array_equal(np.asarray(a),b)
    phase=os.environ.get('CHECK_MODE','early')
    if phase=='follow':
        old=base/os.environ['REPLAY_TAG']/code
        proof=read(old/'witness.json')
        assert sha(old/'witness.pkl')==proof['params_sha256']
        target=proof['epoch']
    else:target=epoch+1 if phase=='next' else 0
    log=events(run/'code/NeuralActuator/outputs'/('logs_'+job))
    st=s['state'];rows=[]
    def objective(params,key,*a):
        keys=keys_for(key,*a[2].shape[:2])
        return s['loss_fn'](params,True,keys,*a)
    grad=jax.jit(jax.value_and_grad(objective,has_aux=True))
    for e,b in stream(s,12 if phase=='early' else target):
        if e<target:continue
        if phase=='follow':par=jax.device_put(pickle.loads((old/'witness.pkl').read_bytes()))
        elif phase=='next':par=jax.device_put(load('last')['params'])
        else:par=st.params
        args=prepare(s,b)
        t=time.monotonic()
        (v,aux),g=grad(par,*args);jax.block_until_ready((v,g))
        values=jax.tree.leaves(jax.device_get(g))
        nan=sum(int(np.isnan(x).sum()) for x in values)
        inf=sum(int(np.isinf(x).sum()) for x in values)
        orig=log.get(e,{}).get('Loss/Train_Total')
        stats=dict(code=code,phase=phase,epoch=e,steps=b[-1],batch=16,device=jax.default_backend(),x64=bool(jax.config.jax_enable_x64),
            version=tr.mujoco.__version__,cpu_loss=float(v) if np.isfinite(v) else None,logged_gpu_loss=orig,
            aux_finite=bool(all(np.isfinite(x).all() for x in jax.tree.leaves(aux))),
            gradient_size=sum(int(x.size) for x in values),gradient_nan=nan,gradient_inf=inf,
            bad_leaves=sum(not np.isfinite(x).all() for x in values),wall_seconds=time.monotonic()-t,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            sampler_sha256=hashlib.sha256(np.asarray(b[0]).tobytes()+np.asarray(b[1]).tobytes()+np.asarray(b[2]).tobytes()).hexdigest())
        if phase=='follow':assert stats['sampler_sha256']==proof['sampler_sha256']
        if phase=='early':
            if nan+inf or e==12:
                (work/'witness.pkl').write_bytes(pickle.dumps(jax.device_get(par)))
                write(work/'witness.json',dict(epoch=e,sampler_sha256=stats['sampler_sha256'],params_sha256=sha(work/'witness.pkl')))
            st=st.apply_gradients(grads=g);jax.block_until_ready(st)
            stats['accepted_by_original_optax']=bool(st.opt_state.last_finite) if hasattr(st.opt_state,'last_finite') else None
        print(stats,flush=True)
        rows.append(stats)
        write(work/'full.json',rows)
        if nan+inf:break
if __name__=='__main__':run_full()
