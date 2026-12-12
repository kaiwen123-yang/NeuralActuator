"""CPU-only sequential shape exercise. Discard this entire state before the GPU gate."""
from s1_cpu import *
import mujoco,importlib.metadata
s=init()
assert mujoco.__version__==importlib.metadata.version('mujoco-mjx')=='3.10.0'
st=s['state'];rng=s['rng'];rows=[]
for h in [128,256,320]:
    ix,starts=tr.sample_valid_indices(s['train_boundaries'],8,h,32,rng=s['np_rng'])
    rng,step=jax.random.split(rng)
    a=args(s,{0:(step,np.asarray(ix),np.asarray(starts),h)},0)
    t=time.perf_counter()
    new,loss,aux=s['train_step'](st,*a)
    jax.block_until_ready((new,loss,aux))
    elapsed=time.perf_counter()-t
    delta=max(float(np.max(np.abs(x-y))) for x,y in zip(jax.tree.leaves(jax.device_get(new.params)),jax.tree.leaves(jax.device_get(st.params))))
    ok=finite(collect((new.params,new.opt_state,loss,aux)))
    row=dict(backend=jax.default_backend(),window=h,step=int(new.step),batch=len(ix),loss=float(loss),delta=delta,all_finite=ok,
        grad_finite=bool(new.opt_state.last_finite),rejections=int(new.opt_state.total_notfinite),seconds=elapsed,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rows.append(row);print(row,flush=True);write(base/'cpu-windows.json',rows)
    assert ok and delta>0 and row['grad_finite'] and not row['rejections']
    st=new
