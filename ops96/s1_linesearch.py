"""Forensic local MJX derivative; no training, no changes to the simulator."""
from s1_cpu import *
from mujoco.mjx._src import forward as fw,solver,support
import mujoco,mujoco.mjx as mjx,inspect
def build_first(s,r,e):
    key,ix,st,h=r[e]
    keys=keys_for(key,len(ix),h)[:,0]
    par=s['state'].params if e==0 else jax.device_put(ck['params'])
    def first(k,i,a):
        q=s['q_traj_jax'][i]
        q=q.at[:4].add(jax.random.normal(k,shape=(4,))*s['init_pos_noise_std'])
        v=s['v_traj_jax'][i]
        vi=i-8+jnp.arange(8,dtype=jnp.int32)
        history=s['data_values_jax'][jnp.maximum(vi,a)]
        hist=jnp.where((vi>=a)[:,None],s['normalize_feat'](history),jnp.zeros_like(history))
        x=s['data_values_jax'][i]
        x=x.at[5:9].set(q[:4]).at[15:20].set(v[:5]).at[9].set(q[4]*1000.)
        x=x.at[31:35].set(x[:4]-q[:4]).at[35].set(x[30]-q[4]*1000.)
        ka,kb=jax.random.split(k)
        tau=s['model'].apply(par,hist.reshape(1,-1),s['normalize_feat'](x)[None,:],None,
                    ts=s['data_dt'],training=True,rngs={'dropout':ka,'gumbel':kb})[0][0]
        limits=jnp.array([5.]*4+[s['gripper_torque_clip']])
        return jnp.concatenate((q,v,jnp.zeros_like(v),jnp.clip(tau,-limits,limits)))
    return jax.vmap(first)(keys,jnp.array(ix),jnp.array(st))
def trace(m,v):
    d=mjx.make_data(m).replace(qpos=v[:6],qvel=v[6:12],qacc_warmstart=v[12:18],ctrl=v[18:])
    for f in [fw.fwd_position,fw.fwd_velocity,fw.fwd_actuation,fw.fwd_acceleration]:d=f(m,d)
    w=solver.Context.create(m,d.replace(qacc=d.qacc_warmstart),grad=False)
    sm=solver.Context.create(m,d.replace(qacc=d.qacc_smooth),grad=False)
    d=d.replace(qacc=jnp.where(w.cost<sm.cost,d.qacc_warmstart,d.qacc_smooth))
    c=solver.Context.create(m,d)
    jv=d._impl.efc_J@c.search
    def line(search):return solver._linesearch(m,d,c.replace(search=search)).qacc.sum()
    return line,c,w.cost,sm.cost,c.cost-c.gauss,0.5*jnp.sum(jv**2*d._impl.efc_D*c.active)
def main():
    s=init();r=batches(s);m=s['mjx_model']
    frames={}
    for e in (0,2445,2446):
        states=build_first(s,r,e)
        assert np.isfinite(np.asarray(states)).all()
        if e==0:assert r[e][1][7]==42286
        def inspect_state(v):
            line,c,w,sm,x,y=trace(m,v)
            output,grad=jax.value_and_grad(line)(c.search)
            return (w,sm,x,y,output,grad)
        res=jax.jit(jax.vmap(inspect_state))(states)
        warm,smooth,x,y,z,g=[np.asarray(v) for v in res]
        bad=np.flatnonzero(~np.isfinite(g).all(axis=1))
        eligible=np.flatnonzero((x==0.)&(y>0))
        witness=7 if e==0 else int(eligible[0]) if len(eligible) else 0
        k=witness
        print(e,'invalid',bad.tolist(),'zero',eligible.tolist(),flush=True)
        line,c,_,_,_,_=trace(m,states[k])
        derivative=jax.grad(line)(c.search)
        error=None
        with jax.debug_nans(True):
            try:jax.grad(line)(c.search).block_until_ready()
            except FloatingPointError as ex:
                import traceback
                msg=traceback.format_exc()
                (base/('debug-'+str(e)+'.txt')).write_text(msg)
                error=dict(exception=type(ex).__name__,root_sqrt='sqrt(rows_0 * rows_2)' in msg,
                           linesearch='_linesearch' in msg,detail=str(ex)[:120])
        def number(x):return float(x) if np.isfinite(x) else None
        frames[e]=dict(first_substep=0,window=r[e][3],batch=32,sample=k,global_index=int(r[e][1][k]),offset=int(r[e][1][k]-r[e][2][k]),
            warm=number(warm[k]),smooth=number(smooth[k]),rows_0=number(x[k]),rows_2=number(y[k]),forward=number(z[k]),forward_finite=bool(np.isfinite(z).all()),
            direct_forward=number(line(c.search)),grad=[number(q) for q in np.asarray(derivative)],grad_nonfinite=int((~np.isfinite(derivative)).sum()),
            bad_sample_count=len(bad),zero_count=len(eligible),bad_is_zero_set=bool(np.array_equal(bad,eligible)),debug=error)
        print('witness',frames[e],flush=True)
        write(base/'line-check.json',dict(at=now(),version=mujoco.__version__,solver_sha256=sha(Path(solver.__file__)),
          sqrt_in_linesearch='sqrt(rows_0 * rows_2)' in inspect.getsource(solver._linesearch),result=frames))
if __name__=='__main__':main()
