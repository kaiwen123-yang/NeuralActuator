"""Direct first-substep derivative checks at a replayed offending batch."""
from gradient_replay import *
from mujoco.mjx._src import forward as fw,solver,support
import mujoco,mujoco.mjx as mjx,inspect
def build_first(s,b,par):
    key,ix,st,h=b
    keys=keys_for(key,len(ix),h)[:,0]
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
def check():
    assert not franka
    s=init();m=s['mjx_model']
    assert not s['apply_external_force'] and not s['use_residual_torque'] and not s['goal_aperture_noise_std']
    path=base/os.environ['REPLAY_TAG']/code
    proof=read(path/'witness.json')
    assert sha(path/'witness.pkl')==proof['params_sha256']
    e=proof['epoch'];batch=next(b for i,b in stream(s,e) if i==e)
    param=jax.device_put(pickle.loads((path/'witness.pkl').read_bytes()))
    states=build_first(s,batch,param)
    def inspect_state(v):
        line,c,w,sm,x,y=trace(m,v)
        output,grad=jax.value_and_grad(line)(c.search)
        return x,y,output,grad
    x,y,z,g=[np.asarray(v) for v in jax.jit(jax.vmap(inspect_state))(states)]
    bad=np.flatnonzero(~np.isfinite(g).all(axis=1));zero=np.flatnonzero((x==0)&(y>0))
    stack=[]
    if len(bad):
        i=int(bad[0])
        line,c,_,_,_,_=trace(m,states[i])
        with jax.debug_nans(True):
            try:jax.grad(line)(c.search).block_until_ready()
            except FloatingPointError:
                import traceback
                msg=traceback.format_exc()
                (work/'private-stack.log').write_text(msg)
                stack=[v for v in ('_linesearch','sqrt(rows_0 * rows_2)','invalid value (nan) encountered in mul') if v in msg]
    rec=dict(code=code,epoch=e,version=mujoco.__version__,solver_sha256=sha(Path(solver.__file__)),formula_present='sqrt(rows_0 * rows_2)' in inspect.getsource(solver._linesearch),
          finite_forward=bool(np.isfinite(z).all()),forward_sha256=hashlib.sha256(z.tobytes()).hexdigest(),trajectory_rows=16,
          zero_proxy=zero.tolist(),nonfinite_rows=bad.tolist(),trace_hits=stack,params_sha256=proof['params_sha256'])
    print(rec,flush=True);write(work/'line.json',rec)
if __name__=='__main__':check()
