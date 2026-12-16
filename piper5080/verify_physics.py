"""CPU checks for kinematics, actual MJX transitions, sample isolation and source identity."""
import sys
import numpy as np
import mujoco as mj
from engine import jax,jnp,Engine,features
from recordings import config,HERE,ROOT,UP,Split,require,dump,sha
from plant import make,pack,step,generate,independent
from evaluate import units

def verify():
    c=config('fixed')
    e=Engine(c)
    require(jax.default_backend()=='cpu','audit runs on CPU')
    m=make(); v=make(True)
    require(np.allclose(m.body_mass,v.body_mass) and np.allclose(m.body_inertia,v.body_inertia),'visual changed mass')
    net=e.net
    require('models.transformer'==type(net).__module__,'author network')
    from models import transformer
    require(sha(transformer.__file__)==sha(UP/'models/transformer.py'),'network shadowed')
    state,key=e.initial()
    params=state[0]
    require(sum(x.size for x in jax.tree.leaves(params))==1444146,'unexpected network')
    dummy=net.apply(params,jnp.zeros((2,360)),jnp.zeros((2,45)))
    require([x.shape for x in dummy[:-1]]==[(2,7),(2,3),(2,3),(2,1),(2,7)],'heads')
    _,links=generate(ROOT.parent/'private/piper_h_with_gripper.urdf')
    fn=jax.jit(e.advance)
    errors=[];checks=0
    from mujoco import mjx
    @jax.jit
    def full_state(d,u):
        z=d.replace(ctrl=u)
        z=jax.lax.fori_loop(0,4,lambda _,a:mjx.step(e.model,a),z)
        q=z.qpos.at[6].set(jnp.clip(z.qpos[6],0,.05)).at[7].set(jnp.clip(z.qpos[7],-.05,0))
        return z.replace(qpos=q,qvel=jnp.clip(z.qvel,-10.,10.))
    live=[];byid={};interior=[];edge=[]
    rng=np.random.default_rng(20261216)
    for name in ('fixed','moving'):
        for split in ('train','validation','test'):
            ds=Split(name,split)
            for h in (128,192,256):
                for _ in range(10):
                    ids,starts=ds.draw(rng,h)
                    for i,lo in zip(ids,starts):
                        require(any(left==lo and i>=lo and i+h<hi for chunks in ds.paths for left,hi in chunks),'split leaks')
                        checks+=1
            if split!='train':continue
            for trial in ds.items[:4]:
                a,b=max(trial['segs'],key=lambda r:r[1]-r[0])
                k=(a+b)//2
                F=trial['feat'][k]
                y=trial['state'][k]
                q=pack(y)
                vel=pack(np.r_[F[19:25],0.])
                np.testing.assert_allclose(features(F,q,vel),F,atol=1e-9)
                d=mj.MjData(m);d.qpos[:]=q;d.qvel[:]=vel
                mj.mj_forward(m,d)
                pose=independent(links,q)[0]['flange_link'][0]
                np.testing.assert_allclose(d.body("flange_link").xpos,pose,atol=1e-9)
                warm=d.qacc_warmstart.copy()
                u=np.r_[np.clip(d.qfrc_bias[:6]+rng.normal(0,.025,6),-5.,5.),.01]
                full=e.base.replace(qpos=q,qvel=vel,qacc_warmstart=warm)
                for i in range(4):
                    full=full_state(full,u)
                    q,vel,warm=map(np.asarray,fn(q,vel,warm,u))
                    step(m,d,u)
                    pair=[float(np.max(abs(d.qpos-q))),float(np.max(abs(d.qvel-vel)))]
                    errors.append(pair)
                    live.append([float(np.max(abs(np.asarray(full.qpos)-q))),float(np.max(abs(np.asarray(full.qvel)-vel)))])
                    byid.setdefault(trial["id"],[]).append([*pair,int(d.nefc)])
                    (edge if d.nefc>1 else interior).append(pair)
    err=np.array(errors)
    result=dict(mjx_carry_max=np.max(live,axis=0).tolist(),per_recording_native_q_v_nefc=byid,
                active_limit_n=len(edge),inactive_limit_n=len(interior),native_parity_pass=bool(err[:,0].max()<1e-5 and err[:,1].max()<1e-3),
                samples_checked=checks,mjx_native_comparisons=len(err),max_abs_q_mixed_units=err[:,0].max(),
                max_abs_v_mixed_units=err[:,1].max(),model_class=type(net).__module__,parameter_count=1444146,
                mujoco=mj.__version__,jax=jax.__version__,solver_iterations=int(m.opt.iterations),
                nq=m.nq,nu=m.nu,dt=float(m.opt.timestep),network_motion=False,actual_robot=False)
    dump(ROOT/'physics_followup.json',result)
    print(result,flush=True)
    require(np.max(live)<1e-9,'MJX state loss')
    if not result['native_parity_pass']: print('Native vs MJX discrepancy retained. Use MJX controls for the primary comparison.')
    dump(HERE.parent/'reports/piper5080-r2/physics.json',result)
if __name__=='__main__':verify()
