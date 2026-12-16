"""Matched MJX physics controls, including the author evaluator's float32 state casts."""
import os
import numpy as np
import mujoco
from mujoco import mjx
from engine import jax,jnp,pack
from recordings import Split,HERE,ROOT,CONFIG,config,dump,require
from plant import make
from baselines import simulate,controls,calibrate
from evaluate import score_all,archive,units

def build(m):
    model=mjx.put_model(m)
    base=mjx.make_data(model)
    kp,kd=map(jnp.asarray,controls(m))

    def one(q0,f,coef,pd):
        q=pack(q0)
        def step(qv,x):
            q,v=qv
            d=base.replace(qpos=q,qvel=v)
            goal=jnp.concatenate([x[:6],x[37:38]*.001])
            bias=mjx.fwd_velocity(model,mjx.fwd_position(model,d)).qfrc_bias
            u=kp*(goal-q[:7])-kd*v[:7]+bias[:7]
            lin=jnp.concatenate([coef[:,0]*x[13:19]*.001+coef[:,1],jnp.zeros(1)])
            u=jnp.where(pd,u,lin)
            s=jnp.array([5.]*6+[1.5])
            u=jnp.clip(u,-s,s).astype(jnp.float32)
            def sub(i,z):
                data=mjx.step(model,z)
                return data.replace(qpos=data.qpos.astype(jnp.float32),qvel=data.qvel.astype(jnp.float32))
            d=jax.lax.fori_loop(0,4,sub,d.replace(ctrl=u))
            q=jnp.concatenate([d.qpos[:6],jnp.clip(d.qpos[6:7],0,.05),jnp.clip(d.qpos[7:8],-.05,0)])
            v=jnp.nan_to_num(jnp.clip(d.qvel,-10.,10.),nan=0.,neginf=-10.,posinf=10.)
            return (q,v),(q[:7],u)
        return jax.lax.scan(step,(q,jnp.zeros_like(q)),f)[1]
    return jax.jit(jax.vmap(one,(0,0,None,0)))

def main():
    m=make()
    fn=build(m)
    import sys
    gpu=sys.argv[1:]==['--gpu-control']
    require(jax.default_backend()==('gpu' if gpu else 'cpu'),'backend')
    suffix='_gpu' if gpu else ''
    for name in CONFIG:
        config(name)
        split=Split(name,'test')
        coef,n=calibrate(m,Split(name,'train'))
        pairs=sorted(units(split),key=lambda t:t[2]-t[3])
        out={'nominal_pd':{},'current_linear':{}}
        size=12
        for i in range(0,len(pairs),size):
            group=pairs[i:i+size]
            f=np.zeros((size,1024,45),np.float32)
            q=np.zeros((size,7),np.float32)
            for j,(r,k,a,b) in enumerate(group):
                f[j,:b-a-1]=r["feat"][a:b-1]
                q[j]=r["state"][a]
            y,u=jax.device_get(fn(np.tile(q,(2,1)),np.tile(f,(2,1,1)),coef,np.arange(2*size)<size))
            for j,(r,k,a,b) in enumerate(group):
                n=b-a-1
                for index,lab in [(j,'nominal_pd'),(size+j,'current_linear')]:
                    require(np.isfinite(y[index,:n]).all() and np.isfinite(u[index,:n]).all(),"nonfinite")
                    out[lab][(r['id'],k)]=(y[index,:n].copy(),u[index,:n].copy())
            print(name,i+len(group),'of',len(pairs),flush=True)
        report={}
        for lab,values in out.items():
            report[lab]=score_all(split,values)
            print(name,lab,report[lab]['segmented']['mae'],flush=True)
            np.savez_compressed(ROOT/(name+suffix+'_mjx_'+lab+'.npz'),**archive(split,values))
        dump(HERE.parent/'reports/piper5080-r2'/(name+suffix+'_mjx.json'),report)
if __name__=='__main__':main()
