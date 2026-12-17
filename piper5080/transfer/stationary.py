"""Training-set static support diagnostic, no update, no torque reference on the device."""
import argparse
import mujoco as mj
from bridge import *
from quiet import histories
from fit import open_ours

def main(step):
    require(jax.default_backend()=='cpu','CPU only')
    engine=Engine(config('fixed'));m=engine.m
    def net(params,z):
        y=engine.net.apply(params,z[:,:8].reshape(len(z),-1),z[:,8],None,ts=.017,training=False)
        return jnp.clip(y[0][:,:6],-5.,5.)
    forward=jax.jit(net)
    record={}
    for mode in CONFIG:
        ds=Split(mode,'train')
        samples=histories(ds)
        d=mj.MjData(m);support=[]
        for _,_,q in samples:
            d.qpos[:]=np.r_[q,-q[6]];d.qvel[:]=0
            mj.mj_forward(m,d)
            support.append(d.qfrc_bias[:6].copy())
        support=np.stack(support)
        ids=np.array([z[0] for z in samples]); keys=np.unique(ids)
        avg=lambda x: np.mean([np.mean(x[ids==key],0) for key in keys],0)
        f=np.stack([z[1]for z in samples]);f[:,-1,19:25]=0.
        mean,std=ds.normalize()
        z=np.clip((f-mean)/std,-10.,10.)
        result=dict(trajectories=len(keys),windows=len(ids),nominal_nm=avg(support).tolist(),runs={})
        for name,p in [('scratch',OLD/mode/'at_000500.pkl')]+[(f'B{i}',RUN/mode/f'at_{i:06d}.pkl') for i in range(0,step+1,100)]:
            if name=='scratch':
                require(sha(p)==read(R2/'pause.json')['groups'][mode]['hash_sha256'][p.name],'reference altered')
            ck=open_ours(p)
            require(all(np.array_equal(a,b) for a,b in zip((mean,std),ck['normalization'])),'norm')
            vals=[]
            for k in range(0,len(z),64):
                rows=np.minimum(k+np.arange(64),len(z)-1)
                vals.append(np.array(forward(ck['params'],z[rows])))
            u=np.vstack(vals)[:len(z)]
            result['runs'][name]=dict(proxy=avg(u).tolist(),mean_abs_gap=avg(abs(u-support)).tolist())
            if name=='B0':
                old=read(REPORT/'mapping.json')['groups'][mode]['initial_quiet']['proxy']
                require(np.max(abs(avg(u)-old))<1.e-5,'initial CPU discrepancy')
        record[mode]=result
        print(mode,'static J3',result['nominal_nm'][2],[(k,round(x['proxy'][2],4))for k,x in result['runs'].items()])
    dump(REPORT/f'quiet_{step:03d}.json',record)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('step',type=int,choices=[100,300,500])
    main(a.parse_args().step)
