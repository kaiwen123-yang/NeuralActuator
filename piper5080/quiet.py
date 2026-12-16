"""CPU-only diagnostic using quiet *training* histories and the frozen local snapshots."""
import sys,pickle,json,os
from pathlib import Path
import numpy as np
import mujoco as mj
from engine import Engine,features,jax,jnp
from recordings import ROOT,CONFIG,Split,config,dump,require,MANIFEST,sha
from plant import pack
from train import snapshot_hash

def histories(train):
    rows=[]
    for r in train.items:
        ix=[]
        for a,b in r["segs"]:
            if b-a<9: continue
            z=np.lib.stride_tricks.sliding_window_view(r['state'][a:b],9,axis=0)
            still=(np.ptp(np.degrees(z[:,:6]),axis=2).max(1)<.01)&(np.ptp(z[:,6],axis=1)<.0001)
            interior=(z[:,1,-1]>.02)&(z[:,2,-1]<-.02)
            ix.extend(np.flatnonzero(still & interior)+a+8)
        if ix:
            sel=np.array(ix)[np.linspace(0,len(ix)-1,min(len(ix),32),dtype=int)]
            for k in sel:
                rows.append((r['id'],r['feat'][k-8:k+1],r['state'][k]))
    return rows

def main():
    require(jax.default_backend()=='cpu','CPU only')
    e=Engine(config('fixed'))
    def applied(p,h,f,mu,sd):
        n=lambda a:jnp.clip((a-mu)/sd,-10.,10.)
        return e.torque(p,n(h),n(f),None,False)
    fn=jax.jit(jax.vmap(applied,in_axes=(None,0,0,None,None)))
    out={}
    for mode in CONFIG:
        ds=Split(mode,'train')
        samples=histories(ds)
        data=mj.MjData(e.m)
        bias=[]
        for _,_,q in samples:
            data.qpos[:]=pack(q);data.qvel[:]=0
            mj.mj_forward(e.m,data)
            bias.append(data.qfrc_bias[:6].copy())
        g=np.array(bias)
        f=np.stack([a[1] for a in samples])
        # The current feature uses zero simulated velocity, just as at evaluation start.
        feat=f[:,-1].copy();feat[:,19:25]=0
        ids=np.array([a[0]for a in samples])
        trials=np.unique(ids)
        avg=lambda z:np.mean([np.mean(z[ids==i],0) for i in trials],0)
        rec=dict(quiet_histories=len(samples),trajectories=len(trials),gravity_Nm=avg(g).tolist(),methods={})
        for tag in sys.argv[2:]:
            file=ROOT/sys.argv[1]/mode/(tag+'.pkl')
            with file.open("rb") as stream:ck=pickle.load(stream)
            require(ck['identity']['dataset']==MANIFEST and ck['identity']['name']==mode
                    and ck['identity']['code']==snapshot_hash(),'checkpoint')
            mu,sd=ck['normalization']
            act=[]
            for start in range(0,len(f),64):
                sel=np.minimum(np.arange(start,start+64),len(f)-1)
                act.append(np.asarray(fn(ck['params'],f[sel,:8],feat[sel],mu,sd)))
            u=np.vstack(act)[:len(f),:6]
            # Nonphysical diagnostic only. An implicit surrogate is not torque ground truth.
            mismatch=u-g
            rec['methods'][tag]=dict(epoch=ck['epoch'],mean_proxy=avg(u).tolist(),
                abs_difference_to_static_Nm=avg(abs(mismatch)).tolist(),
                mean_abs_proxy_over_abs_static_J2_J3=(avg(abs(u))[1:3]/avg(abs(g))[1:3]).tolist())
            print(mode,tag,len(samples),'gravity',avg(g).round(3),'proxy',avg(u).round(3),
                  'abs difference',avg(abs(mismatch)).round(3),flush=True)
        out[mode]=rec
    dump(Path(__file__).resolve().parent.parent/'reports/piper5080-r2/diagnostics/quiet.json',out)

if __name__=='__main__':main()
