"""Static inverse dynamics range audit on the training positions only."""
import numpy as np
import mujoco as mj
from plant import make,pack
from recordings import Split,CONFIG,HERE,ROOT,dump,require

def inspect():
    out={}
    m=make()
    d=mj.MjData(m)
    for name in CONFIG:
        data=Split(name,'train')
        bias=np.empty((len(data.Q),6))
        for k,q in enumerate(data.Q):
            d.qpos[:]=pack(q)
            d.qvel[:]=0
            mj.mj_forward(m,d)
            bias[k]=d.qfrc_bias[:6]
        require(np.isfinite(bias).all(),'finite')
        over=np.abs(bias)>5
        out[name]=dict(n=len(bias),min_nm=bias.min(0).tolist(),max_nm=bias.max(0).tolist(),
              beyond_omx_clip_samples=over.sum(0).tolist(),beyond_omx_clip_fraction=over.mean(0).tolist(),
              max_excess_nm=np.maximum(0,np.abs(bias)-5.).max(0).tolist())
    print(out,flush=True)
    dump(HERE.parent/'reports/piper5080-r2/static_capacity.json',out)
if __name__=='__main__':inspect()
