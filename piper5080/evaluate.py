"""Discontinuous recordings are evaluated as independent unpadded rollouts."""
import numpy as np
from recordings import require

SCALE=np.array([180/np.pi]*6+[1000.])
HORIZONS=(100,300,600)
def units(data, horizon=0):
    # Full: length-weight across all continuous segments within a file.
    # @T: first continuous segment with eight observed history samples plus T targets.
    for trial in data.items:
        for j,(a,b) in enumerate(trial['segs']):
            if b-a<2:continue
            if horizon:
                if b-a<horizon+9:continue
                # Keep the same zero-padded rollout origin as the upstream evaluator.
                b=a+horizon+1
            yield trial,j,a,b
            if horizon:break

def raw_predictions(e,state,stats,data):
    import jax
    pairs=list(units(data))
    size=16
    # Packing similar-length scans by sorting only affects compute, not averaging.
    pairs.sort(key=lambda r:r[3]-r[2],reverse=True)
    output={}
    for i in range(0,len(pairs),size):
        group=pairs[i:i+size]
        # Limit padding. This comparison covers all P3 segments without truncation.
        length=1024
        need=max(b-a-1 for _,_,a,b in group)
        if need>length:length=2048
        if need>length:length=4096
        require(need<=length,'insufficient eval shape')
        feats=np.zeros((size,length,45),dtype=np.float32)
        q0=np.zeros((size,7),dtype=np.float32)
        for k,(r,j,a,b) in enumerate(group):
            feats[k,:b-a-1]=r['feat'][a:b-1]
            q0[k]=r['state'][a]
        pred,u=jax.device_get(e.predict(state,feats,q0,stats))
        for k,(r,j,a,b) in enumerate(group):
            n=b-a-1
            pp,uu=pred[k,:n],u[k,:n]
            require(np.isfinite(pp).all() and np.isfinite(uu).all(),'invalid evaluation')
            output[(r['id'],j)]=(pp.copy(),uu.copy())
    return output

def score(data,output,horizon=0):
    err={}
    for r,j,a,b in units(data,horizon):
        pred=output[(r['id'],j)][0][:b-a-1]
        gt=r['state'][a+1:b]
        require(pred.shape==gt.shape and np.isfinite(pred).all(),'invalid evaluation shape')
        err.setdefault(r['id'],[]).append((pred-gt)*SCALE)
    tasks={}
    for key,arrays in err.items():
        d=np.vstack(arrays)
        tasks[key]=dict(n=len(d),mae=np.abs(d).mean(axis=0).tolist(),
                        rmse=np.sqrt((d*d).mean(axis=0)).tolist(),peak=np.abs(d).max(axis=0).tolist())
    if not tasks:return None
    mean=np.mean([v['mae'] for v in tasks.values()],axis=0)
    return dict(files=len(tasks),steps=sum(v['n'] for v in tasks.values()),mae=mean.tolist(),
                mean_arm_deg=float(mean[:6].mean()),max_mean_arm_deg=float(max(mean[:6])),
                worst_arm_deg=float(max(max(t['mae'][:6]) for t in tasks.values())),
                worst_slide_mm=float(max(t['mae'][6] for t in tasks.values())),tasks=tasks)

def score_all(data,output):
    return {str(h) if h else 'segmented':score(data,output,h) for h in (0,*HORIZONS)}

def archive(data,output):
    result={}
    for r in data.items:
        prefix=r['id']
        q=np.full(r['state'].shape,np.nan)
        u=np.full_like(q,np.nan)
        anchored=np.zeros(len(q),bool)
        for j,(a,b) in enumerate(r['segs']):
            if b-a<2:continue
            y,t=output[(prefix,j)]
            q[a]=r['state'][a]; anchored[a]=True
            q[a+1:b]=y; u[a:b-1]=t
        result[prefix+'_q']=q
        result[prefix+'_u']=u
        result[prefix+'_start']=anchored
    return result
