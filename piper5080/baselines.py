"""Common segments and scoring for four explicit engineering controls."""
import numpy as np
import mujoco as mj
from pathlib import Path
from recordings import HERE,ROOT,Split,config,require,dump,CONFIG
from evaluate import units,score_all,archive
from plant import make,pack,step

LABELS=('hold','target','nominal_pd','current_linear')

def calibrate(m,train):
    require(train.name=='train','train only')
    d=mj.MjData(m)
    pairs=[]
    for trial in train.items:
        for a,b in trial['segs']:
            if b-a<5:continue
            q=pack(trial['state'][a:b])
            dq=np.gradient(q,.017,axis=0)
            ddq=np.gradient(dq,.017,axis=0)
            y=np.zeros((b-a,6))
            for i in range(2,b-a-2):
                d.qpos[:]=q[i]; d.qvel[:]=dq[i];d.qacc[:]=ddq[i]
                mj.mj_inverse(m,d)
                y[i]=d.qfrc_inverse[:6]
            pairs.append((trial['feat'][a+2:b-2,13:19]*.001,y[2:-2]))
    X=np.vstack([p[0] for p in pairs]);Y=np.vstack([p[1] for p in pairs])
    coef=np.array([np.linalg.lstsq(np.c_[X[:,k],np.ones(len(X))],Y[:,k],rcond=None)[0] for k in range(6)])
    require(np.isfinite(coef).all(),"calibration failed")
    return coef,len(X)

def controls(m):
    # Preregistered critically damped diagonal reference at 2 Hz around zero.
    d=mj.MjData(m)
    d.qpos[6:]=[.01,-.01]
    mj.mj_forward(m,d)
    M=np.zeros((8,8))
    try:mj.mj_fullM(m,d,M)
    except TypeError:mj.mj_fullM(m,M,d.qM)
    mass=M.diagonal()[:7].copy()
    mass[6]*=2
    wn=2*np.pi*2
    return mass*wn**2,np.maximum(0.,2*wn*mass-m.dof_damping[:7])

def simulate(split,m,coef):
    kp,kd=controls(m)
    result={s:{} for s in LABELS}
    for rec,j,start,end in units(split):
        k=(rec['id'],j)
        n=end-start-1
        q0=rec['state'][start]
        feat=rec['feat'][start:end-1]
        goals=np.c_[feat[:,:6],feat[:,37]/1000.]
        result['hold'][k]=(np.tile(q0,(n,1)),np.zeros((n,7)))
        result['target'][k]=(goals,np.zeros((n,7)))
        for method in ('nominal_pd','current_linear'):
            d=mj.MjData(m);d.qpos[:]=pack(q0)
            q=np.empty_like(goals);us=np.empty_like(goals)
            for i in range(n):
                if method=='current_linear':
                    # No gripper current on this unit. A passive jaw is reported
                    # separately; do not interpret its error as an effort estimate.
                    u=np.r_[coef[:,0]*feat[i,13:19]*.001+coef[:,1],0.]
                else:
                    mj.mj_forward(m,d)
                    u=d.qfrc_bias[:7]+kp*(goals[i]-d.qpos[:7])-kd*d.qvel[:7]
                q[i]=step(m,d,u);us[i]=d.ctrl
            result[method][k]=(q,us)
    return result

def run(name,where):
    config(name)
    m=make()
    train=Split(name,'train'); test=Split(name,'test')
    coef,n=calibrate(m,train)
    kp,kd=controls(m)
    output=simulate(test,m,coef)
    detail=dict(split=name,segments=len(test.slices),calibration_samples=n,
                calibration_source=train.names,ols_slope_intercept=coef.tolist(),
                nominal_kp=kp.tolist(),nominal_kd=kd.tolist(),
                current_grip='passive; no jaw current measured',method={})
    for method,values in output.items():
        scores=score_all(test,values)
        detail['method'][method]=scores
        print(name,method,{k:[v['files'],round(v['mean_arm_deg'],5),round(v['mae'][6],5)] if v else None
                            for k,v in scores.items()},flush=True)
        np.savez_compressed(ROOT/(name+'_'+method+'.npz'),**archive(test,values))
    dump(where/(name+'_baselines.json'),detail)

if __name__=='__main__':
    for name in CONFIG:run(name,HERE.parent/'reports/piper5080-r2')
