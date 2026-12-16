"""Extend the pinned OMX no-load model-range check to all six PiPER H arm axes."""
import numpy as np
from recordings import HERE,CONFIG,UP,Split,config,dump,require,sha
from plant import make
MARGIN=.05

def report(q,span):
    low,high=span.T
    require(q.shape[1]==6 and np.isfinite(q).all() and np.all(high>low),'range inputs')
    passed=(q.min(0)>=low+MARGIN)&(q.max(0)<=high-MARGIN)
    return dict(passed=bool(passed.all()),pass_axis=passed.tolist(),samples=len(q),
                distance_min_rad=np.minimum(q.min(0)-low,high-q.max(0)).tolist(),
                outside_margin=((q<low+MARGIN)|(q>high-MARGIN)).sum(0).tolist(),
                outside_range=((q<low)|(q>high)).sum(0).tolist())

def verify():
    config('fixed')
    src=make(audit_original=True)
    cur=make()
    require(np.all(cur.jnt_limited==1) and np.array_equal(src.jnt_limited,cur.jnt_limited),'joint limits disabled')
    diff=np.argwhere(src.jnt_range!=cur.jnt_range)
    require(diff.tolist()==[[1,0],[2,1]],'unexpected joint change')
    for k in ('body_mass','body_inertia','dof_armature','dof_damping','actuator_ctrlrange','eq_data'):
        require(np.array_equal(getattr(src,k),getattr(cur,k)),'changed '+k)
    result=dict(margin_rad=MARGIN,urdf_range_rad=src.jnt_range[:6].tolist(),
                simulation_range_rad=cur.jnt_range[:6].tolist(),
                source_sha256=sha(UP/'train_actuator_diffsim.py'),test_used_for_limits=False,groups={})
    for name in CONFIG:
        config(name)
        q=[Split(name,k).Q[:,:6] for k in ('train','validation')]
        result['groups'][name]={}
        for split,x in zip(('train','validation','combined'),[*q,np.vstack(q)]):
            old=report(x,src.jnt_range[:6])
            new=report(x,cur.jnt_range[:6])
            result['groups'][name][split]=dict(original=old,offline=new)
            print('range check',name,split,len(x),old['outside_margin'],new['outside_margin'],flush=True)
            require(new['passed'],'author 0.05 rad data-to-model margin failed')
    dump(HERE.parent/'reports/piper5080-r2/ranges.json',result)
    return result

if __name__=='__main__':verify()
