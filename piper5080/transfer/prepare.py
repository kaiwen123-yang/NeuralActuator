"""Verify both official-to-PiPER transfers before taking any optimizer step."""
from bridge import *
from range_check import report, MARGIN
import mujoco as mj
from engine import features
from train import stamp

def init():
    device=gpu_check()
    e=Engine(config('fixed'))
    m=e.m
    d=mj.MjData(m);mj.mj_forward(m,d)
    require(np.allclose(d.xaxis[list(AX)],[[0,0,1],[0,1,0],[0,1,0],[0,1,0]],atol=2e-5),'axis mapping')
    cfg=dict(upstream=REV,manifest=MANIFEST,device=device,source_to_H_features={str(k):v for k,v in sorted(X.items())},
        input_index_base=0,output_indices=Y,axis_H_at_zero=d.xaxis[:6].round(7).tolist(),omitted=[4,14,19,24,29],
        zero_input_rows=sorted(set(range(45))-set(X.values())),raw_weights=True,model_code=snapshot_hash(),groups={})
    (p,_,_),_=e.initial()
    both=[]
    for n in CONFIG:
        ds={k:Split(n,k) for k in ('train','validation','test')}
        st=compatible(n,ds)
        prior=official(n)
        weights,info=adapt(prior,p)
        diff=equivalence(e,prior,weights,ds['train'],st)
        margin=report(np.vstack([ds[x].Q[:,:6] for x in ['train','validation']]),m.jnt_range[:6])
        require(margin['passed'] and MARGIN==.05,'joint margins')
        path=RUN/n
        path.mkdir(exist_ok=True,parents=True)
        require(not (path/'steps.jsonl').exists(),'existing training run')
        info.update(source=SOURCE[n],source_sha256=TRUSTED[n],equivalence_max_abs=diff,
            train_stats=read(R2/'inputs.json')[n]['stats_sha256'],margin=margin,
            splits={tag:data.audit() for tag,data in ds.items()})
        save_file(path/'at_000000.pkl',dict(params=weights,normalization=st,step=0,name=n,dataset=MANIFEST))
        info['converted_sha256']=sha(path/'at_000000.pkl')
        cfg['groups'][n]=info
        print(stamp(),n,'mapped',diff,info['converted_sha256'],flush=True)
        both.append((n,ds,st,weights,path))
    dump(REPORT/'mapping.json',cfg)
    for n,ds,st,weights,path in both:
        r=evaluate(e,n,0,weights,st,ds['test'],path)
        info=cfg['groups'][n]
        info['initial_metrics']={key:dict(arm_deg=x['mean_arm_deg'],finger_mm=x['mae'][6],files=x['files']) for key,x in r['scores'].items()}
        info['initial_rollout_sha256']=sha(path/'at_000000.npz')
        # Static balance check on training histories. This is not measured torque.
        import quiet
        histories=quiet.histories(ds['train'])
        f=np.stack([x[1] for x in histories])
        f[:,-1,19:25]=0
        z=np.clip((f-st[0])/st[1],-10,10)
        idx=np.array([x[0] for x in histories])
        avg=lambda a:np.mean([np.mean(a[idx==key],axis=0) for key in np.unique(idx)],axis=0)
        g=[];u=[]
        for _,_,q in histories:
            d.qpos[:]=np.r_[q,-q[6]];d.qvel[:]=0
            mj.mj_forward(m,d);g.append(d.qfrc_bias[:6].copy())
        for k in range(0,len(z),64):
            inp=z[np.minimum(k+np.arange(64),len(z)-1)]
            o=e.net.apply(weights,jnp.asarray(inp[:,:8].reshape(64,-1)),jnp.asarray(inp[:,8]),None,ts=.017,training=False)
            u.append(np.asarray(o[0])[:,:6].clip(-5,5))
        tor=np.vstack(u)[:len(idx)]
        require(np.isfinite(tor).all(),'quiet numbers')
        info['initial_quiet']=dict(windows=len(idx),nominal_nm=avg(np.array(g)).tolist(),
            proxy=avg(tor).tolist(),mae=avg(np.abs(tor-np.array(g))).tolist())
        print(n,'J3 quiet',info['initial_quiet']['proxy'][2],flush=True)
    cfg['verified']=stamp()
    dump(REPORT/'mapping.json',cfg)
    print('PREPARED',stamp())

if __name__=='__main__':init()
