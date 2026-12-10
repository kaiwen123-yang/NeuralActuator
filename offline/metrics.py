"""Cross-check each released trajectory against its own CSV and JSON. No reference numbers are inputs."""
from pathlib import Path
import sys, hashlib, json, math, re
import numpy as np
import pandas as pd
import yaml
from inventory import KIT, REV, git, save, split, tab

WEIGHTS=dict(weight_all='omx_weight_all_ema.pkl',force_sensor='omx_force_sensor.pkl',
    no_load_no_gripper='omx_no_load_no_gripper.pkl',no_load_with_gripper='omx_no_load_with_gripper.pkl',
    motor_condition='omx_motor_condition.pkl',so101_weight='so101_weight.pkl',franka_lift_hold='franka_lift_hold.pkl')
COUNTS=dict(zip(WEIGHTS,(9,12,8,2,4,6,5)))
WINDOWS=(100,300,500,600,'full')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def mean(x):return float(np.mean(x)) if len(x) else None
def ratio(x,n):return float(x/n) if n else None
def avg(rows,k):return mean([r[k] for r in rows if r.get(k) is not None])
def load_csv(src,group,cfg,path):
    df=pd.read_csv(src/path)
    df.columns=df.columns.str.strip()
    if group.startswith('franka'):
        df=df.iloc[int(len(df)*cfg['trim_start']):int(len(df)*(1-cfg['trim_end']))].reset_index(drop=True)
    return df

def gt(df):
    raw=df[['force_x','force_y','force_z']].to_numpy(float)
    if not np.isfinite(raw).all():raise ValueError('non-finite label')
    return np.where(raw==-999,0,raw)

def gate_stats(label,p):
    # Upstream threshold for label creation and gate accuracy, distinct from force magnitude alarms.
    g=p>.5
    tn=int((~label & ~g).sum()); fp=int((~label & g).sum())
    tp=int((label & g).sum()); fn=int((label & ~g).sum())
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                fpr=ratio(fp,tn+fp),f1=ratio(2*tp,2*tp+fp+fn),brier=mean((p-label.astype(float))**2))

def payload(df,task,pred,gate,ref):
    on=(ref[:,2]!=0)
    t=df.timestamp.to_numpy()[:-1]
    vel=df[[f'vel{i}' for i in range(1,5)]].to_numpy()[:-1]
    quiet=np.max(np.abs(vel),axis=1)<.05
    # Require 11 consecutive tagged low-speed readings around a center frame.
    still=np.convolve((on & quiet).astype(int),np.ones(11,dtype=int),mode='same')==11
    zerr=np.abs(pred[:,2]-ref[:,2])
    nominal=int(re.search(r'(\d+)g',task)[1]) if on.any() else 0
    r=dict(task=task,nominal_g=nominal,n=len(t),tagged=int(on.sum()),quiet_tagged=int(still.sum()),
           tagged_z_mae_N=mean(zerr[on]),quiet_z_mae_N=mean(zerr[still]),
           other_tagged_z_mae_N=mean(zerr[on & ~still]),unmarked_z_abs_N=mean(np.abs(pred[~on,2])),
           gate_fpr_unmarked=mean(gate[~on]>.5),gate_recall_tagged=mean(gate[on]>.5),
           force_0p5N_fpr_unmarked=mean(np.linalg.norm(pred[~on],axis=1)>.5))
    for name,idx in [('tagged',on),('quiet',still),('empty',~on if not on.any() else np.zeros_like(on))]:
        if not idx.any():continue
        g=-float(np.median(pred[idx,2]))/9.81*1000
        levels=np.array([0,200,300,400,500])
        r[name+'_estimate_g']=g
        r[name+'_nearest_g']=int(levels[np.argmin(abs(levels-g))])
        r[name+'_correct']=int(r[name+'_nearest_g']==nominal)
    events=[]
    for i in np.flatnonzero(on[1:]!=on[:-1])+1:
        # Count only new crossings sustained for three samples, match in fixed +/-0.5 s.
        candidates=[j for j in range(1,len(on)-2) if abs(t[j]-t[i])<=.5 and
                    (gate[j-1]>.5)!=on[i] and np.all((gate[j:j+3]>.5)==on[i])]
        j=min(candidates,key=lambda a:abs(t[a]-t[i])) if candidates else None
        events.append(dict(task=task,transition='on' if on[i] else 'off',reference_row=int(i+1),
                       reference_s=float(t[i]),gate_row=None if j is None else j+1,
                       delta_ms=None if j is None else 1000*float(t[j]-t[i])))
    return r,events

def analyze(src,base,group,config=None,expected=None):
    cfg=yaml.safe_load((config or src/'configs'/f'{group}.yaml').read_text())
    tasks=split(src,cfg)[2]
    result=json.loads((base/f'{group}_eval.json').read_text())
    side={k:v for k,v in result.items() if k.startswith('CLASSIFICATION_')}
    actual=set(result)-set(side)-{'AVERAGE'}
    assert actual==set(tasks) and (expected is None or len(actual)==expected),(group,actual,set(tasks))
    roll=base/(group+'_rollouts')
    assert {f.name for f in roll.glob('*_rollout.npz')}=={k+'_rollout.npz' for k in tasks}
    so=group.startswith('so101'); fr=group.startswith('franka')
    dim=5 if so else 7 if fr else 4
    rows=[]; gate_rows=[]; loads=[]; changes=[]; ids=[]; groups={}
    for task,path in tasks.items():
        df=load_csv(src,group,cfg,path)
        f=roll/f'{task}_rollout.npz'
        with np.load(f,allow_pickle=False) as d:
            assert all(np.isfinite(d[k]).all() for k in d.files),f
            sim,q,pred,ref,gate,cond=(d[k] for k in ('sim_q','gt_q','force_pred','force_gt','gate','cond'))
        n=len(df)-1
        assert n==result[task]['n_steps'] and n>0 and pred.shape==ref.shape==(n,3) and gate.shape==(n,)
        assert ((gate>=0)&(gate<=1)).all() and len(sim)==len(q)==len(cond)==n
        xyz=gt(df)
        np.testing.assert_allclose(ref,xyz[:-1],rtol=1e-5,atol=1e-5)
        rawq=df[[f'pos{i}' for i in range(1,(6 if so else dim)+1)]].to_numpy()[1:]
        np.testing.assert_allclose(q[:,:rawq.shape[1]],rawq,rtol=1e-5,atol=1e-6)
        if not so:
            rawgr=df.gripper_width.to_numpy()[1:]*.04 if fr else df.aperture.to_numpy()[1:]/1000
            np.testing.assert_allclose(q[:,7 if fr else 5],rawgr,rtol=1e-5,atol=1e-6)
        deg=np.abs(np.rad2deg(sim[:,:dim]-q[:,:dim]))
        grip=abs(sim[:,dim]-q[:,7 if fr else 5])*1000 if not so else abs(np.rad2deg(sim[:,5]-q[:,5]))
        err=abs(pred-ref); lab=np.linalg.norm(ref,axis=1)>.01
        supervised=float(cfg.get('force_loss_weight',0))>0
        force_available=supervised and result[task].get('Force') is not None
        ids.append(dict(group=group,task=task,source=path,n=n,rollout_sha256=digest(f),json_sha256=digest(base/f'{group}_eval.json')))
        for window in WINDOWS:
            limit=n if window=='full' else window
            if limit>n:continue
            key='' if window=='full' else '@'+str(window)
            source='official' if 'J1'+key in result[task] else 'NPZ-only'
            row=dict(group=group,task=task,window=window,n=limit,source=source)
            joints=deg[:limit].mean(axis=0)
            check={f'J{i+1}':float(x) for i,x in enumerate(joints)}
            check[f'J{dim+1}']=mean(grip[:limit])
            if force_available:
                a=err[:limit]
                check.update(Force=float(a.mean()),ForceZ=mean(a[:,2]))
                row.update(xyz_N=check['Force'],Fx_N=mean(a[:,0]),Fy_N=mean(a[:,1]),Fz_N=check['ForceZ'],
                           paired_t1_xyz_N=float(abs(pred[:limit]-xyz[1:limit+1]).mean()),positive_frames=int(lab[:limit].sum()))
            if source=='official':
                for k,v in check.items():
                    target=result[task][k+key]
                    if not math.isclose(v,target,abs_tol=2e-5,rel_tol=1e-5):
                        raise ValueError((group,task,k+key,v,target))
            row.update({f'J{i+1}_deg':float(x) for i,x in enumerate(joints)})
            row['arm_deg']=float(joints.mean())
            row['jaw_deg' if so else 'finger_replay_mm' if fr else 'finger_mm']=mean(grip[:limit])
            rows.append(row)
        if group in ('weight_all','force_sensor','so101_weight','franka_lift_hold','so101_extended','pick_place','lift_hold'):
            label=('contact' if not task.endswith('_ref') else 'ref') if group=='force_sensor' else ('loaded' if lab.any() else 'empty')
            gate_rows.append(dict(group=group,task=task,subset=label,n=n,**gate_stats(lab,gate),
                force_alarm_0p5N_fp=int(((~lab)&(np.linalg.norm(pred,axis=1)>.5)).sum())))
            groups.setdefault(label,[]).append((lab,gate,pred))
        if group=='weight_all':
            item,events=payload(df,task,pred,gate,ref)
            loads.append(item);changes.extend(events)
    for label,v in groups.items():
        lab,gate,pred=(np.concatenate(a) for a in zip(*v))
        gate_rows.append(dict(group=group,task='POOL',subset=label,n=len(lab),**gate_stats(lab,gate),
            force_alarm_0p5N_fp=int(((~lab)&(np.linalg.norm(pred,axis=1)>.5)).sum())))
    return rows,gate_rows,loads,changes,ids

def aggregate(rows):
    ag=[]
    for group in dict.fromkeys(r['group'] for r in rows):
        for w in WINDOWS:
            a=[r for r in rows if r['group']==group and r['window']==w]
            if not a:continue
            subsets={'all':a}
            if group=='weight_all':
                subsets.update(loaded=[r for r in a if 'no_force' not in r['task']],empty=[r for r in a if 'no_force' in r['task']])
            if group=='force_sensor':
                subsets.update(contact=[r for r in a if not r['task'].endswith('_ref')],ref=[r for r in a if r['task'].endswith('_ref')])
            for name,sub in subsets.items():
                if not sub:continue
                ag.append(dict(group=group,window=w,subset=name,tasks=len(sub),steps=sum(r['n'] for r in sub),
                               **{k:avg(sub,k) for k in sub[0] if k.endswith(('_deg','_mm','_N'))}))
    return ag

def weights(run,out):
    src=run/'upstream'/'NeuralActuator'
    pub={s[0]:s[2].replace('sha256:','') for s in (line.split('\t') for line in (run.parent/'records/published.tsv').read_text().splitlines())}
    logs=[]
    for line in (KIT/'weights.sha256').read_text().splitlines():
        h,name=line.split()
        f=(src/'checkpoints' if name in WEIGHTS.values() else run/'extra_weights')/name
        assert digest(f)==h==pub[name],name
        logs.append(dict(file=name,bytes=f.stat().st_size,sha256=h,primary=int(name in WEIGHTS.values()),matches_release=True))
    assert len(logs)==11
    tab(out/'weights.tsv',logs)

def measured(src):
    with np.load(src/'outputs/pick_place_500g_measured.npz',allow_pickle=False) as d:
        assert 'sim_q' not in d
        pred=d['force_pred'];ref=d['force_gt'];gate=d['gate']
        df=pd.read_csv(src/'data/weight/pick_place_object_500g/test/001.csv')
        np.testing.assert_allclose(ref,gt(df)[:-1],atol=1e-5)
        err=np.abs(pred-ref)
        stats,_=payload(df,'pick_place_500g',pred,gate,ref)
        return dict(mode='force_only',xyz_N=float(err.mean()),z_N=float(err[:,2].mean()),**stats)

def main(run,out):
    src=run/'upstream/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV
    out.mkdir(exist_ok=True,parents=True)
    weights(run,out)
    rows=[];gates=[];loads=[];events=[];ids=[]
    for group,expected in COUNTS.items():
        rr,gg,ll,ee,ii=analyze(src,src/'outputs',group,expected=expected)
        rows+=rr;gates+=gg;loads+=ll;events+=ee;ids+=ii
    assert len(ids)==46 and len(loads)==9
    agg=aggregate(rows)
    for name,data in [('tasks',rows),('means',agg),('gate',gates),('payload',loads),('transitions',events),('artifacts',ids)]:
        tab(out/(name+'.tsv'),data)
    save(out/'force_only.json',measured(src))
    save(out/'verification.json',dict(groups=COUNTS,rollouts=len(ids),step_count=sum(r['n'] for r in ids),available_windows=len(rows),
        tagged_equal_task_z_N=avg(loads,'tagged_z_mae_N'),quiet_equal_task_z_N=avg(loads,'quiet_z_mae_N'),
        compared_to_csv=['length','arm','finger_or_jaw','force'],compared_to_json=['arm','finger_or_jaw','force','force_z'],
        checks='finite arrays, gate range, task identities and lengths, MAE recomputation, current vs next time',
        missing_windows=[dict(group=r['group'],task=r['task'],n=r['n'],unavailable=[w for w in WINDOWS[:-1] if w>r['n']]) for r in ids if r['n']<600]))
    print('Verified',len(ids),'rollouts and',len(rows),'task x window records')
if __name__=='__main__': main(*(Path(a).resolve() for a in sys.argv[1:]))
