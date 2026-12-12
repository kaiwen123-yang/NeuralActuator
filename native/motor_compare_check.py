"""Validate six original motor CLI outputs directly against per-frame arrays and CSVs."""
from pathlib import Path
import sys, json, shutil
import numpy as np
import yaml
from motor_compare import inputs, EXPECTED
from motor_xi_cpu import ROOT, sha, save
sys.path.insert(0,str(ROOT/'offline'))
from inventory import tab
from metrics import analyze

def read(f):
    return json.loads(f.read_text())

def main(d,c,out):
    assert (d/'complete').exists()
    u,cfg,conf,weights=inputs(d,c)
    out.mkdir()
    results=out/'scores'
    results.mkdir()
    reference=read(c/'verified/paper.json')['ours']
    assert np.allclose([reference[k] for k in ('accuracy','precision','recall','auc_roc')],[.91,.845,.962,.95])
    summary,detail,bad,windows,checks,deltas=[],[],[],[],[],[]
    for name in weights:
        for v in ['raw','ema']:
            tag=name+'-'+v
            f=d/'eval'/tag
            rec=read(f/'run.json')
            log=(f/'eval.log').read_text()
            assert rec['case']==tag and rec['check']=='pass' and rec['exit_code']==0 and rec['sha256']==EXPECTED[name]
            assert 'JAX_DEVICES [CpuDevice' in log and 'JAX_X64 False' in log
            assert ('Using EMA parameters from checkpoint' in log)==(v=='ema')
            use=cfg if v=='raw' else f/'motor_condition_ema.yaml'
            assert sha(use)==rec['eval_config'] and yaml.safe_load(use.read_text())==(conf if v=='raw' else dict(conf,use_ema_params=True))
            path=f/'motor_condition_eval.json'
            j=read(path)
            assert sha(path)==rec['json_sha256']
            old={'26500-raw':'best_train-raw','26500-ema':'best_train-ema','official-raw':'official-raw'}.get(tag)
            if old:
                assert sha(c/'eval'/old/path.name)==sha(path)
            rec['identical_to_previous_json']=True if old else 'NA'
            checks.append(rec)
            shutil.copyfile(path,results/(tag+'.json'))
            _,_,_,_,ids=analyze(u,f,'motor_condition',use,4)
            scores=[]
            labels=[]
            per=[]
            for item in ids:
                t=item['task']
                q=j[t]
                zpath=f/'motor_condition_rollouts'/(t+'_rollout.npz')
                assert q['has_force'] and q['ForceAxis']=='ALL'
                with np.load(zpath,allow_pickle=False) as z:
                    p=z['cond'][:,2].astype(float)
                    n=len(p)
                    assert n==q['n_steps'] and ((p>=0)&(p<=1)).all()
                    assert ('degrade' in t)==('degrade' in conf['test_datasets'][t])
                    y=np.full(n,'degrade' in t)
                    scores.extend(p)
                    labels.extend(y)
                    err=np.flatnonzero((p<.5)!=y)
                    for i in err:
                        bad.append(dict(case=tag,task=t,index_zero=i,p_normal=p[i],error='FN' if y[i] else 'FP'))
                    force=np.abs(z['force_pred']-z['force_gt'])
                    joint=np.abs(np.rad2deg(z['sim_q'][:,:4]-z['gt_q'][:,:4]))
                    grip=np.abs(z['sim_q'][:,4]-z['gt_q'][:,5])*1000
                    for window in [10,100,200,300,400,500,600,'full']:
                        k=n if window=='full' else window
                        suffix='' if window=='full' else '@'+str(k)
                        a=[q[x+suffix] for x in ('J1','J2','J3','J4','J5','Force','ForceZ')]
                        np.testing.assert_allclose(a,[*joint[:k].mean(0),grip[:k].mean(),force[:k].mean(),force[:k,2].mean()],atol=2e-5,rtol=1e-5)
                        windows.append(dict(case=tag,task=t,window=window,n=k,J1=a[0],J2=a[1],J3=a[2],J4=a[3],
                                            arm_deg=np.mean(a[:4]),finger_mm=a[4],Force_N=a[5],Fz_N=a[6]))
                    row=dict(windows[-1],incorrect=len(err),worst_joint=max(a[:4]),Fx_N=force[:,0].mean(),Fy_N=force[:,1].mean(),
                             npz_sha256=sha(zpath))
                    detail.append(row)
                    per.append(row)
            p=np.array(scores)
            y=np.array(labels)
            assert len(y)==5062 and y.sum()==2113
            hit=p<.5
            tp,tn,fp,fn=[int(x.sum()) for x in (hit&y,~hit&~y,hit&~y,~hit&y)]
            normal=np.sort(p[~y])
            lo=np.searchsorted(normal,p[y])
            hi=np.searchsorted(normal,p[y],side='right')
            auc=float(np.mean(1-(lo+hi)/(2*len(normal))))
            metrics=dict(accuracy=(tp+tn)/len(p),precision=tp/(tp+fp),recall=tp/(tp+fn),auc_roc=auc)
            native=j['CLASSIFICATION_J3']
            assert all(native[k]==v for k,v in dict(tp=tp,tn=tn,fp=fp,fn=fn).items())
            for k,x in metrics.items():
                assert abs(x-native[k])<1e-7,(tag,k,x,native[k])
            mean={k:np.mean([q[k] for q in per]) for k in ('J1','J2','J3','J4','arm_deg','finger_mm','Force_N','Fz_N')}
            mx={k:max(q[k] for q in per) for k in ('worst_joint','finger_mm','Force_N','Fz_N')}
            pos_ok=mx['worst_joint']<conf['target_mae_threshold'] and mx['finger_mm']<conf['target_gripper_threshold']
            force_ok=mx['Force_N']<conf['target_force_threshold']
            class_ok=metrics['accuracy']>=conf['target_condition_threshold']
            summary.append(dict(case=tag,**metrics,auc_author=native['auc_roc'],tp=tp,tn=tn,fp=fp,fn=fn,**mean,
                            worst_joint_deg=mx['worst_joint'],worst_finger_mm=mx['finger_mm'],worst_Force_N=mx['Force_N'],
                            position_ok=pos_ok,force_ok=force_ok,class_ok=class_ok,all_ok=pos_ok and force_ok and class_ok))
    official=next(x for x in summary if x['case']=='official-raw')
    for r in summary:
        for k in metrics:
            scale=1 if k=='auc_roc' else 100
            deltas.append(dict(case=r['case'],metric=k,value=scale*r[k],paper=scale*reference[k],official_raw=scale*official[k],
                           delta_paper=scale*(r[k]-reference[k]),delta_official=scale*(r[k]-official[k]),
                           unit='AUC' if scale==1 else 'percent_and_pp'))
    assert len(windows)==192 and len(detail)==24 and sum(q['n'] for q in detail)==30372
    for name,a in [('summary',summary),('by-task',detail),('errors',bad),('windows',windows),('checks',checks),('deltas',deltas)]:
        tab(out/(name+'.tsv'),a)
    save(out/'verification.json',dict(runs=len(summary),rollouts=len(detail),windows=len(windows),verified_frames=30372,
        unique_test_frames=5062,per_run_positive=2113,per_run_negative=2949,paper='arXiv:2607.11734v2 S4.T11',
        counts_and_auc_verified=True,full_and_prefix_mae_verified=True,prior_json_matches=3))
if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
