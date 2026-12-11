"""Independent checks on the official CPU evaluation files, without changing upstream code."""
from pathlib import Path
import sys,os,json,hashlib,shutil,statistics as st,subprocess,math
import numpy as np,yaml
from motor_xi_cpu import ROOT,REV,CFG,CLI,REF,sha,save
sys.path.insert(0,str(ROOT/'offline'))
from inventory import tab,git
from metrics import analyze
keys=['accuracy','precision','recall','auc_roc']
def read(p):return json.loads(p.read_text())
def check(snap,dest):
    r=snap.parent; src=r/'upstream/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','--name-only','HEAD','--','.')
    assert (snap/'complete').is_file() and (snap/'assess.exit').read_text().strip()=='0'
    cap=read(snap/'capture.json');epochs=read(snap/'epoch-mapping.json')
    cfg=src/'configs/motor_condition.yaml';config=yaml.safe_load(cfg.read_text())
    assert sha(cfg)==CFG and sha(src/'evaluate_actuator.py')==CLI
    table=next(t for k,t in read(r/'review/paper-tables.json') if k=='S4.T11')
    methods=['threshold','svm','random_forest','ours']
    refs={name:{k:float(line.split()[j+1].rstrip('%'))/(1 if k=='auc_roc' else 100)
          for k,line in zip(keys,table[1:])} for j,name in enumerate(methods)}
    np.testing.assert_allclose(list(refs['ours'].values()),[.91,.845,.962,.95],rtol=0,atol=1e-14)
    dest.mkdir(exist_ok=False,parents=True);(dest/'outputs').mkdir()
    save(dest/'paper.json',refs)
    for f in ('capture.json','epoch-mapping.json'):shutil.copyfile(snap/f,dest/f)
    official=read(snap/'eval/official-raw/motor_condition_eval.json')['CLASSIFICATION_J3']
    gpu=read(ROOT/'reports/dev2/r1/official/motor_condition_eval.json')['CLASSIFICATION_J3']
    for k in keys:assert abs(official[k]-gpu[k])<1e-7
    summary=[];tasks=[];delta=[];errors=[];baselines=[];windows=[];hashes=[]
    for name in ['best_train-raw','best_train-ema','best_test-raw','best_test-ema','last-raw','last-ema','official-raw']:
        sel,v=name.rsplit('-',1);d=snap/'eval'/name;rec=read(d/'run.json')
        ck=src/'checkpoints/omx_motor_condition.pkl' if sel=='official' else snap/'weights'/cap['files'][sel]['file']
        assert sha(ck)==rec['sha256']==(REF if sel=='official' else cap['files'][sel]['sha256'])
        use=cfg if v=='raw' else d/'motor_condition_ema.yaml'
        assert yaml.safe_load(use.read_text())==(config if v=='raw' else dict(config,use_ema_params=True))
        assert sha(use)==rec['eval_config'] and rec['source']==REV and rec['exit_code']==0
        log=(d/'eval.log').read_text();assert 'JAX_DEVICES [CpuDevice' in log and ('Using EMA parameters from checkpoint'in log)==(v=='ema')
        f=d/'motor_condition_eval.json';assert sha(f)==rec['json_sha256']
        data=read(f);cms=data['CLASSIFICATION_J3']
        bf=d/'baselines.json'
        if not bf.exists():
            with (d/'baselines.log').open('x')as stream:
                subprocess.run([sys.executable,'-B','eval_motor_condition_baselines.py','--ours_json',str(f),'--output',str(bf)],cwd=src,stdout=stream,stderr=subprocess.STDOUT,check=True)
        b=read(bf);assert b['train_windows']==601 and b['test_windows']==152 and b['ours']=={k:cms[k]for k in keys}
        for method in methods[:3]:
            for k in keys:
                value=b['baselines'][method][k];ref=refs[method][k]
                baselines.append(dict(case=name,method=method,metric=k,actual=value,paper=ref,within_display=abs(value-ref)<=(.005 if k=='auc_roc' else .0005)+1e-9))
        for z in (f,bf):shutil.copyfile(z,dest/'outputs'/(name+'-'+z.name))
        hashes.append(dict(**rec,baseline_sha256=sha(bf)))
        win,_,_,_,ids=analyze(src,d,'motor_condition',use,4)
        windows.extend(dict(case=name,**q)for q in win)
        lab=[];pred=[];parts=[]
        for item in ids:
            task=item['task'];q=data[task];file=d/'motor_condition_rollouts'/(task+'_rollout.npz')
            with np.load(file,allow_pickle=False)as z:
                c=z['cond'][:,2].astype(float);n=len(c)
                assert z['cond'].shape==(n,5) and ((c>=0)&(c<=1)).all()
                gt=np.full(n,'degrade' in config['test_datasets'][task])
                assert bool(gt[0])==('degrade' in task)
                lab.append(gt);pred.append(c)
                err=np.abs(z['force_pred']-z['force_gt'])
                assert q['has_force'] and q['ForceAxis']=='ALL'
                np.testing.assert_allclose([err.mean(),err[:,2].mean()],[q['Force'],q['ForceZ']],atol=1e-6)
                bad=np.flatnonzero((c<.5)!=gt)
                for i in bad:errors.append(dict(case=name,task=task,index_zero=int(i),error='FN' if gt[i] else 'FP',p_normal=c[i]))
                worst=max(q[f'J{i}'] for i in range(1,5))
                row=dict(case=name,task=task,n=n,restricted=bool(gt[0]),incorrect=len(bad),J1=q['J1'],J2=q['J2'],J3=q['J3'],J4=q['J4'],
                      worst_deg=worst,grip_mm=q['J5'],Force_N=q['Force'],Fz_N=q['ForceZ'],joint_pass=worst<config['target_mae_threshold'],
                      grip_pass=q['J5']<config['target_gripper_threshold'],force_pass=q['Force']<config['target_force_threshold'],npz_sha256=sha(file))
                tasks.append(row);parts.append(row)
        y=np.concatenate(lab);p=np.concatenate(pred);pos=p<.5
        assert len(p)==5062 and int(y.sum())==2113
        tp,tn,fp,fn=[int(s.sum())for s in (pos&y,~pos&~y,pos&~y,~pos&y)]
        cm=dict(tp=tp,tn=tn,fp=fp,fn=fn);assert all(cms[k]==u for k,u in cm.items())
        normal=np.sort(p[~y]);lo=np.searchsorted(normal,p[y]);hi=np.searchsorted(normal,p[y],side='right')
        auc=float(np.mean(1-(lo+hi)/(2*len(normal))))
        exact=dict(zip(keys,[(tp+tn)/len(y),tp/(tp+fp),tp/(tp+fn),auc]))
        for k in keys:
            assert abs(exact[k]-cms[k])<1e-7,(name,k,exact[k],cms[k])
            scale=1 if k=='auc_roc' else 100
            delta.append(dict(case=name,metric=k,units='AUC' if scale==1 else 'percent_and_pp',measured=exact[k]*scale,paper=refs['ours'][k]*scale,
                       official_cpu=official[k]*scale,minus_paper=(exact[k]-refs['ours'][k])*scale,minus_official=(cms[k]-official[k])*scale,meets_paper=exact[k]>=refs['ours'][k]))
        row=dict(case=name,step=epochs[sel]['inferred_zero_based_epoch']if sel!='official'else None,**exact,**cm,auc_author=cms['auc_roc'],cross_class_ties=int((hi-lo).sum()),
                meets_XI=all(exact[k]>=refs['ours'][k]for k in keys),perfect=(fp+fn==0),worst_deg=max(t['worst_deg']for t in parts),worst_grip_mm=max(t['grip_mm']for t in parts),
                worst_force_N=max(t['Force_N']for t in parts),mean_grip_mm=st.mean(t['grip_mm']for t in parts),worst_mean_joint_deg=max(st.mean(t['J'+str(i)]for t in parts)for i in range(1,5)),
                position_ok=all(t['joint_pass']and t['grip_pass']for t in parts),force_ok=all(t['force_pass']for t in parts),class_ok=cms['accuracy']>=config['target_condition_threshold'])
        row['stop_if_applied']=row['position_ok']and row['force_ok']and row['class_ok']
        summary.append(row)
    assert len(tasks)==28 and len(windows)==140 and sum(x['n']for x in tasks)==35434
    assert all(v['within_display']for v in baselines)
    for name,rows in [('table-xi',summary),('by-task',tasks),('deltas',delta),('misclassified',errors),('baselines',baselines),('windows',windows),('checksums',hashes)]:
        if rows:tab(dest/(name+'.tsv'),rows)
    save(dest/'verification.json',dict(experiment='R2-M-XI',device='CPU',code=REV,snapshots=3,trained_cases=6,official_cases=1,per_case_n=5062,normal=2949,restricted=2113,rollouts=len(tasks),windows=len(windows),frame_evaluations=sum(x['n']for x in tasks),gpu_R1_classification_agrees=True,all_confusions_verified=True,auc_verified_tolerance=1e-7,reference='arXiv v2 S4.T11',baseline_script_sha256=sha(src/'eval_motor_condition_baselines.py'),all_baseline_cells_within_display=True,repeated_test_trajectories=True))
    print('PASS',len(tasks),'rollouts',len(windows),'window rows',len(errors),'classification errors across all runs')
if __name__=='__main__':check(*(Path(x).resolve()for x in sys.argv[1:]))
