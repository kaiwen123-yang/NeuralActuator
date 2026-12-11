"""Read-only scoring over locally archived NPZs and published branch ledgers."""
import csv, json, sys, math
from pathlib import Path
import numpy as np
import pandas as pd
from release_eval import ROOT, EXTRA, digest, save, tab, gate_stats
from metrics import WEIGHTS
R0=ROOT/'reports/phase1/r0'
R1=ROOT/'reports/phase1/r1'
F21=ROOT/'reports/phase1/supplement_20261210'
OUT=ROOT/'reports/personal'


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def j(p):
    return json.loads(p.read_text())


def stats(rows):
    return float(np.mean(rows,dtype=np.float64))


def compare_existing(dev,out):
    def index(d):
        return {(r['group'],r['task'],r['window']):r for r in read(d/'tasks.tsv')}
    def identities(d):
        return {(r['group'],r['task']):(r['source'],r['n']) for r in read(d/'artifacts.tsv')}
    a,b=index(R1),index(dev/'r1')
    assert a.keys()==b.keys() and len(a)==212 and identities(R1)==identities(dev/'r1')
    for fs in ['csv.tsv','training.tsv']:
        assert read(R0/fs)==read(dev/'r0'/fs)
    assert read(R1/'weights.tsv')==read(dev/'r1/weights.tsv')
    dif=[]
    for key,x in a.items():
        y=b[key]
        assert x['n']==y['n']
        for k in x:
            if not k.endswith(('_N','_deg','_mm')):continue
            if 'NA' in (x[k],y[k]):
                assert x[k]==y[k]
                continue
            dif.append(dict(mode='R1',group=key[0],task=key[1],window=key[2],n=x['n'],metric=k,
                            personal=float(x[k]),dev2=float(y[k]),dev2_minus_personal=float(y[k])-float(x[k])))
    old={r['task']:r for r in read(F21/'tables/tasks.tsv')}
    for y in read(dev/'review-20261210/direct/tasks.tsv'):
        x=old[y['task']]
        assert x['n']==y['n']
        for k in ('xyz_N','Fz_N'):
            v=x['force_only_'+k]
            dif.append(dict(mode='R1-D',group=y['group'],task=y['task'],window='full',n=x['n'],metric=k,
                            personal=float(v),dev2=float(y[k]),dev2_minus_personal=float(y[k])-float(v)))
    tab(out/'platform_cells.tsv',dif)
    summary=[]
    for (mode,group,metric),part in pd.DataFrame(dif).groupby(['mode','group','metric']):
        delta=part.dev2_minus_personal.abs()
        row=part.loc[delta.idxmax()]
        summary.append(dict(mode=mode,group=group,metric=metric,paired=len(part),mean_abs=delta.mean(),
                            max_abs=delta.max(),task_at_max=row.task,window_at_max=row.window))
    tab(out/'platform.tsv',summary)


def recheck_extra(work):
    folder=OUT/'r3r'
    windows=[]
    for x in read(folder/'artifacts.tsv'):
        g,t=x['group'],x['task']
        npz=work/'r3r'/g/(g+'_rollouts')/(t+'_rollout.npz')
        res=folder/(g+'_eval.json')
        assert digest(res)==x['json_sha256'] and digest(npz)==x['rollout_sha256']
        official=j(res)[t]
        with np.load(npz,allow_pickle=False) as z:
            sim,gt,pred,ref,p=[np.asarray(z[k],dtype=float) for k in ('sim_q','gt_q','force_pred','force_gt','gate')]
        n=int(x['n'])
        assert n==len(p)==official['n_steps']
        so=g.startswith('so101')
        width=5 if so else 4
        arms=abs(np.rad2deg(sim[:,:width]-gt[:,:width]))
        jaw=abs(np.rad2deg(sim[:,5]-gt[:,5])) if so else abs(sim[:,4]-gt[:,5])*1000
        for w in sorted(int(k[3:]) for k in official if k.startswith('J1@'))+['full']:
            nsub=n if w=='full' else w
            assert nsub<=n
            err=abs(pred[:nsub]-ref[:nsub])
            gate=p[:nsub]
            a=arms[:nsub].mean(axis=0)
            check={f'J{i+1}':v for i,v in enumerate(a)}
            check.update({f'J{width+1}':stats(jaw[:nsub]),'Force':stats(err),'ForceZ':stats(err[:,2])})
            for k,v in check.items():
                np.testing.assert_allclose(v,official[k+('' if w=='full' else '@'+str(w))],rtol=1e-5,atol=2e-5)
            windows.append(dict(group=g,task=t,window=w,n=nsub,**{f'J{i+1}_deg':v for i,v in enumerate(a)},
                        **{('jaw_deg' if so else 'finger_mm'):stats(jaw[:nsub])},arm_deg=stats(a),
                        xyz_N=stats(err),Fx_N=stats(err[:,0]),Fy_N=stats(err[:,1]),Fz_N=stats(err[:,2]),
                        gate_mean=stats(gate),gate_open=int((gate>.5).sum()),
                        **gate_stats(np.linalg.norm(ref[:nsub],axis=1)>.01,gate)))
    assert len({(r['group'],r['task'],r['window']) for r in windows})==len(windows)
    tab(folder/'all_official_windows.tsv',windows)
    project=read(folder/'windows.tsv')
    valid=[r for r in project if r['source']=='official']
    assert {(r['group'],r['task'],r['window']) for r in valid}.issubset(
            {(r['group'],r['task'],str(r['window'])) for r in windows})
    # One row per (checkpoint, task, horizon). Keep R1-compatible values on overlaps.
    combined={(r['group'],r['task'],r['window']):dict(r) for r in project}
    for r in windows:
        key=(r['group'],r['task'],str(r['window']))
        if key in combined:
            for metric in ('arm_deg','xyz_N','Fx_N','Fy_N','Fz_N','gate_mean'):
                np.testing.assert_allclose(float(combined[key][metric]),r[metric],rtol=1e-5,atol=2e-5)
        else:
            combined[key]=dict(r,source='official')
    ids={(r['group'],r['task']):r for r in read(folder/'artifacts.tsv')}
    export=[]
    for key,r in combined.items():
        group,task,w=key
        item=ids[group,task]
        origin='NPZ-only' if r['source']=='NPZ-only' else 'official-only' if w in ('10','200','400') else 'common'
        export.append(dict(group=group,task=task,window=w,n=r['n'],coverage=origin,
                          **{k:r.get(k) for k in ['J1_deg','J2_deg','J3_deg','J4_deg','J5_deg','arm_deg',
                              'finger_mm','jaw_deg','xyz_N','Fx_N','Fy_N','Fz_N','gate_mean','gate_open',
                              'tp','tn','fp','fn','precision','recall','fpr','f1','brier']},
                          log=group+'.txt',csv=item['source'],
                          **{k:item[k] for k in ['model','model_sha256','config','config_sha256','parameter_key',
                              'csv_sha256','rollout_sha256','json_sha256']}))
    assert len(export)==158
    tab(folder/'ledger.tsv',sorted(export,key=lambda r:(r['group'],r['task'],int(r['window']) if r['window']!='full' else 10**6)))
    save(folder/'window_counts.json',dict(project=len(project),official=len(windows),common=len(valid),
        project_only=len(project)-len(valid),official_only=len(windows)-len(valid),
        unique_with_full=len(windows)+len(project)-len(valid)))


def table_v(run,work,dev,out):
    src=run/'upstream/NeuralActuator'
    roots={'ema_file.params':src/'outputs','raw_file.params':work/'r3r/weight_all',
           'raw_file.ema_params':work/'ema/raw_file','ema_file.ema_params':work/'ema/ema_file',
           'measured':run.parent/'measured-21-20261210-2203'}
    paper={int(k):v for k,v in zip((100,300,600),(.12,.08,.11))}
    targets={(x['task'],int(x['window'])):float(x['published']) for x in read(R1/'paper_cells.tsv')
             if x['table']=='5' and x['metric']=='xyz_N'}
    detail=[]
    files={x['task']:x for x in read(R1/'artifacts.tsv') if x['group']=='weight_all'}
    for track,base in roots.items():
        for t,x in files.items():
            path=src/x['source']
            csv_data=pd.read_csv(path)
            csv_data.columns=csv_data.columns.str.strip()
            f=csv_data[['force_x','force_y','force_z']].to_numpy()
            times=csv_data.timestamp.to_numpy()
            f=np.where(f==-999,0.,f)
            fp=base/(t+'.npz') if track=='measured' else base/'weight_all_rollouts'/(t+'_rollout.npz')
            with np.load(fp,allow_pickle=False) as z:
                pred,ref,gate=[np.asarray(z[k],dtype=float) for k in ('force_pred','force_gt','gate')]
            np.testing.assert_allclose(ref,f[:-1],rtol=1e-5,atol=1e-5)
            assert len(pred)==len(ref)==len(gate)==int(x['n'])
            for w in [100,300,600,'full']:
                n=len(pred) if w=='full' else w
                assert n<=len(pred)
                error=pred[:n]-ref[:n]
                m=stats(abs(error))
                tag=np.linalg.norm(ref[:n],axis=1)>.01
                shown=targets.get((t,w))
                detail.append(dict(track=track,task=t,window=w,n=n,
                    paper=shown,xyz_N=m,delta_N=m-shown if shown is not None else None,
                    fx_N=stats(abs(error[:,0])),fy_N=stats(abs(error[:,1])),fz_N=stats(abs(error[:,2])),
                    mean_vector_error_N=stats(np.linalg.norm(error,axis=1)),
                    magnitude_mae_N=stats(abs(np.linalg.norm(pred[:n],axis=1)-np.linalg.norm(ref[:n],axis=1))),
                    t1_xyz_N=stats(abs(pred[:n]-f[1:n+1])),positive=int(tag.sum()),
                    tagged_xyz_N=stats(abs(error[tag])) if tag.any() else None,
                    gate_mean=stats(gate[:n]),span_to_next_s=times[n]-times[0],dt_s=(times[n]-times[0])/n,
                    csv_sha256=digest(path),npz_sha256=digest(fp),**gate_stats(tag,gate[:n])))
    tab(out/'table_V_tasks.tsv',detail)
    summary=[]
    df=pd.DataFrame(detail)
    for (track,w),part in df.groupby(['track','window'],sort=False):
        subset=part[~part.task.str.endswith('no_force')]
        assert len(subset)==7
        m=subset.xyz_N.mean()
        row=dict(track=track,window=w,paper_N=paper.get(w),task_equal_N=m,delta_N=m-paper[w] if w in paper else None,
                 frame_weighted_N=np.average(subset.xyz_N,weights=subset.n),including_empty_N=part.xyz_N.mean(),
                 all_steps=int(subset.n.sum()),tagged=int(subset.positive.sum()),
                 **{k:subset[k].mean() for k in ['fx_N','fy_N','fz_N','mean_vector_error_N','magnitude_mae_N','t1_xyz_N']},
                 **{k:int(subset[k].sum()) for k in ['tp','tn','fp','fn']})
        if track=='ema_file.params':
            ref=next(r for r in read(R1/'means.tsv') if r['group']=='weight_all' and r['subset']=='loaded' and r['window']==str(w))
            np.testing.assert_allclose(m,float(ref['xyz_N']),atol=1e-7)
            row['original_MAE_N']=float(ref['xyz_N'])
            row['dev2_N']=float(next(r['xyz_N'] for r in read(dev/'r1/means.tsv') if r['group']=='weight_all' and r['subset']=='loaded' and r['window']==str(w)))
            row['dev2_minus_original_N']=row['dev2_N']-row['original_MAE_N']
        summary.append(row)
    tab(out/'table_V.tsv',summary)
    assert len(detail)==180
    print('Table V existing R1-W',summary[:3])


if __name__=='__main__':
    run,work=map(lambda p:Path(p).resolve(),sys.argv[1:])
    out=OUT/'comparison'
    out.mkdir(exist_ok=True)
    dev=work/'reports/dev2'
    recheck_extra(work)
    compare_existing(dev,out)
    table_v(run,work,dev,out)
