"""Build comparable horizon rows, split overlap and scale checks from verified local artifacts."""
from fu_snapshot import *
import math,pandas as pd
import yaml
def summarize():
    checkcpu()
    rows=tsv(PUBLIC/'r0/splits.tsv');jobs=read(PUBLIC/'r0/jobs.json')
    stats=[];scenarios=[];data=[];sensor=[]
    for c in CASES:
        d,s=frozen(c)
        orig=yaml.safe_load((d/'original.yaml').read_text());target='W4' if c=='F1' else 'W3'
        labels=[{r['sha256'] for r in rows if r['code']==c and r['split']==split} for split in ('train','validation','test')]
        assert not any(labels[i]&labels[j] for i,j in ((0,1),(0,2),(1,2)))
        for split,src in zip(('train','validation','test'),labels,strict=True):
            ref={r['sha256'] for r in rows if r['code']==target and r['split']==split}
            assert src<=ref
            stats.append(dict(job=c,split=split,unique_source=len(src),other_job=target,unique_other=len(ref),same_hash=len(ref&src)))
        for task,p in orig['test_datasets'].items():
            frame=pd.read_csv(SRC/p);frame.columns=frame.columns.str.strip()
            finger=frame['aperture'].to_numpy()[1:]
            sensor.append(dict(code=c,task=task,frames=len(finger),min_mm=float(finger.min()),max_mm=float(finger.max()),
                   fraction_under_min=float((finger< -11).mean()),mean_outside_mm=float(np.mean(abs(np.clip(finger,-11,20)-finger)))))
        for p in sorted(PUB14.glob(c+'-*/check.json')):
            obj=read(p)
            assert obj['complete'] and obj['exit']==0 and obj['diagnostic_only'] and obj['tasks_sha256']==sha(p.parent/'tasks.tsv')
            key=p.parent.name
            for row in tsv(p.parent/'average.tsv'):
                if row['subset']!='all' or row['window'] not in ('100','300','600','full'):continue
                j=[float(row[f'J{i}_deg']) for i in range(1,5)]
                data.append(dict(case=key,window=row['window'],n_tasks=obj['task_count'],steps=row['steps'],
                    **{f'J{i+1}':z for i,z in enumerate(j)},arm_mean_deg=np.mean(j),max_joint_deg=max(j),finger_mm=float(row['finger_mm']),
                    xyz_N=float(row['xyz_N']) if row.get('xyz_N') else None,Fz_N=float(row['Fz_N']) if row.get('Fz_N') else None))
        assert read(PUB14/(c+'-tap-last.json'))['at_most_trajectory_delta']==0
        assert read(PUB14/(c+'-tap-best_test.json'))['at_most_trajectory_delta']==0
        for role in ['best_test','last']:
            pair=[read(PUB14/(c+'-'+role+'-raw-'+version)/'check.json') for version in ['3.10.0','3.17.0']]
            assert pair[0]['checkpoint_sha256']==pair[1]['checkpoint_sha256'] and abs(pair[0]['max_deg']-pair[1]['max_deg'])<1.e-5
            a,b=[BASE14/read(BASE14/(c+'-'+role+'-raw-'+v+'.json'))['directory']/(s['job']+'_rollouts') for v in ('3.10.0','3.17.0')]
            diff=0.
            for task in orig['test_datasets']:
                with np.load(a/(task+'_rollout.npz')) as x,np.load(b/(task+'_rollout.npz')) as y:
                    diff=max(diff,float(np.max(np.abs(x['sim_q']-y['sim_q']))))
            scenarios.append(dict(code=c,role=role,weight_sha256=pair[0]['checkpoint_sha256'],delta_in_sim_q_native=diff,tests=len(orig['test_datasets']),
                v310_max_deg=pair[0]['max_deg'],v317_max_deg=pair[1]['max_deg'],task_table_hashes_equal=pair[0]['tasks_sha256']==pair[1]['tasks_sha256']))
    assert len([v for v in data if v['window']=='full'])==15
    for f,table in (('horizons',data),('solver-pairs',scenarios),('split-check',stats),('aperture',sensor)):
        tab(PUB14/(f+'.tsv'),table)
    print(scenarios)
    print('F1 target floor',np.mean([r['mean_outside_mm'] for r in sensor if r['code']=='F1']))
    print('W4',read(BASE14/'W4.json'))
if __name__=='__main__':summarize()
