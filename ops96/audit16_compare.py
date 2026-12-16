"""Compare matching tests only. Keep raw selection, true EMA selection and final snapshots distinct."""
from audit16_gates import *
def stem(tag,field='params'):return tag+'-'+field
def get(name):return read(OUT/'cases'/name/'verified.json')
@lru_cache(None)
def tasks(name):
    f=OUT/'cases'/name/'tasks.tsv'
    assert sha(f)==get(name)['tasks_sha256']
    rows=tsv(f)
    by={(r['task'],r['window']):r for r in rows}
    assert len(rows)==len(by)
    return by
def cfg(c):return yaml.safe_load((SRC/'configs'/(read(PUBLIC/'r0/jobs.json')[c]['job']+'.yaml')).read_text())
def threshold_only():
    rows=[]
    for filename in ['omx_weight_all','omx_weight_all_ema']:
        for field in ['params','ema_params']:
            name=stem('pub-'+filename,field);v=get(name)
            res=read(WORK/read(WORK/(name+'.json'))['relative']/(v['job']+'_eval.json'))
            res.pop('AVERAGE',None)
            for c in ['W1','W2','W3']:
                assert split(SRC,cfg(c))[2]==split(SRC,cfg('W3'))[2]
                r,_=rule(c,cfg(c),res)
                rows.append(dict(file=filename,field=field,rule_only=True,**r))
    tab(OUT/'payload-thresholds.tsv',rows)
def stats(name,window,subset):
    sub=[r for (task,w),r in tasks(name).items() if w==window and task in subset]
    assert len(sub)==len(subset)>0
    def avg(k):
        if k not in sub[0]:return None
        assert all(r[k] not in ('','NA') for r in sub)
        return mean(float(r[k]) for r in sub)
    mx=max(avg('J'+str(i)+'_deg') for i in range(1,1+ (7 if get(name)['code'].startswith('P') else 4)))
    return dict(max_mean_joint_deg=mx,arm_deg=avg('arm_deg'),finger_mm=avg('finger_mm'),xyz_N=avg('xyz_N'),Fz_N=avg('Fz_N'))
def diff():
    lookup={'W1':'omx_weight_all','W2':'omx_weight_all','S1':'omx_force_sensor','F1':'omx_no_load_no_gripper',
        'W4':'omx_no_load_no_gripper','F2':'omx_no_load_with_gripper','U2':'omx_pick_place',
        'P1':'franka_lift_hold','P2':'franka_lift_hold','P3':'franka_lift_hold'}
    ema=read(OUT/'selected-ema.json');lines=[];align=[]
    for c,ref in lookup.items():
        plan=[('best_test',stem(c+'-best_test')),('last',stem(c+'-last'))]
        if c in ema:plan.append(('best_ema',stem(ema[c]['scored_as'],'ema_params')))
        for lab,local in plan:
            info=get(local)
            refname=ref+('_ema' if c.startswith('W') and c!='W4' and lab=='best_ema' else '')
            pub=stem('pub-'+refname)
            sc=cfg(c);pc=cfg(get(pub)['code'])
            matching=split(SRC,sc)[2]==split(SRC,pc)[2]
            assert matching and sc['mjcf_path']==pc['mjcf_path'] and set(tasks(pub))==set(tasks(local))
            assert all(row['n']==tasks(pub)[k]['n'] for k,row in tasks(local).items())
            group=set(t for t,w in tasks(pub) if w=='full')
            groups={'all':group}
            if c in ('W1','W2','S1','U2'):
                refs={t for t in group if t.endswith(('_ref','_no_force'))}
                assert len(group-refs)==(6 if c=='S1' else 4 if c=='U2' else 7)
                groups.update(signal=group-refs,reference=refs)
            for window in sorted(set(w for t,w in tasks(pub))):
                if c=="S1" and window=="600":continue  # partial coverage, outside paper horizon
                for subset,ids in groups.items():
                    row=dict(code=c,selection=lab,epoch=info['epoch'],window=window,subset=subset,tasks=len(ids),d54=local,public=pub)
                    a=stats(local,window,ids);b=stats(pub,window,ids)
                    for k,x in a.items():
                        y=b[k];assert (x is None)==(y is None)
                        row.update({k:x,'author_'+k:y,'delta_'+k:None if x is None else x-y})
                    lines.append(row)
            log=next((r for r in tsv(PUBLIC/'r2'/c/'tests.tsv') if int(r['epoch'])==info['epoch']),None)
            key='Test/Max_deg'+('_ema' if lab=='best_ema' else '')
            if log and log.get(key,'NA') not in ('NA',''):
                logged=float(log[key]);score=stats(local,'full',group)['max_mean_joint_deg']
                align.append(dict(code=c,selection=lab,epoch=info['epoch'],gpu_log=logged,cpu_replay=score,abs_delta_deg=abs(score-logged)))
    tab(OUT/'vs-release.tsv',lines);tab(OUT/'log-agreement.tsv',align)
    for r in lines:
        if r['window']=='full' and r['code'] in ['W1','W2','W4','U2','S1','P3'] and r['subset'] in ('all','signal') and r['selection']!='last':
            print(r['code'],r['selection'],r['subset'],*(round(r[k],5) if r[k]!=None else '-' for k in ['max_mean_joint_deg','author_max_mean_joint_deg','finger_mm','author_finger_mm','xyz_N','author_xyz_N']))
def paper():
    ref=KIT/'reports/dev2/r1/paper_cells.tsv'
    look={'W1':5,'W2':5,'W3':5,'W4':3,'F1':3,'F2':3,'S1':4,'P3':9,'O1':10}
    rows=[];short=[]
    for f in sorted((OUT/'cases').glob('*/verified.json')):
        name=f.parent.name;v=get(name);c=v['code']
        if c not in look:continue
        cells=[]
        for r in tsv(ref):
            if r['reference']!='paper' or int(r['table'])!=look[c]:continue
            key=r['task'],r['window']
            t=tasks(name).get(key);metric=r['metric']
            if look[c]==3 and t is None:continue
            paper_value=r['published'];tol=.5*10**(-len(paper_value.partition('.')[2]))
            value=float(t[metric]) if t and t.get(metric,'NA')!='NA' else None
            delta=value-float(paper_value) if value is not None else None
            cells.append(dict(replay=name,table=look[c],task=r['task'],window=r['window'],metric=metric,
                published=paper_value,recomputed=value,delta=delta,half_digit=tol,within_display_precision=None if delta is None else abs(delta)<=tol+1e-9))
        if c in ['W1','W2','W3','S1']:assert len(cells)==(216 if c=='S1' else 126) and all(k['delta'] is not None for k in cells)
        rows.extend(cells)
        for window in ['combined']+sorted({k['window'] for k in cells}):
            use=[k for k in cells if k['window']==window or window=='combined']
            short.append(dict(replay=name,table=look[c],window=window,expected=len(use),available=sum(k['delta'] is not None for k in use),
                              within_display_precision=sum(k['within_display_precision'] is True for k in use),paper_cells_sha256=sha(ref)))
    tab(OUT/'paper-cells.tsv',rows);tab(OUT/'paper-scores.tsv',short)
if __name__=='__main__':
    source_ok()
    assert read(OUT/'predicate.json')['evals']==61
    threshold_only();diff();paper()
