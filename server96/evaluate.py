"""Original rollout programs, followed by independent verification and supplementary summaries."""
from common import *
import yaml, numpy as np
from metrics import analyze,aggregate,WEIGHTS,COUNTS,gate_stats
import re,shutil
def compare(rows,group,out,official):
    mapping={'weight_all':'5','force_sensor':'4','franka_lift_hold':'9','so101_weight':'10',
             'no_load_no_gripper':'3','no_load_with_gripper':'3'}
    by={(r['task'],str(r['window'])):r for r in rows}
    ref=KIT/'reports/dev2/r1'
    cells=[]
    if group in mapping:
        for c in tsv(ref/'paper_cells.tsv'):
            if c['table']!=mapping[group]:continue
            v=by.get((c['task'],c['window']))
            if v is None and c['table']=='3':continue
            key=c['metric']
            actual=None if v is None else v.get(key)
            s=c['published']
            tol=.5*10**(-len(s.partition('.')[2]))
            delta=actual-float(s) if actual is not None else None
            cells.append(dict(table=c['table'],task=c['task'],window=c['window'],metric=key,paper=s,
                d54=actual,delta=delta,half_digit=tol,status='unavailable' if delta is None else
                'within_display_precision' if abs(delta)<=tol+1e-9 else 'different'))
        if group in ('force_sensor','weight_all'):
            assert len(cells)==(216 if group=='force_sensor' else 126)
            assert all(c['d54'] is not None for c in cells)
    if cells:tab(out/'paper.tsv',cells)
    diffs=[]
    if official:
        for v in tsv(ref/'tasks.tsv'):
            if v['group']!=group:continue
            current=by[v['task'],v['window']]
            assert current['n']==int(v['n'])
            for k in ('J1_deg','J2_deg','J3_deg','J4_deg','finger_mm','xyz_N','Fz_N'):
                a=float(v[k]);b=current[k]
                diffs.append(dict(task=v['task'],window=v['window'],metric=k,dev2=a,d54=b,delta=b-a))
        assert len(diffs)==len(rows)*7
        tab(out/'dev2_delta.tsv',diffs)
    return dict(paper_cells=len(cells),within_display_precision=sum(c['status']=='within_display_precision' for c in cells),
        unavailable=sum(c['status']=='unavailable' for c in cells),dev2_max_abs_delta={
        k:max(abs(c['delta']) for c in diffs if c['metric']==k) for k in sorted({c['metric'] for c in diffs})})

def supplement(raw,group,rows,out):
    if group not in ('weight_all','force_sensor'):return
    info=[];gates=[];segment=[];per_task={}
    for r in rows:
        task=r['task']
        n=r['n']
        with np.load(raw/(group+'_rollouts')/(task+'_rollout.npz'),allow_pickle=False) as x:
            y=x['force_gt'][:n];p=x['force_pred'][:n];g=x['gate'][:n]
        mask=np.linalg.norm(y,axis=1)>.01
        err=abs(p-y)
        subset=('ref' if task.endswith('_ref') else 'contact') if group=='force_sensor' else ('empty' if 'no_force' in task else 'loaded')
        keys=dict(task=task,subset=subset,window=r['window'])
        gates.append({**keys,**gate_stats(mask,g)})
        axis='xyz'.index(task.split('_')[1]) if group=='force_sensor' else 2
        info.append({**keys,'axis':'XYZ'[axis],'axis_mae_N':float(err[:,axis].mean()),'xyz_N':r['xyz_N']})
        if group=='weight_all':
            for label,ind in [('tagged',mask),('unmarked',~mask)]:
                segment.append({**keys,'segment':label,'frames':int(ind.sum()),
                   'xyz_N':float(err[ind].mean()) if ind.any() else None,'Fz_N':float(err[ind,2].mean()) if ind.any() else None})
        if r['window']=='full':
            per_task[task]=(mask,g,subset)
            # Keep full numerical time series in the experiment tree, never in Git.
            np.savetxt(raw/(task+'.tsv'),np.column_stack((np.arange(n),y,p,g,mask.astype(int))),delimiter='\t',
                       header='frame\tFx_gt\tFy_gt\tFz_gt\tFx_pred\tFy_pred\tFz_pred\tgate\tlabel',comments='')
    for s in ['all']+sorted({v[2] for v in per_task.values()}):
        pairs=[v for v in per_task.values() if s=='all' or v[2]==s]
        gates.append(dict(task='POOL',window='full',subset=s,**gate_stats(*[np.concatenate([x[i] for x in pairs]) for i in (0,1)])))
    tab(out/'primary_axis.tsv',info)
    tab(out/'gate_windows.tsv',gates)
    if segment:tab(out/'segments.tsv',segment)

def evaluate(job,src,ck,ck_sha,variant,raw,out,observer=None):
    official=variant=='release'
    group=job.split('_ft')[0]
    assert job in {x[0] for x in JOBS.values()} and variant in ('release','raw','ema')
    assert sha(ck)==ck_sha
    source_ok(src)
    raw.mkdir(parents=True,exist_ok=False)
    out.mkdir(parents=True,exist_ok=True)
    base=src/'configs'/(group+'.yaml')
    cfg=base
    if variant=='ema':
        orig=yaml.safe_load(base.read_text())
        assert not orig.get('use_ema_params',False)
        cfg=raw/'evaluation-only.yaml'
        cfg.write_text(base.read_text().rstrip()+'\nuse_ema_params: true\n')
        assert yaml.safe_load(cfg.read_text())==dict(orig,use_ema_params=True)
    script='evaluate_actuator'+('_franka' if group.startswith('franka') else '_so101' if group.startswith('so101') else '')+'.py'
    args=[sys.executable,script,'--model_path',str(ck),'--config',str(cfg),
          '--output',str(raw/(group+'_eval.json')),'--dump_rollout',str(raw/(group+'_rollouts'))]
    from measure import observe
    ev=(observer if observer is not None else observe)(args,src,raw)
    if ev['exit_code']!=0:raise RuntimeError(f"{job} {variant} evaluator exit {ev['exit_code']}")
    if variant=='ema':assert 'Using EMA parameters' in (raw/'console.log').read_text()
    assert sha(ck)==ck_sha
    rows,gates,loads,changes,ids=analyze(src,raw,group,cfg,expected=COUNTS.get(group))
    means=aggregate(rows)
    for name,data in [('tasks',rows),('means',means),('gate',gates),('payload',loads),('transitions',changes),('artifacts',ids)]:
        if data:tab(out/(name+'.tsv'),data)
    supplement(raw,group,rows,out)
    checks=compare(rows,group,out,official)
    write(out/'result.json',dict(job=job,group=group,mode='MJX rollout',stage='R1' if official else 'R2',
        variant=variant,checkpoint_sha256=ck_sha,base_eval_config_sha256=sha(base),eval_config_sha256=sha(cfg),
        evaluation_exit_code=ev['exit_code'],n_tasks=len(ids),n_steps=sum(i['n'] for i in ids),windows=len(rows),
        **checks))
    return checks
