"""Run the frozen trainer's full-trajectory predicate, then check a separate per-task implementation."""
from audit16_capture import *
from statistics import mean
import ast,math,contextlib,io
from functools import lru_cache
N={'':4,'_franka':7,'_so101':6}
@lru_cache(None)
def original(suf):
    path=SRC/('train_actuator_diffsim'+suf+'.py')
    body=path.read_text()
    a=body.index('                all_tasks_pass = True')
    b=body.index('                if all_tasks_pass',a)
    first=body.count('\n',0,a)+1
    region=body[a:b]
    import textwrap
    statement=body[b:].splitlines()[0].strip()
    assert statement in {'if all_tasks_pass:', 'if all_tasks_pass and condition_pass:'}
    text=textwrap.dedent(region)+'\nverdict = '+statement[3:-1]+'\n'
    tree=ast.parse(text)
    assert all(not isinstance(v,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef)) for v in ast.walk(tree))
    return compile(tree,path.name,'exec'),first,body.count('\n',0,b)+1,sha(path)
def rule(c,cfg,results):
    suf=prefix(c);n=N[suf]
    g=None if n==6 else float(cfg.get('target_gripper_threshold',1.0 if n==7 else .5))
    f=float(cfg.get('target_force_threshold',0))
    j=float(cfg['target_mae_threshold'])
    t=float(cfg.get('target_condition_threshold',0));w=float(cfg.get('condition_loss_weight',0))
    assert not cfg.get('online_learning_mode') and 'AVERAGE' not in results
    ns=dict(target_mae_threshold=j,target_gripper_threshold=g,target_force_threshold=f,
        condition_loss_weight=w,target_condition_threshold=t,N_JOINTS=n,test_results=results)
    astcode,begin,end,fingerprint=original(suf)
    with contextlib.redirect_stdout(io.StringIO()):exec(astcode,ns)
    accuracy=results.get('CLASSIFICATION_J3',{}).get('accuracy')
    cond_required=t>0 and w>0
    if cond_required:assert accuracy is not None
    cond_ok=not cond_required or accuracy>=t
    rows=[]
    for task,r in results.items():
        if 'J1' not in r:continue
        mx=max(float(r['J'+str(i)]) for i in range(1,n+1))
        finger=None if g is None else float(r['J'+str(n+1)])
        force=float(r['Force']) if r.get('has_force',False) else None
        verdict=[mx<j,g is None or finger<g,force is None or f<=0 or force<f]
        assert all(math.isfinite(v) for v in (mx,finger,force) if v is not None)
        rows.append(dict(task=task,joints=n,max_joint_deg=mx,grip_mm=finger,force_N=force,force_checked=force is not None and f>0,
            joint_ok=verdict[0],grip_ok=verdict[1] if g is not None else None,force_ok=verdict[2] if f>0 and force is not None else None,
            task_pass=all(verdict),failed=' + '.join(k for k,v in zip(('joint','grip','force'),verdict) if not v) or 'none'))
    assert rows and len(rows)==ns['tasks_evaluated']
    assert {r['task'] for r in rows if not r['task_pass']}=={x[0] for x in ns['failed_tasks']}
    assert bool(ns['verdict'])==(cond_ok and all(r['task_pass'] for r in rows))
    summary=dict(job_code=c,n=len(rows),passed_tasks=sum(r['task_pass'] for r in rows),
        joint_failures=sum(not r['joint_ok'] for r in rows),grip_failures=sum(r['grip_ok'] is False for r in rows),
        force_failures=sum(r['force_ok'] is False for r in rows),force_checked=sum(r['force_checked'] for r in rows),
        joint_limit_deg=j,grip_limit_mm=g,force_limit_N=f,condition_limit=t if cond_required else None,condition_accuracy=accuracy if cond_required else None,
        condition_ok=cond_ok if cond_required else None,all_pass=bool(ns['verdict']),worst_task_joint_deg=max(x['max_joint_deg'] for x in rows),
        worst_task_grip_mm=max((x['grip_mm'] for x in rows if x['grip_mm'] is not None),default=None),
        worst_task_force_N=max((x['force_N'] for x in rows if x['force_N'] is not None),default=None),source_sha256=fingerprint,source_start=begin,source_end=end)
    return summary,rows
def check():
    checks=[]
    for suff,c in [('', 'W1'),('_so101','O1'),('_franka','P3')]:
        n=N[suff]
        cfg=dict(target_mae_threshold=1.,target_gripper_threshold=.2,target_force_threshold=.5)
        clean={**{'J'+str(i):.1 for i in range(1,n+2)},'Force':.01,'ForceZ':10.,'has_force':True}
        def expect(label,ok,changes=None,side=None):
            x=rule(c,cfg,{'first':clean,'second':dict(clean,**(changes or {})),**(side or {})})[0]
            assert x['all_pass']==ok,(label,x)
            checks.append(c+'-'+label)
        expect('baseline',True)
        expect('joint-equality',False,{'J'+str(n):1.})
        expect('force-equality',False,{'Force':.5})
        expect('no-force',True,{'Force':9.,'has_force':False})
        if n!=6:expect('grip-equality',False,{'J'+str(n+1):.2})
        if n==4:
            cfg.update(target_condition_threshold=.999,condition_loss_weight=100.)
            expect('classification-equality',True,side={'CLASSIFICATION_J3':{'accuracy':.999}})
            expect('classification-low',False,side={'CLASSIFICATION_J3':{'accuracy':.998}})
    print('tests',len(checks));return checks
def evaluate(name):
    folder=OUT/'cases'/name;v=read(folder/'verified.json')
    assert v['source']==REV if 'source' in v else v['diagnostic_only']
    assert sha(folder/'tasks.tsv')==v['tasks_sha256']
    meta=read(WORK/(name+'.json'));raw=WORK/meta['relative']/(v['job']+'_eval.json')
    assert sha(raw)==v['result_sha256']==meta['path_hash']
    results=read(raw);results.pop('AVERAGE',None)
    job=v['job'];c=v['code'];src=SRC/'configs'/(job+'.yaml');cfg=yaml.safe_load(src.read_text())
    assert {k for k,r in results.items() if 'J1' in r}==set(split(SRC,cfg)[2])
    assert sha(src)==v['config_sha256'] and sha(DATA/(v['case']+'.pkl'))==v['sha256']
    head=dict(case=v['case'],field=v['field'],origin=v['origin'],role=v['role'],epoch=v['epoch'],job=job)
    report,rows=rule(c,cfg,results)
    assert report['source_sha256']==read(PUBLIC/'r0/jobs.json')[c]['source_sha256']
    return dict(**head,**report),[dict(**head,**x) for x in rows]
def collect():
    source_ok();checks=check()
    data=[];detail=[]
    for f in sorted((OUT/'cases').glob('*/verified.json')):
        a,b=evaluate(f.parent.name);data.append(a);detail.extend(b)
    tab(OUT/'checks-full.tsv',data);tab(OUT/'by-task.tsv',detail)
    for r in data:
        if r['field']=='params':print(r['case'],r['epoch'],r['passed_tasks'],r['n'],r['all_pass'],'fail',r['joint_failures'],r['grip_failures'],r['force_failures'],r['condition_accuracy'])
    write(OUT/'predicate.json',dict(at=now(),commit=REV,checks=checks,evals=len(data),tasks=len(detail),method='Frozen AST cross-checked against independent strict per-task comparisons, full trajectories only.'))
if __name__=='__main__':collect()
