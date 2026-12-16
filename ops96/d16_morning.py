"""Summarize the Dec 16 morning snapshot. Read only, except for its own public tables."""
from common import *
from statistics import mean
from history import events,window
import yaml,math,psutil,re
OUT=PUBLIC/'parallel/morning-20261216'
PREV=PUBLIC/'parallel/check-20261216'
TASKS={'W2':8000,'W4':8900,'S1':12100,'U2':23200}
def audit():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and not sys.flags.optimize
    source_ok()
    items=read(PUBLIC/'r0/jobs.json')
    checks={r['job']:r for r in read(OUT/'checks.json')['checks']}
    old={r['job']:r for r in read(PREV/'checks.json')['checks']}
    trends=[];forces=[];milestones=[]
    for c,e in TASKS.items():
        m=read(STATE/'jobs'/(c+'.json'));p=PUBLIC/'r2'/c
        assert m['run_id']==checks[c]['run_id']==old[c]['run_id']
        assert m['config_sha256']==items[c]['config_sha256'] and m['dataset_sha256']==items[c]['dataset_sha256']
        test=[r for r in tsv(p/'tests.tsv') if int(r['epoch'])<=e]
        assert [int(x['epoch']) for x in test]==list(range(100,e+1,100))
        prior,=[r for r in test if int(r['epoch'])==old[c]['epoch']]
        latest=test[-1]
        for key in ('Test/Max_deg','Test/Max_deg_ema','Test/Grip_mm'):
            if key not in latest:continue
            vals=[float(r[key]) for r in test]
            assert all(math.isfinite(v) for v in vals)
            j=vals.index(min(vals))
            trends.append(dict(code=c,metric=key,comparison_epoch=prior['epoch'],previous=float(prior[key]),epoch=e,latest=vals[-1],
                first5=mean(vals[-10:-5]),last5=mean(vals[-5:]),best_epoch=test[j]['epoch'],best=vals[j]))
        log=(ROOT/'runs'/m['run_id']/'console.log').read_text(errors='replace')
        segment=log.split(f'[Epoch {e}] Running test set evaluation (MJX)...')[-1]
        assert len(segment)<len(log) and 'Test MAE @Full' in segment
        flags=re.findall(r'\[Per-task check\] (\d+) tasks still failing',segment)
        rows=[r for r in segment.splitlines() if r.strip().endswith(('PASS','FAIL'))]
        count=int(flags[0]) if flags else None
        if c=='W2':
            assert len(rows)==9
            count=sum(v.strip().endswith('FAIL') for v in rows)
        milestones.append(dict(job=c,test=e,reported_failed_count=count,
            nan_loss_count=log.count('[WARN] NaN loss'),new_estimated_skips=checks[c]['estimated_missing_updates']-old[c]['estimated_missing_updates']))
        if c=='W4':continue
        task=tsv(PUBLIC/'parallel/cpu-20261212/training'/c/'task_trends.tsv')
        for w in (100,300,500 if c=='S1' else 600):
            rs=[r for r in task if r['stage']=='3' and r['metric']=='Force' and int(r['test_window'])==w]
            if c=='U2':rs=[v for v in rs if v['task']=='pick_place_object_200g']
            else:rs=[v for v in rs if not v['task'].endswith(('_ref','_no_force'))]
            assert len(rs)=={'W2':7,'S1':6,'U2':1}[c] and all(int(r['last_test'])==e for r in rs)
            prev=read(PREV/'metrics.json')['checks'][c].get('force_N_'+str(w))
            if c=='U2':
                prev=float(next(r['at21200'] for r in tsv(PREV/'U2-200g.tsv') if int(r['window'])==w))
            forces.append(dict(job=c,group={'W2':'seven payload tasks','S1':'six contacts','U2':'pick_place_object_200g'}[c],
                window=w,previous=prev,latest=mean(float(v['last_value']) for v in rs),previous5=mean(float(v['previous5_mean']) for v in rs),latest5=mean(float(v['last5_mean']) for v in rs)))
    tab(OUT/'errors.tsv',trends);tab(OUT/'force.tsv',forces);tab(OUT/'gates.tsv',milestones)
    print(forces,milestones)
def eta():
    m=read(STATE/'jobs/W2.json')
    ds=events(ROOT/m['output_path']/('logs_'+m['job']))
    last=max(i for i,r in ds.items() if 'time' in r)
    assert last>=8001
    a,b=[yaml.safe_load((SRC/('configs/'+JOBS[c][0]+'.yaml')).read_text()) for c in ['W2','W3']]
    assert all(a[k]==b[k] for k in ('batch_size','test_datasets','train_eval_datasets','val_interval','rollout_steps','eval_ema_params'))
    assert (a['epochs'],b['epochs'],a['eval_interval'],b['eval_interval'],a['val_interval'])==(30000,15000,100,50,10)
    assert read(STATE/'jobs/W3.json')['status']=='pending'
    assert all(math.isfinite(ds[j]['Loss/Train_Total']) and window(a,j)==320 for j in range(6000,last+1))
    spans=[]
    for i in range(6000,8000,100):
        assert 'Test/Max_deg_ema' in ds[i] and 'Test/Max_deg' in ds[i]
        assert all('Loss/Val_Total' in ds[j] for j in range(i,i+100,10))
        sec=ds[i+100]['time']-ds[i]['time']
        extra=ds[i+1]['time']-ds[i]['time']-mean(ds[j+1]['time']-ds[j]['time'] for j in range(i+10,i+100,10))
        spans.append(dict(start=i,end=i+100,seconds=sec,events_h=360000/sec,extra_test_s=extra))
    tab(OUT/'cycles.tsv',spans)
    speed=360000/mean(r['seconds'] for r in spans)
    child=360000/mean(r['seconds']+r['extra_test_s'] for r in spans)
    t=ds[last]['time']
    def stamp(epoch):return datetime.fromtimestamp(epoch,timezone(timedelta(hours=8))).isoformat(timespec='minutes')
    cases=[]
    for p,q in [(10000,5000),(15000,7500),(30000,15000)]:
        h=(p-last-1)/speed
        cases.append(dict(w2_total=p,w3_total=q,w2_end=stamp(t+3600*h),combined_end=stamp(t+3600*(h+1+q/child))))
    rec=dict(at=now(),observed_at=stamp(t),epoch=last,w2_events_h=speed,w3_estimated_events_h=child,
       cycles=20,scenarios=cases,assumptions='Four active runs, W3 starts after W2, no change of test workload, one additional hour for handoff, final evaluation and publication. No prediction of early stop.')
    print(rec);write(OUT/'eta.json',rec)
if __name__=='__main__':audit();eta()
