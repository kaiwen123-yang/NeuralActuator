"""Extra admission delay only. The GPU owner still decides eligibility and resources."""
import math

TRIAL={'P2','P3','O1','W4','X1','X2'}
SPAN=100
GAIN=1.05
LIMIT=2000
# D54 3.10 re-entry stays on the ordinary CUDA path. Never change active lanes.

def horizon(s,i):
    for j,n in zip(s.get('curriculum_epochs',()),s.get('curriculum_steps',())):
        if i<j:return n
    return s['rollout_steps']

def block(rows,last,cfg,start):
    # Train_Total is emitted before that epoch's validation/test. Counting
    # (first,last] updates includes [first,last) evaluations in elapsed time.
    first=last-SPAN
    if first<0 or not rows.get(last,{}).get('time'):return None
    if not rows.get(first,{}).get('time') or rows[first]['time']<start:return None
    if horizon(cfg,first)!=horizon(cfg,last):return None
    seconds=rows[last]['time']-rows[first]['time']
    if not math.isfinite(seconds) or seconds<=0:return None
    if SPAN%cfg['eval_interval'] or SPAN%cfg['val_interval']:return None
    for i in range(first,last):
        a,b=rows.get(i,{}),rows.get(i+1,{})
        if not (0<a.get('time',0)<b.get('time',0)):return None
        if not math.isfinite(b.get('Loss/Train_Total',math.nan)):return None
        if i%cfg['eval_interval']==0 and not math.isfinite(a.get('Test/Max_deg',math.nan)):return None
        if i%cfg['val_interval']==0 and not math.isfinite(a.get('Loss/Val_Total',math.nan)):return None
    return round(3600*SPAN/seconds,5)

def rate(run,rows,cfg,start):
    end=max((i for i,v in rows.items() if 'time' in v),default=-1)
    if end<0:return None
    h=horizon(cfg,end)
    return dict(run=run,epoch=end,ts=rows[end]['time'],horizon=h,
                work=h*cfg['batch_size']*cfg['sim_step_size'],
                hourly=[block(rows,end-i*SPAN,cfg,start) for i in range(2)])

def full(tracks):
    return bool(tracks) and all(v and all(v['hourly']) for v in tracks.values())

def eligible(action,before,active):
    if action not in TRIAL:return 'priority_or_outside_scope'
    if len(active) not in (4,5) or not (set(active)<set(before) and len(before)==len(active)+1):
        return 'no_single_vacancy'
    if not full(before):return 'baseline_incomplete'
    for c,v in active.items():
        if not v or any(v[k]!=before[c][k] for k in ('run','horizon','work')):
            return 'changed_profile'
    return None

def compare(before,after):
    # Each survivor gets the same weight in the second check. The departed
    # job contributes zero, so merely speeding up individual jobs cannot win.
    old_work=sum(v['work']*sum(v['hourly'])/2 for v in before.values())
    old_rates={c:sum(v['hourly'])/2 for c,v in before.items()}
    results=[]
    for i in range(2):
        if any(not v['hourly'][i] for v in after.values()):break
        new=sum(v['work']*v['hourly'][i] for v in after.values())
        pace=sum(v['hourly'][i]/old_rates[c] for c,v in after.items())/len(before)
        results.append(dict(previous_per_h=round(old_work),observed_per_h=round(new),
                     ratio=round(new/old_work,5),normalized=round(pace,5),
                     passes=new>=GAIN*old_work and pace>=1))
    return results

def decide(action,base,after,origin):
    reason=eligible(action,base,after)
    if reason:return 'pass',reason,[]
    deltas=[v['epoch']-origin[k] for k,v in after.items()]
    if min(deltas)<0 or max(deltas)>=LIMIT:return 'pass','update_limit',[]
    checks=compare(base,after)
    if any(not r['passes'] for r in checks):return 'pass','no_consistent_advantage',checks
    if len(checks)==2:return 'hold','higher_total_throughput',checks
    if max(deltas)>600 or min(deltas)>220:return 'pass','incomplete_sample',checks
    return 'measure','waiting_for_complete_cycles',checks
