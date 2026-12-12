"""Read only active TensorBoard event streams, with rolling rates and failure-aware budget scenarios."""
from common import *
from history import events,window
from s1_policy import SIX
import math,re
dest=ROOT/'gradient-audit-20261212/afternoon1'
def at(t):return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def measure():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    cfg=read(PUBLIC/'r0/jobs.json')
    stamp=now()
    traces={};report=[]
    for c,ident in SIX.items():
        home=ROOT/'runs'/ident
        ds=events(home/'code/NeuralActuator/outputs'/('logs_'+cfg[c]['job']))
        rows=[ds[e] for e in sorted(ds) if 'Loss/Train_Total' in ds[e]]
        losses=[r for r in rows if not math.isfinite(r['Loss/Train_Total'])]
        val=[ds[e] for e in sorted(ds) if 'Loss/Val_Total' in ds[e] and not math.isfinite(ds[e]['Loss/Val_Total'])]
        tests=[ds[e] for e in sorted(ds) if 'Test/Max_deg' in ds[e]]
        assert rows[-1]['epoch']==len(rows)-1
        txt=(home/'console.log').read_text(errors='replace')
        record=dict(code=c,run_id=ident,epoch=rows[-1]['epoch'],events=len(rows),last_at=at(rows[-1]['time']),
              window=window(cfg[c]['settings'],rows[-1]['epoch']),tests=len(tests),latest_test=tests[-1]['epoch'],
              latest_max_deg=tests[-1]['Test/Max_deg'],latest_grip_mm=tests[-1]['Test/Grip_mm'],
              best_max_deg=min(r['Test/Max_deg'] for r in tests),nan_train_events=len(losses),
              nonfinite_validation_epochs=[r['epoch'] for r in val],warnings=txt.count('[WARN] NaN loss'),
              fatal_epochs=[int(e) for e in re.findall(r'FATAL ERROR: Loss is NaN at epoch (\d+)',txt)])
        if c=='F1':
            record['switch']=[dict(epoch=e,at=at(ds[e]['time']),window=window(cfg[c]['settings'],e),loss=ds[e]['Loss/Train_Total'],test=ds[e].get('Test/Max_deg')) for e in (4999,5000,5001,5100)]
            assert record['switch'][1]['window']==256
        if c=='P1':
            receipt=read(home/'exit.json')
            record.update(exit=receipt['exit_code'],ended=receipt['at'],best_epoch=min(tests,key=lambda r:r['Test/Max_deg'])['epoch'])
            assert receipt['exit_code']==1 and record['fatal_epochs']==[4471]
        else:
            m=read(STATE/'jobs'/(c+'.json'))
            assert m['run_id']==ident and m['status']=='training'
            traces[c]=rows
        report.append(record)
    end=min(v[-1]['time'] for v in traces.values());start=end-3600
    assert start>datetime.fromisoformat(read(ROOT/'runs'/SIX['P1']/'exit.json')['at']).timestamp()
    budget=sum(cfg[c]['settings']['epochs'] for c in JOBS)
    total=0.;total400=0.;count=0
    for r in report:
        c=r['code']
        if c not in traces:continue
        rows=traces[c];part=[row for row in rows if start<row['time']<=end]
        per_h=len(part);total+=per_h;count+=len(rows)
        rate400=400*3600/(rows[-1]['time']-rows[-401]['time'])
        total400+=rate400
        r.update(hour_events=per_h,rate400=rate400,hour_tests=sum('Test/Max_deg' in row for row in part),
                 remaining=cfg[c]['settings']['epochs']-len(rows))
    t=datetime.fromisoformat(now());left=budget-count
    deadline=datetime.fromisoformat('2026-12-17T22:00:00+08:00');hours=(deadline-t).total_seconds()/3600.
    scenarios=[]
    for desc,rate in [('observed five',total),('last 400 intervals',total400),('earlier six',read(PUBLIC/'parallel/backfill-20261212/rates.json')['total_events_per_hour'])]:
        scenarios.append(dict(basis=desc,hourly=rate,days=left/rate/24,at_if_constant=(t+timedelta(hours=left/rate)).isoformat(timespec='minutes')))
    out=dict(measured_at=t.isoformat(timespec='seconds'),window_start=at(start),window_end=at(end),all_fifteen_budget=budget,
        events_credited=count,remaining_if_new_P1_and_S1=left,hours_to_deadline=hours,required_hourly=left/hours,
        ratio_required=left/hours/total,linear_scenarios=scenarios,tracks=report,scope='D54 alone. No credit for failed runs. Original early stops unknown. Linear rates exclude new compilation, dependency waiting, final evaluation and publishing time.')
    write(dest/'rates.json',out)
    print(json.dumps(out,ensure_ascii=False),flush=True)
if __name__=='__main__':measure()
