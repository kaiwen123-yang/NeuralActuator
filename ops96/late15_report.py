"""Measure five complete 320-step W2 cycles. W3 estimates add one evaluation sweep per 100 epochs."""
from common import *
import eve15_report as base
from history import events
from statistics import mean
OUT=PUBLIC/'parallel/late-20261215'
def report():
    base.DEST=OUT
    base.report()
    cfg=read(PUBLIC/'r0/jobs.json')
    m=read(STATE/'jobs/W2.json')
    ds=events(ROOT/m['output_path']/('logs_'+m['job']))
    rows=[]
    for start in range(5000,5500,100):
        end=start+100
        assert all('Test/Max_deg' in ds[i] and 'Test/Max_deg_ema' in ds[i] for i in [start,end])
        assert all('Loss/Val_Total' in ds[i] for i in range(start,end,10))
        sec=ds[end]['time']-ds[start]['time']
        non_tests=[ds[i+1]['time']-ds[i]['time'] for i in range(start+10,end,10)]
        extra=ds[start+1]['time']-ds[start]['time']-mean(non_tests)
        rows.append(dict(start=start,end=end,seconds=sec,events_per_hour=360000/sec,
            extra_test_seconds=extra,raw_full=ds[end]['Test/Max_deg'],ema_full=ds[end]['Test/Max_deg_ema'],
            grip_mm=ds[end]['Test/Grip_mm']))
    tab(OUT/'cycles.tsv',rows)
    a=360000/mean(v['seconds'] for v in rows)
    b=360000/mean(v['seconds']+v['extra_test_seconds'] for v in rows)
    doc=read(OUT/'eta.json');end=doc['epoch'];t=ds[end]['time']
    def stamp(x):return datetime.fromtimestamp(t+3600*x,timezone(timedelta(hours=8))).isoformat(timespec='minutes')
    work=[]
    for n,p in [(10000,5000),(15000,7500),(30000,15000)]:
        h=(n-end-1)/a;g=p/b
        work.append(dict(w2_total=n,w3_total=p,w2_training_end=stamp(h),w3_hours=g,
             with_handoff_and_final_evaluations=stamp(h+g+1)))
    left=(datetime.fromisoformat('2026-12-17T22:00:00+08:00').timestamp()-t)/3600
    result=dict(at=now(),sample=doc['sample_time'],latest=end,observed_W2_rate=a,estimated_W3_rate=b,
        n_completed_cycles=5,extra_eval_s=mean(r['extra_test_seconds'] for r in rows),assumptions=doc['assumptions'],
        scenarios=work,remaining_W3_steps_if_W2_10000=int((left-1-(10000-end-1)/a)*b))
    write(OUT/'measured-eta.json',result)
    print(result)
if __name__=='__main__':report()
