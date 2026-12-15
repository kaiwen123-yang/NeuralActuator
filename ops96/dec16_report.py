"""Measure ten complete 320-step W2 cycles. W3 estimates add one evaluation sweep per 100 epochs."""
from common import *
import eve15_report as base
from history import events
from statistics import mean
OUT=PUBLIC/'parallel/check-20261216'
def report():
    base.DEST=OUT
    base.report()
    cfg=read(PUBLIC/'r0/jobs.json')
    m=read(STATE/'jobs/W2.json')
    ds=events(ROOT/m['output_path']/('logs_'+m['job']))
    rows=[]
    for start in range(5000,6000,100):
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
        n_completed_cycles=10,extra_eval_s=mean(r['extra_test_seconds'] for r in rows),assumptions=doc['assumptions'],
        scenarios=work,remaining_W3_steps_if_W2_10000=int((left-1-(10000-end-1)/a)*b))
    write(OUT/'measured-eta.json',result)
    print(result)
def compare_cases():
    import yaml
    item='pick_place_object_200g'
    cfg=yaml.safe_load((SRC/'configs/pick_place.yaml').read_text())
    path=SRC/cfg['test_datasets'][item]
    with path.open(encoding='utf-8-sig') as f:
        labels=[{k.strip():v for k,v in r.items()}for r in csv.DictReader(f)]
    counts={k:sum(float(r[k])==-999 for r in labels[:101]) for k in ('force_x','force_y','force_z')}
    assert set(counts.values())=={101} and 'forces[forces == -999] = 0.0' in (SRC/'evaluate_actuator.py').read_text()
    prev=read(PUBLIC/'parallel/late-20261215/U2-force.json')
    assert prev['csv_sha256']==sha(path)
    ref={r['test_window']:r for r in prev['force_error_trends']}
    q=PUBLIC/'parallel/cpu-20261212/training/U2'
    data=[r for r in tsv(q/'task_trends.tsv') if r['task']==item and r['stage']=='3' and r['metric']=='Force' and r['test_window'] in ['100','300','600']]
    assert len(data)==3 and all(int(r['last_test'])==21200 for r in data)
    checks=[]
    for v in data:
        pr=ref[v['test_window']]
        assert float(pr['last5_mean'])==float(v['previous5_mean'])
        checks.append(dict(window=v['test_window'],before_incident=float(pr['previous5_mean']),incident_mean=float(pr['last5_mean']),current_mean=float(v['last5_mean']),at20700=float(pr['last_value']),at21200=float(v['last_value'])))
    tab(OUT/'U2-200g.tsv',checks)
    comparisons=[]
    for c in ('W2','W4','S1','U2'):
        tests=tsv(PUBLIC/'r2'/c/'tests.tsv')
        for key in ['Test/Max_deg','Test/Max_deg_ema','Test/Grip_mm']:
            if key not in tests[-1]:continue
            f=lambda r:float(r[key])
            comparisons.append(dict(job=c,metric=key,epoch=tests[-1]['epoch'],value=f(tests[-1]),prior5=mean(map(f,tests[-10:-5])),last5=mean(map(f,tests[-5:])),best=min(map(f,tests))))
    tab(OUT/'trend.tsv',comparisons)
    print('U2',checks)
if __name__=='__main__':
    report()
    compare_cases()
