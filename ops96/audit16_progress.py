"""Snapshot the latest scalar events and rates, with no GPU changes and no completion inference."""
from audit16_speed import *
from eval15_driver import check,LIVE,procs
def cycle(c):
    m=getread(c);cfg=read(PUBLIC/'r0/jobs.json')[c]['settings']
    stream=events(ROOT/m['output_path']/('logs_'+m['job']))
    last=max(k for k,v in stream.items() if 'Loss/Train_Total' in v)
    assert last>=read(OUT/'capture.json')['weights'][c+'-last']['epoch']
    assert m['status']=='training' and len([i for i in range(last+1) if math.isfinite(stream[i]['Loss/Train_Total'])])==last+1
    end=last//100*100
    raw=details(c,end-2000,end,stream)
    te=[i for i in sorted(stream) if i<=last and 'Test/Max_deg' in stream[i]]
    assert all(math.isfinite(stream[i]['Test/Max_deg']) for i in te)
    best=min(te,key=lambda i:stream[i]['Test/Max_deg'])
    p=psutil.Process(LIVE[c])
    assert p.cwd()==str(ROOT/m['training_path'])
    record=dict(job=c,pid=p.pid,run_id=m['run_id'],epoch=last,window=window(cfg,last),batch=cfg['batch_size'],
        latest_test=te[-1],latest_max_mean_deg=stream[te[-1]]['Test/Max_deg'],best=best,best_max_mean_deg=stream[best]['Test/Max_deg'],
        loss=stream[last]['Loss/Train_Total'],all_logged_train_finite=True,hourly=raw['events_h'],
        last_event=datetime.fromtimestamp(stream[last]['time'],timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        context='MPS' if 'CUDA_MPS_PIPE_DIRECTORY' in p.environ() else 'CUDA')
    print(c,last,te[-1],best,round(record['latest_max_mean_deg'],6),round(raw['events_h'],3),flush=True)
    return record,raw,stream[last]['time']
def run():
    check()
    rows=[];recent=[]
    for c in LIVE:
        item,detail,t=cycle(c)
        if c=='W2':
            a=3600/detail['events_h']
            child=read(PUBLIC/'r0/jobs.json')['W3']['settings']
            b=a+detail['eval_extra_per_cycle_s']*(1/child['eval_interval']-1/100)
            left=30000-item['epoch']-1
            stamp=lambda s:datetime.fromtimestamp(s,timezone(timedelta(hours=8))).isoformat(timespec='minutes')
            eta=dict(w2_snapshot=stamp(t),w2_full_budget_training=stamp(t+left*a),w3_estimated_hourly=3600/b,
                   w3_full_budget_training=stamp(t+left*a+15000*b),early_stop_predicted=False,
                   assumptions='Constant four-job rate. W3 test frequency doubled. No queue gaps, preflight, stage transitions, final evaluation or publication.')
        rows.append(item);recent.append(detail)
    assert set(procs())==set(LIVE.values())|{68876}
    hand=read(OUT/'handoff.json')
    assert psutil.pid_exists(hand['pid']) and hand['mode']=='waiting'
    assert read(STATE/'jobs/W3.json')['status']=='pending'
    tab(OUT/'live.tsv',rows);tab(OUT/'latest-rates.tsv',recent)
    print(eta)
    write(OUT/'live.json',dict(at=now(),jobs=rows,capacity=check(),estimate=eta))
if __name__=='__main__':run()
