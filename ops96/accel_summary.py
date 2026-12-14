"""Observe the S1 transition and record real event intervals. Does not read the live cache file."""
from common import *
from accel_driver import BASE,OUT,LIVE
from signals96 import Changes,MOVED
from history import events,window
from measure import procs
import os,time,math,statistics,psutil
def stamp(v):return datetime.fromtimestamp(v,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def main():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    record=OUT/'S1-320.json'
    ch=Changes();ch.add(OUT,MOVED);ch.add(STATE/'jobs',MOVED)
    while True:
        proof=read(record)
        m=read(STATE/'jobs/S1.json')
        assert m['run_id']==proof['run_id'] and proof['pid']==LIVE['S1']
        if proof.get('observation_ended') or m['status']!='training':break
        if any(w<0 for w,_,_ in ch.take()):raise RuntimeError('inotify overflow')
    p=ROOT/'runs'/m['run_id']
    src=ROOT/m['training_path']
    assert sha(p/'original.yaml')==m['config_sha256'] and sha(src/'train_actuator_diffsim.py')==proof['build']['trainer_sha256']
    source_ok(src)
    cfg=read(PUBLIC/'r0/jobs.json')['S1']['settings']; assert cfg['batch_size']==32
    ds=events(ROOT/m['output_path']/('logs_'+m['job']))
    tests=[k for k,v in ds.items() if 'Test/Max_deg' in v]
    assert max(tests)>=5000 and 'time' in ds[5000]
    for k in range(5001):assert 'time' in ds[k] and math.isfinite(ds[k]['Loss/Train_Total'])
    timing=[]
    for k in (2000,5000):
        seconds=ds[k]['time']-ds[k-1]['time']
        ordinary=[ds[i+1]['time']-ds[i]['time'] for i in range(k-40,k-1) if i%cfg['val_interval']]
        timing.append(dict(epoch=k,window=window(cfg,k),previous_at=stamp(ds[k-1]['time']),
            train_event_at=stamp(ds[k]['time']),wall_s=round(seconds,4),previous_ordinary_median=round(statistics.median(ordinary),4),
            logged_loss=ds[k]['Loss/Train_Total'],val_total=ds[k]['Loss/Val_Total'],max_deg=ds[k]['Test/Max_deg']))
    samples=[]
    with (p/'samples.tsv').open() as f:
        for x in csv.DictReader(f,delimiter='\t'):
            if ds[4999]['time']<=float(x['unix_s'])<=ds[5000]['time']:samples.append(x)
    assert samples
    first_access=proof.get('first_access')
    valid=bool(first_access and ds[4999]['time']-1<=datetime.fromisoformat(first_access).timestamp()<=ds[5000]['time']+1)
    peak=max(float(x['process_mib']) for x in samples)
    after=ds.get(5001,{}).get('Loss/Train_Total')
    if after is not None:assert math.isfinite(after)
    out=dict(at=now(),run_id=m['run_id'],initial_seed=m['seed'],batch=cfg['batch_size'],source=REV,
        s1_receipt_sha256=sha(record),read_during_transition=valid,access_at=first_access,
        seconds_delta_observed=round(timing[0]['wall_s']-timing[1]['wall_s'],4),timings=timing,
        first_320_process_peak_mib=peak,min_free_mib=min(float(x['free_mib']) for x in samples),sample_count=len(samples),
        first_320_test_complete=True,continued_epoch_5001=after is not None,loss_5001=after,original_status=m['status'],
        note='Observed loss-to-loss intervals before periodic validation/test. Different horizons and loads. No claim of exact counterfactual saving.')
    write(OUT/'S1-live-transition.json',out)
    print(json.dumps(out),flush=True)
if __name__=='__main__':main()
