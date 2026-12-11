"""Validate cold shape tests, numerical replay, actual capacity and synchronized throughput."""
from common import *
from history import events
from collections import Counter
import statistics as st,math
from cohort import PROFILES
def baseline(job):
    return ROOT/'diagnostics'/read(STATE/(job+'.diagnostic.json'))['directory']
def check_case(d,code):
    job=JOBS[code][0]
    end=read(d/'exit.json')
    marker=read(d/'passed.json')
    assert marker['job']==job and end['exit_code']==0
    cfg=read(PUBLIC/'r0/jobs.json')[code]
    assert sha(SRC/'configs'/(job+'.yaml'))==cfg['config_sha256']
    launch=read(d/'launch.json')
    if code in PROFILES:assert float(launch['env']['XLA_CLIENT_MEM_FRACTION'])==PROFILES[code][0]
    assert launch['env']['XLA_PYTHON_CLIENT_PREALLOCATE']=='true'
    records=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()]
    assert records[0]['config_sha256']==cfg['config_sha256']
    assert records[-1]['event']=='passed' and len({x['pid'] for x in records})==1
    items=read(d/'updates.json')
    assert marker['updates']==items and all(r['backend']=='gpu' and r['x64'] and r['batch']==cfg['settings']['batch_size'] for r in items)
    assert not any(x['nan_in_outputs'] or not x['finite'] for x in items)
    assert [r['step_after'] for r in items]==list(range(1,len(items)+1))
    log=(d/'console.log').read_text(errors='replace')
    assert 'RESOURCE_EXHAUSTED' not in log and 'FATAL ERROR' not in log
    if code in ('F1','F2'):assert 'Test MAE @Full:' in log and 'Val Loss' in log
    windows=cfg['settings']['curriculum_steps']+[cfg['settings']['rollout_steps']]
    rows=[]
    for h in windows:
        a=[r for r in items if r['window']==h]
        assert sum(r['accepted'] and r['grad_finite'] and r['max_param_delta']>0 for r in a)==2
        p=end['peaks'][str(h)]
        assert p['process_mib']>0 and p['compute_processes']>=3
        rows.append(dict(code=code,job=job,window=h,batch=a[0]['batch'],attempted=len(a),
            changed=sum(r['accepted'] for r in a),skips=sum(not r['grad_finite'] for r in a),
            lower_s=a[0]['lower_s'],compile_or_cache_s=a[0]['xla_compile_s'],xla_temp_bytes=a[0]['xla_temp_bytes'],
            card_mib=p['card_mib'],process_mib=p['process_mib'],rss_mib=p['rss_mib'],cpu_pct=p['cpu_pct'],
            gpu_pct=p['gpu_pct'],x64=True,oom=False))
    identity=dict(code=code,case=d.name,attempts=len(items),events_sha256=sha(d/'events.jsonl'),
        receipt_sha256=sha(d/'exit.json'),config_sha256=cfg['config_sha256'],exit_code=0)
    if code in ('S1','W1'):
        old=read(baseline(job)/'updates.json')
        assert len(old)==len(items)
        same=all(all(x[k]==y[k] for k in ('step_after','batch','window','grad_finite','accepted','x64','notfinite_count','total_notfinite')) for x,y in zip(old,items))
        loss=max(abs(r['loss']-s['loss']) for r,s in zip(old,items))
        delta=max(abs(r['max_param_delta']-s['max_param_delta']) for r,s in zip(old,items))
        accepted_loss=max(abs(r['loss']-s['loss']) for r,s in zip(old,items) if s['accepted'])
        relative=max(abs(r['loss']-s['loss'])/max(1,abs(r['loss'])) for r,s in zip(old,items))
        # Preserve the rejected-step discrepancy. Apply the same absolute bound
        # to every accepted update; additionally inspect relative error on all attempts.
        assert same and accepted_loss<1e-5 and relative<1e-6 and delta<1e-6,(same,loss,accepted_loss,relative,delta)
        identity.update(max_abs_loss_delta=loss,all_attempts_within_abs_1e_minus_5=loss<1e-5,
            max_accepted_abs_loss_delta=accepted_loss,max_relative_loss_delta=relative,
            max_abs_parameter_change_delta=delta,decisions_match=same)
    return identity,rows

def benchmark(group,primary):
    ds=events(ROOT/primary['output_path']/'logs_weight_all')
    gaps=[(k,r['time'],ds[k+1]['time']) for k,r in ds.items() if 'time' in r and 'time' in ds.get(k+1,{})]
    ordinary=st.median(b-a for k,a,b in gaps if 11<=k<399 and k%10)
    val=st.median(b-a for k,a,b in gaps if 11<=k<399 and k%10==0 and k%100)
    times={}
    for code in PROFILES:
        p=group/code
        result=read(p/'exit.json')
        assert result['exit_code']==0 and result['peaks']['all']['compute_processes']>=5
        times[code]=[json.loads(l) for l in (p/'timings.jsonl').read_text().splitlines()]
        assert len(times[code])==30
        assert all(t['backend']=='gpu' and t['x64'] and t['finite'] for t in times[code])
    targets={'S1':'force_sensor','F1':'weight_all','F2':'weight_all'}
    data=[]
    for h in (128,320):
        by={c:[x for x in t if x['window']==h][1:] for c,t in times.items()}
        left=max(x[0]['start'] for x in by.values())
        right=min(x[-1]['end'] for x in by.values())
        assert right>left
        primary_steps=[(k,b-a) for k,a,b in gaps if a>=left and b<=right]
        assert len(primary_steps)>=3 and all(k%100!=0 for k,_ in primary_steps)
        elapsed=sum(t for k,t in primary_steps)
        base=sum(ordinary if k%10 else val for k,t in primary_steps)
        throughput=base/elapsed
        data.append(dict(window=h,lane='resident',job='weight_all',actual_window=128,calls=len(primary_steps),
            solo_s=base/len(primary_steps),concurrent_s=elapsed/len(primary_steps),work_per_second=throughput))
        for code,job in targets.items():
            recs=[x for x in by[code] if x['end']>=left and x['start']<=right]
            assert len(recs)>=4
            solo=read(baseline(job)/'updates.json')
            reference=st.median(x['update_s'] for x in solo if x['window']==h and x['repeat']>1)
            measured=st.mean(x['end']-x['start'] for x in recs)
            throughput+=reference/measured
            data.append(dict(window=h,lane='probe_'+code,job=job,actual_window=h,calls=len(recs),
                solo_s=reference,concurrent_s=measured,work_per_second=reference/measured))
        data.append(dict(window=h,lane='total',job='normalized_work',actual_window=None,calls=None,solo_s=None,
                         concurrent_s=None,work_per_second=throughput))
    return data

def verify(path):
    rec=read(path)
    primary=read(STATE/'jobs/W1.json')
    assert primary['run_id']==rec['primary_run'] and primary['status']=='training'
    info=read(PUBLIC/'r0/resources.json')
    out=PUBLIC/'parallel'/rec['group']
    out.mkdir(parents=True,exist_ok=True)
    rows=[];ids=[]
    for code,name in rec['cases'].items():
        metadata,measurements=check_case(ROOT/'parallel'/name,code)
        ids.append(metadata);rows.extend(measurements)
    assert set(rec['cases'])=={'W1','S1','F1','F2'}
    old=read(STATE/'weight_all.diagnostic.json')['peaks']['all']
    previous=read(STATE/'force_sensor.diagnostic.json')['peaks']['all']
    memory=old['process_mib']+sum(max(r['process_mib'] for r in rows if r['code']==code) for code in PROFILES)
    rss=old['rss_mib']+previous['rss_mib']+sum(max(r['rss_mib'] for r in rows if r['code']==code) for code in ['F1','F2'])
    margin=info['total_mib']-memory-1024
    assert margin>9500 and rss<78000
    bench=benchmark(ROOT/'parallel'/rec['group'],primary)
    gain={str(r['window']):r['work_per_second'] for r in bench if r['lane']=='total'}
    ok=min(gain.values())>1.05
    tab(out/'windows.tsv',rows)
    tab(out/'throughput.tsv',bench)
    write(out/'replay.json',ids)
    result=dict(at=now(),gpu=info['gpu'],primary_pid=rec['primary_pid'],primary_run=primary['run_id'],qualified=ok,
        lanes=list(PROFILES),projected_gpu_process_mib=memory,reserve_after_1gib_overhead=margin,
        sum_of_peak_rss_mib=rss,measured_speed_ratio=gain,checks=ids,
        resource_note='Independent training jobs. Simultaneous load probes use two W1 replicas and one S1, not formal results.')
    write(out/'admission.json',{k:v for k,v in result.items() if k!='primary_pid'})
    return result
if __name__=='__main__':print(verify(Path(sys.argv[1])))
