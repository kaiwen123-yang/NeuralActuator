"""Read only the six current D54 attempts, compute common-window throughput and a budget sensitivity."""
from common import *
import math,re,psutil,statistics
from history import events,window
import fill_runtime as rt
from fill_policy import plan,cost,RESERVE,S_POOLS
from s1_policy import SIX
dest=ROOT/'gradient-audit-20261212/evening-more'
def at(ts):return datetime.fromtimestamp(ts,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def measure():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    jobs=read(PUBLIC/'r0/jobs.json')
    live=rt.current();used=rt.identify(live);assert set(used)==set(SIX)
    snap=rt.observe_plan({'P1','U1'})
    assert not snap['slots'] and not snap['action']
    tracks=[];history={}
    for c in ('W1','F1','F2','P1','U1','U2'):
        m=live[c];cfg=jobs[c]['settings'];r=ROOT/'runs'/m['run_id']
        assert m['status']=='training' and m['config_sha256']==jobs[c]['config_sha256']==sha(r/'original.yaml')
        assert not (r/'exit.json').exists()
        if c in ('P1','U1'):assert m['restart_of']==SIX[c] and m['mujoco']==m['mjx']=='3.10.0'
        else:assert m['run_id']==SIX[c]
        stream=events(ROOT/m['output_path']/('logs_'+m['job']))
        train=sorted(i for i,v in stream.items() if 'Loss/Train_Total' in v)
        assert train==list(range(len(train)))
        val=sorted(i for i,v in stream.items() if 'Loss/Val_Total' in v)
        test=sorted(i for i,v in stream.items() if 'Test/Max_deg' in v)
        assert test and val
        history[c]=[stream[i] for i in train]
        text=(r/'console.log').read_text(errors='replace')
        best=min(test,key=lambda i:stream[i]['Test/Max_deg'])
        counts=cfg['epochs']-len(train)
        info=dict(code=c,run_id=m['run_id'],at=at(stream[train[-1]]['time']),n=len(train),epoch=train[-1],
            cap=cfg['epochs'],window=window(cfg,train[-1]),remaining=counts,first_event=at(stream[0]['time']),
            train_nonfinite=sum(not math.isfinite(stream[i]['Loss/Train_Total']) for i in train),
            val_nonfinite=sum(not math.isfinite(stream[i]['Loss/Val_Total']) for i in val),
            test_nonfinite=sum(not math.isfinite(stream[i]['Test/Max_deg']) for i in test),
            train_loss=stream[train[-1]]['Loss/Train_Total'],val_loss=stream[val[-1]]['Loss/Val_Total'],val_epoch=val[-1],
            n_tests=len(test),last_test=test[-1],test_max_deg=stream[test[-1]]['Test/Max_deg'],
            test_grip_mm=stream[test[-1]]['Test/Grip_mm'],best_epoch=best,best_max_deg=stream[best]['Test/Max_deg'],
            loss_warnings=text.count('[WARN] NaN loss'),fatal=text.count('FATAL ERROR'))
        if c=='F1':
            info['target_deg']=cfg['target_mae_threshold'];info['target_grip_mm']=cfg['target_gripper_threshold']
            info['test_series']=[dict(epoch=i,max_deg=stream[i]['Test/Max_deg'],grip_mm=stream[i]['Test/Grip_mm']) for i in test]
            for k,z in [('recent5',test[-5:]),('previous5',test[-10:-5])]:
                info[k]=dict(first=z[0],last=z[-1],mean_deg=statistics.mean(stream[i]['Test/Max_deg'] for i in z),
                median_deg=statistics.median(stream[i]['Test/Max_deg'] for i in z),mean_grip_mm=statistics.mean(stream[i]['Test/Grip_mm'] for i in z))
        tracks.append(info)
    end=min(v[-1]['time'] for v in history.values());oldest=max(v[0]['time'] for v in history.values())
    assert end-oldest>=1800
    scopes=[]
    for span in (1800, end-oldest):
        lo=end-span
        rates={}
        for k,arr in history.items():
            seg=[x for x in arr if lo<x['time']<=end]
            rates[k]=dict(events=len(seg),events_per_hour=len(seg)*3600/span,tests=sum('Test/Max_deg' in x for x in seg),
                          validations=sum('Loss/Val_Total' in x for x in seg))
        scopes.append(dict(start=at(lo),end=at(end),seconds=span,tracks=rates,total_hourly=sum(v['events_per_hour'] for v in rates.values())))
    # Separate complete test cycles per job to avoid a busy or idle boundary dominating the forecast.
    balanced=0.;all_cycles=True
    for row in tracks:
        c=row['code'];arr=history[c]
        indices=[z['epoch'] for z in arr if z['time']>=oldest and 'Test/Max_deg' in z and z['epoch']+1<len(arr)]
        if len(indices)>=2:
            a,b=indices[0]+1,indices[-1]+1
            assert b>a
            hz=(b-a)*3600/(arr[b]['time']-arr[a]['time']);balanced+=hz
            row.update(cycle_from=a,cycle_to=b,cycle_rate=hz)
        else:all_cycles=False
        def summary(lo,hi):
            intervals=[(arr[i-1]['epoch'],arr[i]['time']-arr[i-1]['time']) for i in range(1,len(arr)) if lo<=arr[i-1]['time'] and arr[i]['time']<=hi]
            ev=jobs[c]['settings']['eval_interval']
            ordinary=[v for i,v in intervals if i%10!=0]
            val=[v for i,v in intervals if i%10==0 and i%ev!=0]
            test=[v for i,v in intervals if i%ev==0]
            def med(x):return round(statistics.median(x),3) if x else None
            return dict(ordinary=med(ordinary),validation=med(val),test=med(test),test_intervals=len(test),
                        test_share=round(sum(test)/sum(v for i,v in intervals),4) if intervals else None,
                        start=at(lo),end=at(hi))
        row['costs']=summary(oldest,end)
        if c in ('W1','F1','F2','U2'):
            row['five_job_costs']=summary(datetime.fromisoformat('2026-12-12T15:00:22+08:00').timestamp(),datetime.fromisoformat('2026-12-12T16:00:22+08:00').timestamp())
    maximum=sum(jobs[k]['settings']['epochs'] for k in JOBS)
    completed=sum(r['n'] for r in tracks)
    left=maximum-completed
    stamp=datetime.fromisoformat(now());deadline=datetime.fromisoformat('2026-12-17T22:00:00+08:00')
    hours=(deadline-stamp).total_seconds()/3600
    scenarios=[('last_30min',scopes[0]['total_hourly']),('common_since_U1',scopes[1]['total_hourly'])]
    if all_cycles:scenarios.append(('complete_test_cycles',balanced))
    scenarios.append(('earlier_six_reference',read(PUBLIC/'parallel/backfill-20261212/rates.json')['total_events_per_hour']))
    estimates=[dict(sample=k,rate=v,days=left/v/24,date=(stamp+timedelta(hours=left/v)).isoformat(timespec='minutes')) for k,v in scenarios]
    data=dict(at=stamp.isoformat(),rates=scopes,tracks=tracks,maximum=maximum,current_attempt_events=completed,
          remaining=left,deadline=deadline.isoformat(),hours_to_target=hours,required_rate=left/hours,projections=estimates,
          s1_cutoff_mib=cost('S1',min(S_POOLS),snap['total_mib'])+RESERVE,admission=snap,
          scope='Ceiling workload only. Old attempts excluded. Early stopping, future costs, remaining dependency gaps, final verification and publication are unknown.')
    write(dest/'rates.json',data)
    print('RATE',[(q['start'],q['end'],q['total_hourly']) for q in scopes],left,left/hours,estimates)
    for x in tracks:print(x['code'],x['epoch'],x['last_test'],x['test_max_deg'],x.get('cycle_rate'),x['train_nonfinite'],x['val_nonfinite'],x.get('recent5'),x.get('previous5'))
if __name__=='__main__':measure()
