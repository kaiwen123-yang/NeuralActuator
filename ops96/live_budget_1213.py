"""Diagnostic only. Compile the active six wall-clock rates with both test and validation intervals."""
from common import *
from history import events,window
import math,statistics as st,re,psutil
import fill_runtime as rt
from w1_lanes import snapshot,pick,PIDS,package
import w1_parent
from fill_policy import budget,cost,FRACTIONS

def stamp(t):
    return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')

def workload(cfg,cur,end):
    bounds=[0,*cfg.get('curriculum_epochs',[]),cfg['epochs']]
    intervals=list(zip(bounds,bounds[1:],cfg.get('curriculum_steps',[])+[cfg['rollout_steps']],strict=False))
    return sum(max(0,min(b,end)-max(a,cur))*w for a,b,w in intervals)*cfg['batch_size']*cfg['sim_step_size']

def measure():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    cfgs=read(PUBLIC/'r0/jobs.json')
    f=PUBLIC/'parallel/mixing-20261212/feedback.json'
    state,hw,used=snapshot()
    assert set(used)==set(PIDS) and not pick(state,hw,used)
    for c in ('W2','W4'):assert package(c)['checkpoint_sha256']==w1_parent.BEST
    proc=rt.procs();live={};streams={}
    for c in ('S1','P1','F2','F1','U1','U2'):
        m=state[c];r=ROOT/'runs'/m['run_id'];cfg=cfgs[c]['settings']
        assert m['status']=='training' and not (r/'exit.json').exists() and PIDS[c] in proc
        assert Path(psutil.Process(PIDS[c]).cwd())==ROOT/m['training_path'] and sha(r/'original.yaml')==cfgs[c]['config_sha256']
        assert sha(r/'dependencies.txt')==m['environment_sha256']
        so={Path(v.split()[-1]).name for v in Path('/proc',str(PIDS[c]),'maps').read_text().splitlines() if '/libmujoco.so.' in v}
        assert len(so)==1
        logs=ROOT/m['output_path']/('logs_'+m['job'])
        rows=events(logs)
        train=sorted(i for i,v in rows.items() if 'Loss/Train_Total' in v)
        val=sorted(i for i,v in rows.items() if 'Loss/Val_Total' in v)
        test=sorted(i for i,v in rows.items() if 'Test/Max_deg' in v)
        assert train==list(range(len(train))) and val and test
        e=train[-1];streams[c]=rows
        text=(r/'console.log').read_text(errors='replace')
        def count(ids,key):return sum(not math.isfinite(rows[i][key]) for i in ids)
        best=min(test,key=lambda i:rows[i]['Test/Max_deg'])
        ix=[i+1 for i in test if i+1<=e and i>e-501]
        assert len(ix)>=2
        a,b=ix[0],ix[-1]
        rate=(b-a)*3600/(rows[b]['time']-rows[a]['time'])
        lens=[(i,rows[i+1]['time']-rows[i]['time']) for i in range(a,b)]
        during_test=sum(t for i,t in lens if i%cfg['eval_interval']==0)
        plain=st.median(t for i,t in lens if i%cfg['val_interval']!=0)
        x=dict(pid=PIDS[c],execution=m['execution'],run_id=m['run_id'],solver_lib=so.pop(),code=c,epoch=e,at=stamp(rows[e]['time']),
           horizon=window(cfg,e),batch=cfg['batch_size'],sim_steps=cfg['sim_step_size'],end=cfg['epochs'],
           nonfinite_train=count(train,'Loss/Train_Total'),nonfinite_val=count(val,'Loss/Val_Total'),
           nonfinite_test=count(test,'Test/Max_deg'),nan_loss_warnings=text.count('[WARN] NaN loss'),
           fatal=text.count('FATAL ERROR'),logged_train_events=len(train),val_events=len(val),tests=len(test),last_test=test[-1],
           last_max_deg=rows[test[-1]]['Test/Max_deg'],best_test=best,best_max_deg=rows[best]['Test/Max_deg'],
           grip_mm=rows[test[-1]].get('Test/Grip_mm'),force_N=rows[test[-1]].get('Test/Force_N'),
           cycle=[a,b],cycle_rate=rate,ordinary_median_s=plain,test_interval_fraction=during_test/sum(t for _,t in lens))
        live[c]=x
        print(c,e,round(rate,2),x['last_test'],x['last_max_deg'],x['force_N'],x['nonfinite_train'],x['nan_loss_warnings'],flush=True)
    common_end=min(v[live[c]['epoch']]['time'] for c,v in streams.items())
    # The short-window sensor branch started last. Bound the common segment from its first train event.
    start=max(v[0]['time'] for v in streams.values())
    rates=[]
    for seconds in [1800,3600,common_end-start]:
        rates_by={}
        for c,stream in streams.items():
            training=[i for i,v in stream.items() if common_end-seconds<v.get('time',0)<=common_end]
            rates_by[c]=len(training)*3600/seconds
        work=sum(rate*live[c]['batch']*live[c]['horizon']*live[c]['sim_steps'] for c,rate in rates_by.items())
        rates.append(dict(from_at=stamp(common_end-seconds),to_at=stamp(common_end),seconds=seconds,events_hour=sum(rates_by.values()),by_job=rates_by,work_hour=work))
    feedback=read(f)
    assert feedback['armed'] and set(feedback['tracks'])==set(PIDS) and feedback['mode']=='watch'
    assert all(v and all(v['hourly']) for v in feedback['tracks'].values())
    for c,v in feedback['tracks'].items():
        assert v['run']==live[c]['run_id'] and v['horizon']==live[c]['horizon']
        live[c]['latest_epoch']=v['epoch']
        live[c]['last_200_rate']=200/sum(100/n for n in v['hourly'])
    now_dt=datetime.fromisoformat(feedback['at'])
    left={}
    for c in JOBS:
        if c=='W1':continue
        cfg=cfgs[c]['settings']
        start=live[c]['latest_epoch']+1 if c in live else 0
        left[c]=dict(remaining=cfg['epochs']-start,work=workload(cfg,start,cfg['epochs']),from_epoch=start)
    cap=sum(v['remaining'] for v in left.values());steps=sum(v['work'] for v in left.values())
    freq=sum(v['last_200_rate'] for v in live.values())
    throughput=sum(v['work']*live[c]['last_200_rate'] for c,v in feedback['tracks'].items())
    old=tsv(PUBLIC/'parallel/mixing-20261212/phases.tsv')
    base=float(old[0]['total_substeps_per_hour'])
    need=(datetime.fromisoformat('2026-12-17T22:00:00+08:00')-now_dt).total_seconds()/3600
    def when(hours):
        return dict(hours=hours,days=hours/24,eta=(now_dt+timedelta(hours=hours)).isoformat(timespec='minutes'))
    forecasts=dict(P1_remaining=when(left['P1']['remaining']/live['P1']['last_200_rate']),
        s1_2000=when((2000-left['S1']['from_epoch'])/live['S1']['last_200_rate']),
        flat_events=when(cap/freq),substep_weighted=when(steps/throughput),
        earlier_peak_mix=when(steps/base),half_remaining_substeps=when(steps*.5/throughput),
        target_hours=need,required_work_hour=steps/need,speedup_required=steps/(throughput*need))
    hwbudget=budget(state,hw,used,False)
    available=hwbudget['available_mib']-hwbudget['reserve_mib']
    costs={c:cost(c,FRACTIONS[c],hw['total_mib']) for c in ('W2','W4','P2')}
    entry=dict(live=live,as_of=feedback['at'],measured=now(),intervals=rates,caps=left,total_remaining=cap,total_substeps=steps,
        current_events_hour=freq,current_work_hour=throughput,previous_reference_hour=base,forecasts=forecasts,
        reference='Old six with other stages, mixture and solvers. Not a forecast of achievable speed.',
        assumption='No further W1 training. Training only. Full budgets unless stated. Includes periodic test costs, not future preflights, final releases, dependency gaps, retries or publication. Event counts are not optimizer counters.',
        budget=hwbudget,after_reserve=available,admission_costs=costs,after_P1_only=available+hwbudget['committed_mib']['P1'],
        controller=feedback['pid'],policy=feedback['reason'],waiting=read(w1_parent.PUB/'admission.json')['waiting'])
    print(entry['as_of'],cap,freq,steps,throughput,forecasts,flush=True)
    write(Path(os.environ['S1_EVIDENCE'])/'rates.json',entry)
if __name__=='__main__':measure()
