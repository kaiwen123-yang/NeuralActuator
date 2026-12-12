"""No-launch D54 check. Use the live mix_gate observation or replay the saved endpoints."""
from common import ROOT,PUBLIC,STATE,REV,JOBS,read,now
from history import events,window
from statistics import mean
from math import isfinite,ceil
from pathlib import Path
import os,sys,json

def breakdown(perf,plan):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    settings=read(PUBLIC/'r0/jobs.json')
    assert set(perf['tracks'])==set(plan['owners'])=={'W1','F1','F2','U1','U2','P1'}
    results={}
    for c,t in perf['tracks'].items():
        cfg=settings[c]['settings']
        folder=ROOT/'runs'/t['run']/'code/NeuralActuator/outputs'/('logs_'+JOBS[c][0])
        ds=events(folder)
        end=t['epoch'];start=end-200
        assert window(cfg,start)==window(cfg,end)==t['horizon']
        assert cfg['batch_size']*cfg['sim_step_size']*t['horizon']==t['work']
        assert ds[start]['time']>1797066900 and abs(ds[end]['time']-t['ts'])<0.001
        groups={'ordinary':[],'validation':[],'test':[]}
        for i in range(start,end):
            q='test' if i%cfg['eval_interval']==0 else ('validation' if i%cfg['val_interval']==0 else 'ordinary')
            if q=='test':assert isfinite(ds[i]['Test/Max_deg'])
            if q!='ordinary':assert isfinite(ds[i]['Loss/Val_Total'])
            assert isfinite(ds[i+1]['Loss/Train_Total'])
            dt=ds[i+1]['time']-ds[i]['time']
            assert dt>0
            groups[q].append(dt)
        plain,val,test=[mean(x) for x in groups.values()]
        secs=ds[end]['time']-ds[start]['time']
        assert sum(map(len,groups.values()))==200 and abs(sum(map(sum,groups.values()))-secs)<.001
        results[c]=dict(first_marker=start,last_marker=end,intervals={k:len(v) for k,v in groups.items()},
            window=t['horizon'],wall_seconds=round(secs,3),mean_seconds=round(secs/200,3),
            ordinary_seconds=round(plain,3),validation_seconds=round(val,3),test_seconds=round(test,3),
            excess_percent=round((1-plain*200/secs)*100,2),
            approximate_test_excess_percent=round(100*len(groups['test'])*(test-val)/secs,2),
            events_per_hour=round(720000/secs,2),training_substeps_per_hour=round(720000*t['work']/secs,2))
    required=ceil(plan['total_mib']*.195)+1024+plan['reserve_mib']
    headroom={'+'.join(group) or 'current':int(plan['available_mib']+sum(plan['committed_mib'][c] for c in group)-required)
              for group in [(),('P1',),('P1','F1'),('P1','F2'),('W1',),('F1','F2')]}
    return dict(segments=results,cycle_work_per_h=round(sum(x['training_substeps_per_hour'] for x in results.values())),
                s1_minimum_mib=required,hypothetical_margin_mib=headroom)

def main():
    if len(sys.argv)>1:
        old=read(Path(sys.argv[1]))
        assert old['analysis']==breakdown(old['feedback'],old['resources'])
        print('Matched all six historical endpoints')
        return
    import fill_runtime as rt
    state=read(PUBLIC/'parallel/mixing-20261212/feedback.json')
    assert state['mode']=='watch' and state['armed'] and state['reason']=='steady'
    snap=rt.observe_plan({'P1','U1'})
    assert not snap['action'] and snap['slots']==0 and snap['reserve_mib']==12000
    assert all(p in rt.procs() for p in state['peer_pids_at_deployment'].values())
    analysis=breakdown(state,snap)
    print(json.dumps(dict(at=now(),commit=REV,feedback=state,resources=snap,analysis=analysis),indent=2,allow_nan=False))

if __name__=='__main__':main()
