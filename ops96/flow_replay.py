"""Read real 12 December cohorts. Counterfactual cost, not a new training run."""
from admission_flow import *
from mix_policy import rate
from mix_backtest import ts
from s1_policy import SIX

def historical():
    cfg=read(PUBLIC/'r0/jobs.json')
    start=ts('14:46:00')
    before={};after={};elapsed={};parts={}
    for c,run in SIX.items():
        data=events(ROOT/'runs'/run/'code/NeuralActuator/outputs'/('logs_'+JOBS[c][0]))
        early={i:v for i,v in data.items() if ts('13:00:00')<=v.get('time',0)<ts('14:40:00')}
        before[c]=rate(run,early,cfg[c]['settings'],ts('13:00:00'))
        if c=='P1':continue
        late={i:v for i,v in data.items() if start<=v.get('time',0)<ts('16:33:00')}
        origin=min(late)
        parts[c]=blocks(late,start,cfg[c]['settings'],before[c]['horizon'])
        assert parts[c]
        elapsed[c]={str(n):round(late[origin+n]['time']-start,2) for n in (40,100,200)}
        after[c]=rate(run,{i:v for i,v in late.items() if i<=origin+200},cfg[c]['settings'],start)
    assert full(before) and full(after)
    from mix_policy import compare
    short=ordinary_check(before,parts);long=compare(before,after)
    return dict(at=now(),early=short,full=long,elapsed_seconds=elapsed,
                first_possible_40_s=max(v['40'] for v in elapsed.values()),
                first_possible_100_s=max(v['100'] for v in elapsed.values()),
                cost_only=True,entered=False,reason='Old P1 was MPS and had failed. No P2 eligibility or new worker.',
                diagnostic_only=True)

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    print(json.dumps(historical(),allow_nan=False))
