"""Exercise both 100-step comparisons on the actual pre/post departure series.
The candidate and admission are hypothetical. Only the original timing is real.
"""
from common import *
from history import events
from mix_policy import decide,rate,full
from s1_policy import SIX

def ts(t):
    return datetime.fromisoformat('2026-12-12T'+t+'+08:00').timestamp()
def replay():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    cfg=read(PUBLIC/'r0/jobs.json')
    old={};post={};origin={}
    for c,run in SIX.items():
        rows=events(ROOT/'runs'/run/'code/NeuralActuator/outputs'/('logs_'+JOBS[c][0]))
        def take(a,b):
            cut={i:v for i,v in rows.items() if ts(a)<=v.get('time',0)<ts(b)}
            return rate(run,cut,cfg[c]['settings'],ts(a)),min(cut)
        old[c]=take('13:00:00','14:40:00')[0]
        if c!='P1':post[c],origin[c]=take('14:46:00','16:33:00')
    assert full(old) and full(post)
    mode,why,ratios=decide('P2',old,post,origin)
    assert len(ratios)==2 and mode=='pass' and why=='no_consistent_advantage'
    return dict(at=now(),actual_admission=False,scope='Historical cost check only. P2 had no valid parent. Never issue a ticket.',
                before=old,after=post,mode=mode,reason=why,ratios=ratios)

if __name__=='__main__':
    record=replay()
    print(record['ratios'])
    dest=PUBLIC/'parallel/mixing-20261212/historical-cost-check.json'
    assert not dest.exists()
    write(dest,record)
