"""Compare multi-cycle wall time from the four continuing runs and P3. Actual cycles, no extrapolation to completion."""
from common import *
from statistics import mean
DIR=PUBLIC/'parallel/o1-20261215'
intervals={
    'five':{'W2':(3200,3800),'S1':(7800,8300),'U2':(18600,19100),'W4':(4200,4800),'P3':(4300,4900)},
    'four':{'W2':(3900,4400),'S1':(8400,8800),'U2':(19200,19600),'W4':(5000,5300)}
}
def run():
    items=read(PUBLIC/'r0/jobs.json')
    result={};table=[]
    for phase,jobs in intervals.items():
        for c,(i,j) in jobs.items():
            a=PUBLIC/'r2'/c;cfg=items[c]['settings']
            m=read(a/'manifest.json');data={int(x['epoch']):x for x in tsv(a/'milestones.tsv')}
            ds=tsv(a/'tests.tsv')
            h=int(data[i]['window'])
            assert {int(data[k]['window']) for k in range(i,j+1,cfg['eval_interval'])}=={h}
            assert sorted(int(x['epoch']) for x in ds if i<=int(x['epoch'])<j)==list(range(i,j,cfg['eval_interval']))
            ta,tb=[float(data[e]['time']) for e in [i,j]];seconds=tb-ta
            if phase=='four':assert ta>datetime.fromisoformat('2026-12-15T14:45:52+08:00').timestamp() and tb<datetime.fromisoformat('2026-12-15T17:27:13+08:00').timestamp()
            if phase=='five':assert tb<datetime.fromisoformat('2026-12-15T14:42:09+08:00').timestamp()
            rate=(j-i)*3600/seconds
            work=h*cfg['batch_size']*cfg['sim_step_size']
            stamp=lambda v:datetime.fromtimestamp(v,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
            table.append(dict(phase=phase,code=c,run=m['run_id'],start=i,end=j,begin_cst=stamp(ta),end_cst=stamp(tb),
                horizon=h,intervals=j-i,tests=(j-i)//cfg['eval_interval'],seconds=seconds,events_h=rate,
                substeps_h=rate*work,substeps_per_event=work))
        result[phase]=sum(x['substeps_h'] for x in table if x['phase']==phase)
    for c in ['W2','U2','S1','W4']:
        a,b=[x for x in table if x['code']==c]
        assert a['run']==b['run']
        result[c]=dict(old=a['events_h'],new=b['events_h'],rate_ratio=b['events_h']/a['events_h'],same_horizon=a['horizon']==b['horizon'])
    result.update(at=now(),mixed_ratio=result['four']/result['five'],caveat='P3 finished and W4 changed horizon. In each run, elapsed times include actual validation and periodic evaluations. Proxy for total work, not a controlled benchmark.')
    print(result)
    tab(DIR/'cycles.tsv',table);write(DIR/'speed.json',result)
if __name__=='__main__':run()
