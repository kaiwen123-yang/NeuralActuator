"""Use a matched old-seed initialization as a reference, never reuse its training counters."""
from common import *
from history import events
from s1_policy import SIX
import math,numpy as np,re,pickle
b=ROOT/'gradient-audit-20261212'
case=sys.argv[1]
assert case in ('evening-new','evening-more')
session=b/case
def pos(tree):
    z=np.asarray(tree['params']['LearnablePositionalEncoding_0']['pos_embedding'])[9:,:]
    assert z.shape==(7,192) and z.dtype==np.float64
    return z
def finite(v):
    if hasattr(v,'items'):return all(finite(x) for x in v.values())
    if isinstance(v,(tuple,list)):return all(finite(x) for x in v)
    return bool(np.isfinite(np.asarray(v)).all())
def inspect_attempt(code):
    x=read(session/code/'identity.json');m=read(STATE/'jobs'/(code+'.json'))
    assert m['run_id']==x['run_id'] and m['restart_of']==x['restart_of']==SIX[code]
    old=read(b/'counts'/code/'decay.json')
    assert x['seed']==old['seed'] and x['config_sha256']==old['config_sha256']==m['config_sha256']
    origin=b/'frozen1'/code/'last.pkl'
    assert sha(origin)==old['hashes']['last']
    initial=pos(pickle.loads(origin.read_bytes())['params'])/old['results'][0]['ratio']
    cfg=read(PUBLIC/'r0/jobs.json')[code]['settings']
    ds=events(ROOT/m['output_path']/('logs_'+m['job']))
    view={k:v for k,v in ds.items() if 'time' in v and v['time']<=datetime.fromisoformat(x['at']).timestamp()+.99}
    warm=cfg['lr_warmup_epochs'];assert max(view)<warm
    t=np.arange(max(view)+5)
    scales=np.r_[1.,np.cumprod(1.-cfg['weight_decay']*float(cfg['lr'])*(.01+.99*t/warm))]
    beta=cfg['ema_decay']
    refs=[]
    for role,h in x['hashes'].items():
        p=session/code/(role+'.pkl')
        assert sha(p)==h
        ck=pickle.loads(p.read_bytes())
        assert finite(ck)
        raw=pos(ck['params']);ema=pos(ck['ema_params'])
        denom=(initial*initial).sum()
        ratio=float((raw*initial).sum()/denom)
        dist=abs(scales-ratio);count=int(np.argmin(dist))
        assert dist[count]<.01*np.partition(dist,1)[1] and np.abs(raw-ratio*initial).max()<1.e-11
        if role=='last':e=x['epoch']
        else:
            key={'best_train':'Loss/Train_Total','best_val':'Loss/Val_Total','best_test':'Test/Max_deg'}[role]
            e=min((i for i,v in view.items() if key in v),key=lambda i:view[i][key])
        y=initial
        for j in range(1,e+2):y=beta*y+(1-beta)*initial*scales[j]
        error=float(np.abs(y-ema).max())
        row=dict(code=code,role=role,epoch=e,estimated_updates=count,gap=e+1-count,residual=float(dist[count]),ema_max_abs_error_if_no_skips=error,
            matches_every_update=bool(e+1==count and error<1e-11),sha256=h,raw_ema_finite=True)
        refs.append(row)
    return refs
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.flags.optimize==0
    report=[r for c in ('P1','U1') for r in inspect_attempt(c)]
    write(session/'counts.json',report)
    for r in report:print(r['code'],r['role'],r['epoch'],r['estimated_updates'],r['gap'],r['ema_max_abs_error_if_no_skips'])
