"""Compare a later last checkpoint with the archived read-only diagnostic sample."""
import math,numpy as np,pickle,re
from common import *
from s1_policy import SIX
base=ROOT/'gradient-audit-20261212'
def pos(obj):return np.asarray(obj['params']['LearnablePositionalEncoding_0']['pos_embedding'])[9:,:]
def delta(c):
    origin=read(base/'counts'/c/'decay.json')
    m=read(STATE/'jobs'/(c+'.json'));assert m['run_id']==origin['run_id']==SIX[c]
    job=m['job'];cfg=read(PUBLIC/'r0/jobs.json')[c]['settings']
    old=base/'frozen1'/c/'last.pkl'
    assert sha(old)==origin['hashes']['last']
    start=origin['epoch']
    log=ROOT/'runs'/SIX[c]/'console.log'
    def last():
        text=log.read_text(errors='replace')
        return int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',text)[-1]),text.count('[WARN] NaN loss')
    end,warn=last()
    f=ROOT/m['output_path']/(job+'_params_last.pkl')
    data=f.read_bytes()
    digest=hashlib.sha256(data).hexdigest()
    assert sha(f)==digest==sha(next((f.parent/('logs_'+job)).glob('run_*/last_params.pkl'))) and last()[0]==end
    prior=pickle.loads(old.read_bytes())
    ck=pickle.loads(data)
    if end==start:assert digest==sha(old)
    else:
        p=base/'later'/c;p.mkdir(exist_ok=True,parents=True)
        if not (p/digest).exists():(p/digest).write_bytes(data)
    assert end>=start
    p0=pos(prior['params']);p1=pos(ck['params']);beta=cfg['ema_decay']
    ratio=float((p0*p1).sum()/(p0*p0).sum())
    count=origin['results'][0]['estimated_updates']
    wd=cfg['weight_decay'];w=cfg['lr_warmup_epochs'];d=cfg.get('lr_decay_epochs',cfg['epochs'])
    lr=float(cfg['lr'])
    def schedule(i):return lr*((.01+.99*i/w) if i<w else (.1+.45*(1.+math.cos(math.pi*min((i-w)/(d-w),1.)))))
    n=end-start;scales=np.r_[1.,np.cumprod([1.-wd*schedule(i) for i in range(count,count+n+1)])]
    k=int(np.argmin(abs(ratio-scales)))
    error=float(abs(ratio-scales[k]))
    assert k<=n and error<1e-11
    if k==n:
        ema=pos(prior['ema_params'])
        for i in range(1,n+1):ema=beta*ema+(1-beta)*p0*scales[i]
        deviation=float(np.abs(ema-pos(ck['ema_params'])).max())
        assert deviation<1.e-11
    else:deviation=None
    return dict(code=c,at=now(),from_epoch=start,to_epoch=end,latest_sha256=digest,attempts=end+1,estimated_updates=count+k,
        estimated_skips=end+1-count-k,additional_skips=n-k,loss_nan_warnings=warn,ratio_residual=error,ema_max_abs_if_all_accepted=deviation)
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    rows=[delta(c) for c in SIX]
    print([(r['code'],r['to_epoch'],r['estimated_updates'],r['additional_skips']) for r in rows])
    write(base/'delta.json',rows)
