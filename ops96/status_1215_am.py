"""D54 checkpoint audit. Run in CPU isolation on the existing December 15 cohort, JSON to stdout."""
from common import *
import os,sys,math,re,pickle,hashlib,numpy as np,json
from queue96 import check_arrays
from w1_lanes import rt
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and not sys.flags.optimize
fb=read(PUBLIC/'parallel/mixing-20261212/feedback.json')
budget=rt.observe_plan({'P1','P2','U1'})
cfgs=read(PUBLIC/'r0/jobs.json')
def pos(tree):
 x=np.asarray(tree['params']['LearnablePositionalEncoding_0']['pos_embedding'])[9:,:]
 assert x.dtype==np.float64 and x.shape==(7,192)
 return x
def one(c):
 m=read(STATE/'jobs'/(c+'.json'));cfg=cfgs[c]['settings'];r=ROOT/'runs'/m['run_id']
 assert m['status']=='training' and fb['tracks'][c]['run']==m['run_id'] and m['config_sha256']==cfgs[c]['config_sha256']==sha(r/'original.yaml')
 assert cfg['history_length']==8 and cfg['lr_schedule']=='cosine'
 folder=ROOT/m['output_path'];logs,=(folder/('logs_'+m['job'])).glob('run_*')
 log=(r/'console.log').read_text(errors='replace')
 e=int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',log)[-1])
 hashes={}
 for key in ['best_test','last']:
    f=folder/(m['job']+'_params_'+key+'.pkl')
    raw=f.read_bytes();h=hashlib.sha256(raw).hexdigest()
    assert sha(f)==sha(logs/(key+'_params.pkl'))==h
    hashes[key]=h
    obj=pickle.loads(raw)
    assert check_arrays(obj['params'])==check_arrays(obj['ema_params'])
 if cfg.get('resume_from'):
    parent=ROOT/m['training_path']/cfg['resume_from']
    assert sha(parent)==m['parent_checkpoint_sha256']
    initial=pickle.loads(parent.read_bytes())
    for key in ('feature_mean','feature_std'):
        if key in initial:np.testing.assert_array_equal(initial[key],obj[key])
    init=pos(initial['params'])
 elif c=='S1':
    folder,=(ROOT/'s1-investigation').glob('live310-*')
    assert read(folder/'live.json')['run_id']==m['run_id']
    init=np.load(folder/'init.npy',allow_pickle=False)
 else:
    assert c=='U2'
    folder=ROOT/'gradient-audit-20261212'
    rec=read(folder/'counts/U2/decay.json');old=folder/'frozen1/U2/last.pkl'
    assert rec['run_id']==m['run_id'] and rec['results'][0]['reliable'] and sha(old)==rec['hashes']['last']
    init=pos(pickle.loads(old.read_bytes())['params'])/rec['results'][0]['ratio']
 w=cfg['lr_warmup_epochs'];d=cfg.get('lr_decay_epochs',cfg['epochs']);lr=float(cfg['lr']);n=e+1
 def rate(i):return lr*((.01+.99*i/w) if i<w else (.1+.45*(1.+math.cos(math.pi*min((i-w)/(d-w),1.)))))
 scales=np.r_[1.,np.cumprod([1.-cfg['weight_decay']*rate(i) for i in range(n+1)])]
 raw=pos(obj['params']);ema=pos(obj['ema_params'])
 ratio=float((raw*init).sum()/(init*init).sum());err=abs(scales-ratio);count=int(np.argmin(err));beta=cfg['ema_decay']
 def bound(early):
    x=1.
    for i in range(1,n+1):
        j=min(i,count) if early else max(0,i-(n-count))
        x=beta*x+(1-beta)*scales[j]
    return float(x)
 measured=float((ema*init).sum()/(init*init).sum())
 good=bool(0<count<=n and err[count]<.01*np.partition(err,1)[1] and float(np.abs(raw-init*ratio).max())<1.e-11 and bound(True)-1.e-11<=measured<=bound(False)+1.e-11)
 return dict(job=c,run_id=m['run_id'],epoch=e,attempts=n,hashes=hashes,finite_raw_ema=True,mirrors=True,logged_nan=log.count('[WARN] NaN loss'),estimated_missing_updates=(n-count if good else None),fit_valid=good,residual=float(err[count]),EMA_ratio=measured,lower=bound(True),upper=bound(False))
p=PUBLIC/'parallel/fu-20261214/payload-copies.jsonl'
seq=[json.loads(l) for l in p.read_text().splitlines()]
assert all(r['epoch']==i*100 and sha(ROOT/'fu14/periodic'/r['run_id']/(str(i*100)+'.pkl'))==r['sha256'] for i,r in enumerate(seq,1))
checks=[one(c) for c in ('W2','W4','S1','P3','U2')]
print(json.dumps(dict(at=now(),platform='D54',method='Indirect AdamW decay estimate checked against EMA bounds. No direct per-step gradients.',cpu_only=True,training_writes=False,feedback_time=fb['at'],tracks=fb['tracks'],budget=budget,verified_W2_copies=len(seq),checks=checks)))
