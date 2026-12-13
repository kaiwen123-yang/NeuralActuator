"""Read only paired last checkpoints. Back out cumulative AdamW updates and check EMA when possible."""
from common import *
from s1_policy import SIX
import os,math,re,numpy as np,pickle,psutil
from queue96 import check_arrays
from w1_lanes import PIDS
base=Path(os.environ['S1_EVIDENCE'])
archive=ROOT/'gradient-audit-20261212'
cfgs=read(PUBLIC/'r0/jobs.json')
def pos(p):
    x=np.asarray(p['params']['LearnablePositionalEncoding_0']['pos_embedding'])[9:,:]
    assert x.shape==(7,192) and x.dtype==np.float64
    return x

def check(c):
    m=read(STATE/'jobs'/(c+'.json'));job=m['job'];spec=cfgs[c];cfg=spec['settings']
    assert m['status']=='training' and Path(psutil.Process(PIDS[c]).cwd())==ROOT/m['training_path']
    assert m['seed']==spec['seed'] and sha(ROOT/'runs'/m['run_id']/'original.yaml')==spec['config_sha256']==m['config_sha256']
    assert m['dataset_sha256']==spec['dataset_sha256'] and m['upstream_commit']==REV
    assert cfg['lr_schedule']=='cosine' and cfg['history_length']==8
    if c=='S1':
        proof=read(base/'live.json')
        assert proof['run_id']==m['run_id'] and proof['count']['estimated_skips']==0 and proof['count']['ema_agrees_with_all_updates']
        init=np.load(base/'init.npy',allow_pickle=False)
        reference=proof['epoch'];skips=0
    else:
        prev=read(archive/'counts'/c/'decay.json')
        assert m['seed']==prev['seed'] and prev['config_sha256']==m['config_sha256']
        old=archive/'frozen1'/c/'last.pkl'
        assert sha(old)==prev['hashes']['last'] and prev['results'][0]['reliable']
        init=pos(pickle.loads(old.read_bytes())['params'])/prev['results'][0]['ratio']
        if m['run_id']!=prev['run_id']:
            assert c in ('P1','U1') and m['restart_of']==prev['run_id']==SIX[c]
            reference=-1;skips=0
        else:
            assert prev['run_id']==m['run_id']
            reference=prev['epoch'];skips=prev['results'][0]['estimated_skips']
    out=ROOT/m['output_path'];log=ROOT/'runs'/m['run_id']/'console.log'
    def epoch():
        text=log.read_text(errors='replace')
        return int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',text)[-1]),text.count('[WARN] NaN loss')
    e,nan=epoch();last=out/(job+'_params_last.pkl');twin,=(out/('logs_'+job)).glob('run_*/last_params.pkl')
    data=last.read_bytes();h=hashlib.sha256(data).hexdigest()
    assert sha(last)==sha(twin)==h and epoch()[0]==e and e>=reference
    dest=base/(c+'-'+str(e)+'-'+h[:10]+'.pkl')
    if not dest.exists():dest.write_bytes(data)
    assert sha(dest)==h
    params=pickle.loads(data);assert check_arrays(params['params'])==check_arrays(params['ema_params'])
    raw=pos(params['params']);ema=pos(params['ema_params'])
    w=cfg['lr_warmup_epochs'];d=cfg.get('lr_decay_epochs',cfg['epochs']);lr=float(cfg['lr'])
    def schedule(i):return lr*((.01+.99*i/w) if i<w else (.1+.45*(1.+math.cos(math.pi*min((i-w)/(d-w),1.)))))
    n=e+1
    scales=np.r_[1.,np.cumprod([1.-cfg['weight_decay']*schedule(i) for i in range(n+1)])]
    ratio=float((raw*init).sum()/(init*init).sum());error=abs(scales-ratio);count=int(np.argmin(error))
    residual=float(error[count]);dev=float(np.abs(raw-init*ratio).max())
    assert 0<count<=n and residual<.01*np.partition(error,1)[1] and dev<1.e-11
    beta=cfg['ema_decay']
    def bound(early):
        x=1.
        for i in range(1,n+1):
            j=min(i,count) if early else max(0,i-(n-count))
            x=beta*x+(1-beta)*scales[j]
        return float(x)
    measured=float((ema*init).sum()/(init*init).sum())
    lo,hi=bound(True),bound(False)
    assert lo-1.e-11<=measured<=hi+1.e-11
    assert n-count>=skips
    row=dict(code=c,run_id=m['run_id'],epoch=e,attempts=n,estimated_updates=count,estimated_skips=n-count,
        same_run_reference_epoch=reference,estimated_skips_since_reference=n-count-skips,
        raw_ratio_residual=residual,raw_max_abs_residual=dev,ema_consistent=True,
        ema_ratio=measured,ema_lower=lo,ema_upper=hi,latest_sha256=h,finite_raw_and_ema=True,loss_nan_warnings=nan)
    print(c,e,count,n-count,n-count-skips,nan,flush=True)
    return row

if __name__=='__main__':
    assert os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.flags.optimize==0
    source_ok()
    write(base/'paired.json',dict(at=now(),diagnostic_only=True,method='Indirect AdamW decay fit and EMA bounds, no optimizer states restored',checks=[check(c) for c in ('S1','P1','U1','F1','F2','U2')]))
