"""Check raw best-test -> last update estimates against a separately propagated EMA."""
from common import *
from history import events
from s1_policy import SIX
import math,numpy as np
base=ROOT/'gradient-audit-20261212'
def interval(code):
    d=read(base/'counts'/code/'decay.json')
    assert d['run_id']==SIX[code]
    cfg=read(PUBLIC/'r0/jobs.json')[code]['settings']
    source=ROOT/'runs'/d['run_id']/'code/NeuralActuator/outputs'/('logs_'+d['job'])
    history=events(source)
    end=d['epoch']
    train=[k for k,row in history.items() if k<=end and 'Loss/Train_Total' in row]
    assert sorted(train)==list(range(end+1))
    finite=all(math.isfinite(history[k]['Loss/Train_Total']) for k in train)
    tests=[k for k,row in history.items() if k<=end and 'Test/Max_deg' in row]
    assert end in tests and cfg.get('save_best_by','mae')!='condition_accuracy'
    best=min(tests,key=lambda k:history[k]['Test/Max_deg'])
    results={r['role']:r for r in d['results']}
    a=results['best_test'];b=results['last']
    n0=a['estimated_updates'];n1=b['estimated_updates']
    attempted=end-best;accepted=n1-n0;difference=attempted-accepted
    assert 0<=accepted<=attempted
    warm=cfg['lr_warmup_epochs'];end_lr=cfg.get('lr_decay_epochs',cfg['epochs']);lr=float(cfg['lr'])
    def schedule(i):
        if i<warm:return lr*(.01+.99*i/warm)
        return lr*(.1+.45*(1+math.cos(math.pi*min(1,(i-warm)/(end_lr-warm)))))
    decay=np.array([1.-cfg['weight_decay']*schedule(i) for i in range(n0,n1)])
    scales=a['ratio']*np.r_[1.,np.cumprod(decay)]
    detail={}
    beta=cfg['ema_decay']
    def ema_at(k):
        x=a['ema_ratio']
        for i in range(1,attempted+1):
            j=i if i<k else max(0,i-difference)
            j=min(j,accepted)
            x=beta*x+(1.-beta)*scales[j]
        return x
    hi=ema_at(1);lo=ema_at(attempted+1)
    if difference==1:
        errors=np.array([abs(ema_at(k)-b['ema_ratio']) for k in range(1,attempted+1)])
        detail=dict(single_skip_fit_epoch=best+int(np.argmin(errors))+1,fit_residual=float(errors.min()),
                    second_residual=float(np.partition(errors,1)[1]))
    result=dict(code=code,run_id=d['run_id'],guard=d['optimizer_guard_logged'],all_finite_train=finite,
            loss_nan_warnings=d['loss_nan_warnings'],best_test_epoch=best,last_saved_epoch=end,attempts=end+1,
            estimated_accepted=n1,estimated_skipped=end+1-n1,skip_pct=round(100*(end+1-n1)/(end+1),4),
            interval_length=attempted,estimated_interval_accepted=accepted,estimated_interval_skipped=difference,
            raw_residual=abs(scales[-1]-b['ratio']),ema_residual_outside_bounds=max(0.,lo-b['ema_ratio'],b['ema_ratio']-hi),
            ema_lower=lo,ema_upper=hi,measured_ema_ratio=b['ema_ratio'],**detail)
    print(result,flush=True)
    write(base/'intervals'/(code+'.json'),result)
    return result
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    for c in SIX:interval(c)
