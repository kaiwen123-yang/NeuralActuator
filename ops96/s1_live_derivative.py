"""CPU audit of one real S1 restart snapshot. Never invoke an optimizer or interact with a trainer."""
import importlib.metadata as md
import re
import s1_cpu as tools
from s1_cpu import (ROOT,STATE,SRC,REV,PUBLIC,base,item,read,write,sha,now,source_ok,
                    init,events,pickle,np,jax,jnp,collect,finite,args,grad_fn,tr,time)

def position(p):
    x=np.asarray(p['params']['LearnablePositionalEncoding_0']['pos_embedding'])[9:,:]
    assert x.shape==(7,192) and x.dtype==np.float64
    return x

def main(epoch=700,expected_hash="a400e7affbc86f2ba97d0e3d1c62c63129fb76d5c96424b902a1e02d2392b61e"):
    assert epoch in (700,4700)
    sample=epoch+1
    m=read(STATE/'jobs/S1.json')
    assert m['run_id']=='S1-force_sensor-18xg3hei' and m['restart_of']==tools.old.name
    run=ROOT/'runs'/m['run_id'];src=run/'code/NeuralActuator'
    source_ok(src)
    assert sha(src/'train_actuator_diffsim.py')==item['source_sha256'] and m['upstream_commit']==REV
    assert sha(run/'original.yaml')==m['config_sha256']==item['config_sha256']
    assert m['dataset_sha256']==item['dataset_sha256'] and m['seed']==0 and m['batch']==32
    assert m['mjx']==md.version('mujoco-mjx')==tr.mujoco.__version__=='3.10.0'
    ckfile=base/'last.pkl'
    assert sha(ckfile)==expected_hash
    text=(base/'train-console.log').read_text(errors='replace')
    assert re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',text)[-1]==str(epoch)
    ck=pickle.loads(ckfile.read_bytes())
    s=init()
    assert s['train_config']['history_length']==8 and hasattr(s['state'].opt_state,'notfinite_count')
    assert finite(collect(ck['params'])) and finite(collect(ck['ema_params']))
    for a,b in zip(tr._NORM_STATS,[ck['feature_mean'],ck['feature_std']]):
        np.testing.assert_array_equal(np.asarray(a),b)
    # Raw and EMA estimates are indirect, not recorded training gradient flags.
    initial=position(s['state'].params)
    np.save(base/'init.npy',initial)
    def infer(checkpoint,n):
        cfg=item['settings'];raw=position(checkpoint['params']);ema=position(checkpoint['ema_params'])
        lr=np.asarray(jax.vmap(s['lr_or_schedule'])(jnp.arange(n+1,dtype=jnp.int32)),dtype=np.float64)
        scales=np.r_[1.,np.cumprod(1.-float(cfg['weight_decay'])*lr)]
        ratio=float((raw*initial).sum()/(initial*initial).sum())
        residual=abs(scales-ratio);accepted=int(np.argmin(residual))
        assert accepted<=n and residual[accepted]<.01*np.partition(residual,1)[1] and np.max(abs(raw-ratio*initial))<1e-11
        beta=cfg['ema_decay'];prior=initial
        for step in range(1,n+1):prior=beta*prior+(1.-beta)*initial*scales[step]
        err=float(np.max(abs(prior-ema)))
        return dict(attempts=n,estimated_updates=accepted,estimated_skips=n-accepted,
            residual=float(residual[accepted]),ema_max_abs_error_if_no_skips=err,ema_agrees_with_all_updates=err<1e-11)
    results=dict(at=now(),run_id=m['run_id'],backend=jax.default_backend(),epoch=epoch,seed=0,
        diagnostic_only=True,optimizer_steps_run_by_audit=0,solver=tr.mujoco.__version__,x64=jax.config.jax_enable_x64,
        sha256=sha(ckfile),source=REV,config_sha256=m['config_sha256'],dataset_sha256=m['dataset_sha256'],
        count=infer(ck,sample),nan_warnings=text.count('[WARN] NaN loss'),finite_raw_and_ema=True)
    write(base/'counts.json',results)
    print('counts',results['count'],flush=True)
    # Take the actual RNG stream at the entrance to the training loop.
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
    log=src/'outputs/logs_force_sensor'
    history=events(log)
    ratios={}
    for event in LegacyEventFileLoader(str(next(log.glob('run_*/events.out.tfevents.*')))).Load():
        for z in event.summary.value:
            if z.tag=='Metric/Train_HasForceRatio':ratios[event.step]=z.simple_value
    key=s['rng'];rng=s['np_rng']
    contact=np.r_[0,(np.linalg.norm(np.asarray(s['gt_force_jax']),axis=1)>.01).cumsum()]
    cases={}
    for e in range(sample+1):
        h=128 if e<2000 else 256
        idx,start=tr.sample_valid_indices(s['train_boundaries'],8,h,32,rng=rng)
        key,step=jax.random.split(key)
        f=float((contact[idx+h+1]-contact[idx+1]).sum())/(32*h)
        assert abs(ratios[e]-f)<1.e-6
        if e==sample:
            cases[e]=(step,np.asarray(idx),np.asarray(start),h)
        if e%10==0:
            tr.sample_valid_indices(s['val_boundaries'],8,320,32,rng=rng)
            key,_=jax.random.split(key)
    grad,_=grad_fn(s)
    start=time.monotonic()
    (v,aux),g=grad(jax.device_put(ck['params']),*args(s,cases,sample))
    jax.block_until_ready((v,g));desc=collect(g)
    results.update(at=now(),sampled_epoch=sample,training_ratios_matched=sample+1,batch=32,horizon=h,
        gpu_logged_loss=history[sample]['Loss/Train_Total'],cpu_loss=float(v),aux_finite=finite(collect(aux)),
        derivative=desc,gradient_elapsed_s=time.monotonic()-start)
    write(base/'live.json',results)
    print('finished',results['cpu_loss'],results['gpu_logged_loss'],desc['nan'],desc['inf'],flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['mix14']:
        main(4700,'6261d548231dcfc870d46509af8344633a75d59d3ac60fcebf9e61bc8ff39207')
    else:
        assert not sys.argv[1:]
        main()
