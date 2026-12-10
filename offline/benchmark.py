"""Measure only the official transformer forward pass, plus the released force-only step."""
from pathlib import Path
import os, sys, time
import numpy as np
import yaml, jax, jax.numpy as jnp
from inventory import KIT,save,tab
from metrics import digest,WEIGHTS
run=Path(sys.argv[1]).resolve(); src=run/'upstream/NeuralActuator'
out=Path(sys.argv[2]).resolve(); out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(src))
import evaluate_actuator as ev
from infer_actuator import _build_force_only
assert jax.default_backend()=='gpu'
cfg=yaml.safe_load((src/'configs/weight_all.yaml').read_text())
ckpt=src/'checkpoints'/WEIGHTS['weight_all']
assert f'{digest(ckpt)}  {ckpt.name}' in (KIT/'weights.sha256').read_text().splitlines()
model,p,h,f,norm=ev.load_model(ckpt,cfg)
p=jax.device_put(p)
x=ev.load_csv_data(src/cfg['test_datasets']['pick_place_500g'])
raw=np.stack([ev.build_features(x['goal_positions'][i],x['positions'][i],1000*x['aperture'][i],
             x['currents'][i],x['velocities'][i],x['volts'][i],x['temps'][i],x['goal_aperture'][i])
             for i in range(x['n_samples']-1)]).astype('float32')
features=np.clip((raw-norm[0])/norm[1],-10,10).astype('float32')
@jax.jit
def forward(params,hist,curr):
    return model.apply(params,hist,curr,None,ts=cfg['data_dt'],training=False)
leaves=jax.tree_util.tree_leaves(p)
res=dict(model='omx_weight_all_ema.pkl',sha256=digest(ckpt),parameters=sum(a.size for a in leaves),
         param_MiB=sum(a.nbytes for a in leaves)/2**20,device=jax.devices()[0].device_kind,
         jax=jax.__version__,warmup=30,repeats=1000,history=h,features=f,results=[])
samples=[]
def test(label,fn,args,batch):
    jax.block_until_ready(args)
    t=time.perf_counter_ns(); first=jax.block_until_ready(fn(*args)); cold=(time.perf_counter_ns()-t)/1e6
    assert all(np.isfinite(np.array(v)).all() for v in jax.tree_util.tree_leaves(first))
    for _ in range(res['warmup']):jax.block_until_ready(fn(*args))
    dt=[]
    for _ in range(res['repeats']):
        start=time.perf_counter_ns()
        jax.block_until_ready(fn(*args))
        dt.append((time.perf_counter_ns()-start)/1e6)
    t=time.perf_counter_ns()
    for _ in range(res['repeats']): last=fn(*args)
    jax.block_until_ready(last)
    elapsed=(time.perf_counter_ns()-t)/1e9
    summary=dict(scope=label,batch=batch,cold_ms=cold,mean_ms=float(np.mean(dt)),p50_ms=float(np.median(dt)),
                 p95_ms=float(np.percentile(dt,95)),p99_ms=float(np.percentile(dt,99)),max_ms=float(max(dt)),
                 sync_samples_s=1000*batch/float(np.mean(dt)),queued_samples_s=batch*len(dt)/elapsed)
    try:
        analysis=fn.lower(*args).cost_analysis()
        summary['jax_lowered_flops']=float(analysis['flops'])
    except (KeyError,TypeError,AttributeError): pass
    res['results'].append(summary)
    samples.extend(dict(scope=label,batch=batch,i=i,ms=v) for i,v in enumerate(dt))
for n in (1,32):
    hist=jnp.array(np.stack([features[i-h:i].flatten() for i in range(400,400+n)]))
    curr=jnp.array(features[400:400+n])
    test('model',forward,(p,hist,curr),n)
_,step=_build_force_only(model,cfg,norm,'omx')
test('force_only_step',step,((jnp.array(features[400-h:400]),p),jnp.array(raw[400])),1)
res['memory']={k:int(v) for k,v in (jax.devices()[0].memory_stats() or {}).items() if isinstance(v,int)}
save(out/'latency.json',res);tab(out/'timings.tsv',samples)
print(res)
