"""Frozen, forensic CPU replay on the failed S1 run. Never a formal update or a resume."""
import os,sys,inspect,time,pickle,json,hashlib,resource
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
root=Path(os.environ['NA_ROOT'])
kit=Path(os.environ.get('S1_KIT',root/'project'))
sys.path.insert(0,str(kit/'server96'))
from common import *
from history import events
import numpy as np
import jax,jax.numpy as jnp
assert jax.default_backend()=='cpu'
base=Path(os.environ['S1_EVIDENCE']).resolve()
assert base.is_relative_to(root/'s1-investigation')
source_ok()
old=root/'runs/S1-force_sensor-bn1cm4f2'
oldsrc=old/'code/NeuralActuator'
source_ok(oldsrc)
cfgfile=old/'original.yaml'
item=read(PUBLIC/'r0/jobs.json')['S1']
assert sha(cfgfile)==item['config_sha256']==sha(SRC/'configs/force_sensor.yaml')
assert sha(SRC/'train_actuator_diffsim.py')==sha(oldsrc/'train_actuator_diffsim.py')==item['source_sha256']
want={v['file']:v['sha256'] for v in tsv(PUBLIC/'parallel/expansion-20261212/S1-intermediate.tsv')}
ckfile=oldsrc/'outputs/force_sensor_params_last.pkl'
assert sha(ckfile)==want[ckfile.name]
ck=pickle.loads(ckfile.read_bytes())
data=events(oldsrc/'outputs/logs_force_sensor')
assert sorted(k for k,r in data.items() if 'Loss/Train_Total' in r)==list(range(2446))
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
for event in LegacyEventFileLoader(str(next((oldsrc/'outputs/logs_force_sensor').glob('run_*/events.out.tfevents.*')))).Load():
    for z in event.summary.value:
        if z.tag=='Metric/Train_HasForceRatio':data[event.step][z.tag]=z.simple_value
sys.path.insert(0,str(SRC))
import train_actuator_diffsim as tr
class Captured(Exception):pass
def init():
    def capture(*args,**kw):
        assert kw['desc']=='Training'
        v=inspect.currentframe().f_back.f_locals.copy()
        raise Captured(v)
    tr.tqdm=capture
    os.chdir(SRC)
    sys.argv=[str(SRC/'train_actuator_diffsim.py'),'--train_config','configs/force_sensor.yaml','--seed','0','--log_dir',str(base/'diagnostic-logs'),'--model_out',str(base/'unused.pkl')]
    prev=sys.stdout
    try:tr.main()
    except Captured as e:scope=e.args[0]
    else:raise RuntimeError('capture failed')
    finally:sys.stdout=prev
    assert jax.config.jax_enable_x64 and scope['batch_size']==32 and scope['seed']==0
    for a,b in zip(tr._NORM_STATS,[ck['feature_mean'],ck['feature_std']]):np.testing.assert_array_equal(np.asarray(a),b)
    return scope
def batches(s):
    cfg=s['train_config']
    assert cfg['curriculum_steps']==[128,256] and cfg['curriculum_epochs']==[2000,5000]
    keys=s['rng'];rng=s['np_rng'];r={};ratios=0
    assert len(s['train_boundaries'])==96 and len(s['val_boundaries'])==12 and s['vel_loss_weight']==0
    for name in ['gt_pos_jax','data_values_jax','gt_force_jax','force_valid_jax','cond_gt_jax','q_traj_jax','v_traj_jax',
                 'val_gt_pos_jax','val_data_values_jax','val_gt_force_jax','val_force_valid_jax','val_cond_gt_jax']:
        assert np.isfinite(np.asarray(s[name])).all(),name
    labels=np.asarray(s['gt_force_jax'])
    contact=np.r_[0,(np.linalg.norm(labels,axis=1)>.01).cumsum()]
    for epoch in range(2496):
        h=128 if epoch<2000 else 256
        ix,starts=tr.sample_valid_indices(s['train_boundaries'],8,h,32,rng=rng)
        keys,step=jax.random.split(keys)
        if epoch<=2445:
            f=float((contact[ix+h+1]-contact[ix+1]).sum())/(32*h)
            assert abs(data[epoch]['Metric/Train_HasForceRatio']-f)<1.e-6,(epoch,f,data[epoch].get('Metric/Train_HasForceRatio'))
            ratios+=1
        if epoch>=2200 or epoch<2:r[epoch]=(step,np.asarray(ix),np.asarray(starts),h)
        if epoch<=2445 and epoch%10==0:
            tr.sample_valid_indices(s['val_boundaries'],8,320,32,rng=rng)
            keys,_=jax.random.split(keys)
    print('verified sampler',ratios,'training force ratios',flush=True)
    return r
def args(s,r,ep):
    step,idx,start,h=r[ep]
    ix=idx[:,None]+np.arange(h)[None,:]
    arrays=[np.asarray(s[k])[ix+offset] for k,offset in [('gt_pos_jax',1),('data_values_jax',0),('gt_force_jax',1),('force_valid_jax',1),('cond_gt_jax',1)]]
    return (step,jnp.asarray(idx),jnp.asarray(start),*(jnp.asarray(a) for a in arrays),None)
def collect(tree):
    vals=jax.tree_util.tree_flatten_with_path(jax.device_get(tree))[0]
    out={};nan=inf=count=0;mx=0.
    for path,leaf in vals:
        k='/'.join(str(getattr(t,'key',getattr(t,'idx',t))) for t in path)
        a=np.asarray(leaf);n=int(np.isnan(a).sum());i=int(np.isinf(a).sum());nan+=n;inf+=i;count+=a.size
        if n+i:out[k]=[n,i,a.size]
        if np.any(np.isfinite(a)):mx=max(mx,float(np.max(np.abs(a[np.isfinite(a)]))))
    return dict(nan=nan,inf=inf,numel=count,max_abs_finite=mx,bad_leaves=out)
def finite(t):return not (t['nan'] or t['inf'])
def keys_for(key,b,h):
    return jax.vmap(lambda k:jax.random.split(k,h))(jax.random.split(key,b))
def grad_fn(s):
    loss_fn=s['loss_fn']
    def objective(params,key,*a):
        inputs=keys_for(key,*a[2].shape[:2])
        return loss_fn(params,True,inputs,*a)
    return jax.jit(jax.value_and_grad(objective,has_aux=True)),jax.jit(objective)
def trial(s,params,grads,iteration):
    st=s['state'].replace(params=params)
    opts=st.opt_state
    assert hasattr(opts,'notfinite_count')
    opts=opts._replace(notfinite_count=jnp.asarray(iteration,dtype=opts.notfinite_count.dtype))
    out=st.replace(opt_state=opts).apply_gradients(grads=grads)
    jax.block_until_ready(out)
    return out,dict(prior_rejections=iteration,new_count=int(out.opt_state.notfinite_count),last_finite=bool(out.opt_state.last_finite),
        params_finite=finite(collect(out.params)),changed=any(not np.array_equal(a,b) for a,b in zip(jax.tree.leaves(params),jax.tree.leaves(out.params))))
def replay(s,r,epochs):
    grad,loss=grad_fn(s)
    import mujoco,importlib.metadata
    print('observed versions',mujoco.__version__,importlib.metadata.version('mujoco-mjx'),jax.__version__,flush=True)
    records=[]
    for e in epochs:
        params=jax.device_put(s['state'].params if e==0 else ck['params'])
        t=time.monotonic();a=args(s,r,e)
        (v,aux),g=grad(params,*a);jax.block_until_ready((v,g))
        desc=collect(g)
        stats=dict(epoch=e,batch=32,steps=int(a[3].shape[1]),elapsed_s=time.monotonic()-t,
            cpu_loss=float(v) if np.isfinite(v) else None,
            original_gpu_loss=data.get(e,{}).get('Loss/Train_Total'),aux_finite=finite(collect(aux)),
            grad_nan=desc['nan'],grad_inf=desc['inf'],bad_leaves=len(desc['bad_leaves']),
            grad_max_finite=desc['max_abs_finite'],rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if e==2445:
            tests=[]
            for n in (0,199,200):
                new,item=trial(s,params,g,n)
                y,_=loss(new.params,*args(s,r,2446));jax.block_until_ready(y)
                item.update(next_finite=bool(np.isfinite(y)),next_loss=float(y) if np.isfinite(y) else None)
                tests.append(item);print('counter',item,flush=True)
            write(base/'counter-mechanism.json',tests)
        print('gradient',stats,flush=True)
        records.append(stats);write(base/'gradients.json',records)
        write(base/('gradient-'+str(e)+'.json'),desc)
if __name__=='__main__':
    targets=list(map(int,sys.argv[1:])) or [2445,2446,2444,2401,2245,2244]
    import importlib.metadata
    s=init();r=batches(s)
    versions={pkg:importlib.metadata.version(pkg) for pkg in ['jax','jaxlib','mujoco','mujoco-mjx','optax','flax','numpy']}
    assert versions['mujoco']==versions['mujoco-mjx']==tr.mujoco.__version__
    write(base/'identity.json',dict(at=now(),versions=versions,backend=jax.default_backend(),x64=True,config_sha256=sha(cfgfile),raw_payload_sha256=sha(ckfile),
        seed=0,upstream=REV,ratios_verified=2446,steps='train 128 then 256, validation 320 every 10 through 2440',
        purpose='Epoch zero uses fresh seed-0 initialization. All other probes use frozen raw 2400 weights. CPU diagnostics only. Optimizer history unknown.'))
    replay(s,r,targets)
