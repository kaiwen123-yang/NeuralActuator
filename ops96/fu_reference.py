"""Replay the same actual batch under best_test and last, using the unmodified loss and sampler."""
from fu_snapshot import *
from history import events,window
import time,inspect,os,math,jax,jax.numpy as jnp,optax
sys.path.insert(0,str(SRC))
import train_actuator_diffsim as tr
class Capture(Exception):pass
def abort(*a,**kw):
    assert kw['desc']=='Training'
    raise Capture(inspect.currentframe().f_back.f_locals.copy())
def main(code):
    checkcpu();d,v=frozen(code);job=v['job']
    assert tr.mujoco.__version__==v['solver'] and jax.default_backend()=='cpu'
    loc=Path(tempfile.mkdtemp(dir=BASE14,prefix='batch-'+code+'-'))
    src=ROOT/'runs'/v['run_id']/'code/NeuralActuator'
    assert sha(d/'original.yaml')==sha(SRC/'configs'/(job+'.yaml'))
    assert sha(src/'train_actuator_diffsim.py')==sha(tr.__file__)
    os.chdir(SRC)
    tr.tqdm=abort
    sys.argv=[tr.__file__,'--train_config','configs/'+job+'.yaml','--seed','0','--log_dir',str(loc/'logs'),'--model_out',str(loc/'unused.pkl')]
    prev=sys.stdout
    try:tr.main()
    except Capture as cap:s=cap.args[0]
    else:raise AssertionError('wrong boundary')
    finally:sys.stdout=prev
    cfg=s['train_config']
    assert s['batch_size']==16 and not s['vel_loss_weight'] and s['seed']==0 and jax.config.jax_enable_x64
    target=v['last_epoch']+1
    ds=events(src/('outputs/logs_'+job))
    assert all(i in ds and math.isfinite(ds[i]['Loss/Train_Total']) for i in range(target+1))
    key=s['rng'];rng=s['np_rng']
    for i in range(target+1):
        h=window(cfg,i)
        ix,starts=tr.sample_valid_indices(s['train_boundaries'],8,h,16,rng=rng)
        key,sub=jax.random.split(key)
        if i==target:break
        if i%cfg['val_interval']==0:
            tr.sample_valid_indices(s['val_boundaries'],8,cfg['rollout_steps'],16,rng=rng)
            key,_=jax.random.split(key)
    indexes=ix[:,None]+np.arange(h)[None,:]
    data=[jnp.asarray(np.asarray(s[k])[indexes+delta]) for k,delta in [('gt_pos_jax',1),('data_values_jax',0),('gt_force_jax',1),('force_valid_jax',1),('cond_gt_jax',1)]]
    args=(sub,jnp.asarray(ix),jnp.asarray(starts),*data,None)
    def loss(p,k,*x):
        keys=jax.vmap(lambda z:jax.random.split(z,h))(jax.random.split(k,16))
        return s['loss_fn'](p,True,keys,*x)
    run=jax.jit(jax.value_and_grad(loss,has_aux=True))
    stats=[]
    for tag in ('last',):
        ck=d/(tag+'.pkl');assert sha(ck)==v['hashes'][tag]['sha256']
        params=pickle.loads(ck.read_bytes())
        for a,b in zip(tr._NORM_STATS,[params['feature_mean'],params['feature_std']]):np.testing.assert_array_equal(np.asarray(a),b)
        t=time.monotonic()
        (value,aux),grad=run(jax.device_put(params['params']),*args);jax.block_until_ready((value,aux,grad))
        leaves=[np.asarray(a) for a in jax.tree.leaves(grad)]
        bad=sum(int((~np.isfinite(a)).sum()) for a in leaves)
        size=sum(a.size for a in leaves);assert size==1441838
        def norm(x):
            y=float(np.sqrt(sum(np.sum(np.square(a.astype(float))) for a in x)))
            return y if np.isfinite(y) else None
        head=np.asarray(grad['params']['Dense_3']['kernel'])
        cols=np.linalg.norm(head.astype(np.float64),axis=0)
        desc=dict(role=tag,checkpoint_sha256=sha(ck),loss=float(value),gradient_numel=size,nonfinite=bad,raw_global_norm=norm(leaves),
             last_torque_layer_column_norms=[float(x) if np.isfinite(x) else None for x in cols],
             torque_means=np.asarray(aux[15]).tolist(),torque_stds=np.asarray(aux[16]).tolist(),arm_loss=float(aux[0]),grip_loss=float(aux[1]),force_loss=float(aux[2]),
             elapsed_s=time.monotonic()-t)
        # Independently evaluate the installed clipping transform; never apply updates to parameters.
        clip=optax.clip_by_global_norm(cfg['grad_clip'])
        @jax.jit
        def test_clip(g):
            new,_=clip.update(g,clip.init(g))
            return optax.tree.norm(g,squared=True),new
        sq,clipped=test_clip(grad);jax.block_until_ready((sq,clipped))
        clip_leaves=[np.asarray(a) for a in jax.tree.leaves(clipped)]
        desc.update(optax=optax.__version__,float32_leaves=sum(a.dtype==np.float32 for a in leaves),
            raw_nonzero=sum(int(np.count_nonzero(a)) for a in leaves),native_squared_norm_finite=bool(np.isfinite(sq)),
            native_squared_norm=float(sq) if np.isfinite(sq) else None,native_squared_norm_infinite=bool(np.isinf(sq)),
            clipped_norm=norm(clip_leaves),clipped_nonzero=sum(int(np.count_nonzero(a)) for a in clip_leaves),
            max_float32_gradient=max(float(np.abs(a).max()) for a in leaves if a.dtype==np.float32),
            clipped_nonfinite=sum(int((~np.isfinite(x)).sum()) for x in clip_leaves))
        # Numerical reference only. Do not alter the baseline transform or update parameters.
        baseline=read(PUB14/(code+'-clip.json'))['variants'][0]
        assert baseline['raw_global_norm']==desc['raw_global_norm'] and baseline['loss']==desc['loss']
        assert baseline['native_squared_norm_infinite']==desc['native_squared_norm_infinite']
        safe_scale=min(1.,cfg['grad_clip']/desc['raw_global_norm'])
        ref=[(a.astype(np.float64)*safe_scale).astype(a.dtype) for a in leaves]
        assert all(np.isfinite(a).all() for a in ref) and abs(norm(ref)-1.)<1.e-5
        desc.update(reference_norm=norm(ref),reference_nonzero=sum(int(np.count_nonzero(a)) for a in ref),
               reference_scale=safe_scale,reference_only=True,fp32_square_limit=float(np.sqrt(np.finfo(np.float32).max)))
        if code=='U1':assert desc['native_squared_norm_infinite'] and not desc['clipped_nonzero'] and desc['reference_nonzero']>1000000
        if code=='F1':assert not desc['native_squared_norm_infinite'] and abs(desc['clipped_norm']-desc['reference_norm'])<1e-5
        stats.append(desc);print(desc,flush=True)
        write(PUB14/(code+'-reference.json'),dict(at=now(),code=code,diagnostic_only=True,training_updates=0,epoch=target,
            logged_gpu_loss=ds[target]['Loss/Train_Total'],original_grad_clip=cfg['grad_clip'],solver=v['solver'],x64=True,
            batch=16,horizon=h,random_state_sha256=hashlib.sha256(np.asarray(sub).tobytes()+ix.tobytes()+starts.tobytes()).hexdigest(),
            variants=stats,source=REV))
if __name__=='__main__':main(sys.argv[1])
