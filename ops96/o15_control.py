"""Compare the identical failing O1 inputs under the public task weights on CPU. No model update."""
from o15_cpu import *
def control():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    source_ok()
    w=Path(tempfile.mkdtemp(dir=BASE,prefix='reference-'));link_inputs(w);os.chdir(w);sys.path.insert(0,str(w))
    import train_actuator_diffsim_so101 as tr
    import jax,jax.numpy as jnp
    assert jax.default_backend()=='cpu' and tr.mujoco.__version__=='3.10.0'
    spec=read(PUBLIC/'r0/jobs.json')['O1']
    ck=ROOT/'assets/so101_weight.pkl'
    assert sha(ck)=='3389cf2f41bf2e97e3ebb59cf7439a7da87308006696d922d700cc2b46d3f1f6'
    assert sha(tr.__file__)==spec['source_sha256'] and sha('configs/so101_weight.yaml')==spec['config_sha256']
    tr.tqdm=capture
    sys.argv=[tr.__file__,'--train_config','configs/so101_weight.yaml','--log_dir','diagnostic-logs','--model_out','diagnostic-outputs/params.pkl']
    (w/'diagnostic-outputs').mkdir()
    prev=sys.stdout
    try:tr.main()
    except Capture as stop:z=stop.args[0]
    finally:sys.stdout=prev
    assert z['seed']==1 and z['batch_size']==16 and z['sim_step_size']==5
    rec=read(BASE/'cpu-input.json');f=BASE/rec['path']/'inputs.pkl'
    assert sha(f)==rec['sha256']
    cold,sub,args=pickle.loads(f.read_bytes());trained=pickle.loads(ck.read_bytes())
    for a,k in zip(tr._NORM_STATS,['feature_mean','feature_std'],strict=True):
        print(k,'max diff',np.abs(np.asarray(a)-trained[k]).max(),flush=True)
        np.testing.assert_array_equal(np.asarray(a),trained[k])
    assert jax.tree.structure(cold)==jax.tree.structure(trained['params'])
    assert all(a.shape==b.shape and a.dtype==b.dtype for a,b in zip(jax.tree.leaves(cold),jax.tree.leaves(trained['params']),strict=True))
    keys=jax.vmap(lambda k:jax.random.split(k,256))(jax.random.split(sub,16))
    ptr=dict(input_sha256=sha(f),published_sha256=sha(ck),normalization_identical=True,
             horizon=256,seed=1,backend='cpu',optimizer_updates=0,diagnostic_only=True,checks=[])
    for single in (True,False):
        def objective(p,*x):
            if single:return z['loss_fn'](p,True,x[0][None],*[t[None] for t in x[1:]])[0]/16
            return z['loss_fn'](p,True,*x)[0]
        fn=jax.jit(jax.value_and_grad(objective))
        data=(keys[13],*[v[13] for v in args]) if single else (keys,*args)
        for name,p in [('two_short_updates',cold),('public_raw',trained['params'])]:
            loss,grads=jax.device_get(fn(p,*data));leaves=jax.tree.leaves(grads)
            count=sum(int((~np.isfinite(x)).sum()) for x in leaves)
            row=dict(role=name,scope='row13' if single else 'full_batch',loss=float(loss),nonfinite=count,
                  bad_leaves=sum(int(not np.isfinite(x).all()) for x in leaves),
                  norm_if_finite=None if count else float(np.sqrt(sum(np.square(x.astype(float)).sum() for x in leaves))))
            ptr['checks'].append(row);ptr['at']=now()
            print(row,flush=True);write(PUB/'public-control.json',ptr)
if __name__=='__main__':control()
