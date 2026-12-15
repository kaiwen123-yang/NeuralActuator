"""Read-only CPU audit of four real post-checkpoint batches. No calls to the training optimizer."""
from common import *
from preflight import link_inputs
from history import events,window
from importlib.metadata import version
import math,re,shutil,pickle,inspect,tempfile,time,numpy as np
BASE=ROOT/'eve15'
OUT=PUBLIC/'parallel/evening-20261215'
CASES={'U2':20100,'W2':5000,'S1':9300,'W4':5900}
class Context(Exception):pass
def capture(*a,**kw):
    assert kw['desc']=='Training'
    raise Context(inspect.currentframe().f_back.f_locals.copy())
def freeze():
    for c,e in CASES.items():
        m=read(STATE/'jobs'/(c+'.json'));src=ROOT/m['output_path'];job=m['job']
        folder,=(src/('logs_'+job)).glob('run_*')
        assert int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',(folder/'log.txt').read_text(errors='replace'))[-1])==e
        ck=src/(job+'_params_last.pkl');h=sha(ck);dst=BASE/(c+'.pkl')
        assert not dst.exists()
        shutil.copyfile(ck,dst)
        assert sha(ck)==h==sha(dst)==sha(folder/'last_params.pkl')
        write(BASE/(c+'.json'),dict(run_id=m['run_id'],epoch=e,sha256=h))
def main(c):
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    m=read(STATE/'jobs'/(c+'.json'));spec=read(PUBLIC/'r0/jobs.json')[c];job=m['job']
    ck=BASE/(c+'.pkl');v=read(BASE/(c+'.json'));target=v['epoch']+1
    assert sha(ck)==v['sha256'] and m['run_id']==v['run_id'] and v['epoch']==CASES[c]
    ver='3.17.0' if c=='U2' else '3.10.0'
    assert version('mujoco-mjx')==version('mujoco')==ver
    work=Path(tempfile.mkdtemp(dir=BASE,prefix=c+'-'));link_inputs(work)
    os.chdir(work);sys.path.insert(0,str(work))
    import train_actuator_diffsim as tr
    import jax,jax.numpy as jnp,optax
    assert jax.default_backend()=='cpu' and tr.mujoco.__version__==ver
    src=ROOT/m['training_path'];cfg=spec['settings'];b=cfg['batch_size']
    assert sha(tr.__file__)==spec['source_sha256']==sha(src/'train_actuator_diffsim.py')
    assert sha('configs/'+job+'.yaml')==m['config_sha256']==spec['config_sha256'] and spec['dataset_sha256']==m['dataset_sha256']
    if cfg.get('resume_from'):
        f=src/cfg['resume_from'];assert sha(f)==m['parent_checkpoint_sha256']
        (work/'outputs').mkdir();shutil.copyfile(f,work/cfg['resume_from'])
    tr.tqdm=capture;prev=sys.stdout
    sys.argv=[tr.__file__,'--train_config','configs/'+job+'.yaml','--seed',str(m['seed']),'--log_dir','diagnostic-logs','--model_out','unused.pkl']
    try:tr.main()
    except Context as ctx:s=ctx.args[0]
    finally:sys.stdout=prev
    assert jax.config.jax_enable_x64 and s['batch_size']==b and s['seed']==m['seed']==0 and not s['vel_loss_weight'] and not cfg.get('rollout_choices')
    ds=events(src/('outputs/logs_'+job))
    assert all(math.isfinite(ds[i]['Loss/Train_Total']) for i in range(target+1))
    key=s['rng'];gen=s['np_rng']
    for i in range(target+1):
        h=window(cfg,i)
        ix,st=tr.sample_valid_indices(s['train_boundaries'],8,h,b,rng=gen)
        key,sub=jax.random.split(key)
        if i==target:break
        if i%cfg['val_interval']==0:
            tr.sample_valid_indices(s['val_boundaries'],8,cfg['rollout_steps'],b,rng=gen)
            key,_=jax.random.split(key)
    positions=ix[:,None]+np.arange(h)[None,:]
    data=[jnp.asarray(np.asarray(s[k])[positions+off]) for k,off in [('gt_pos_jax',1),('data_values_jax',0),('gt_force_jax',1),('force_valid_jax',1),('cond_gt_jax',1)]]
    obj=pickle.loads(ck.read_bytes())
    for a,k in zip(tr._NORM_STATS,['feature_mean','feature_std'],strict=True):np.testing.assert_array_equal(np.asarray(a),obj[k])
    def loss(p,k,*args):
        keys=jax.vmap(lambda z:jax.random.split(z,h))(jax.random.split(k,b))
        return s['loss_fn'](p,True,keys,*args)
    run=jax.jit(jax.value_and_grad(loss,has_aux=True))
    print(now(),c,target,h,b,flush=True)
    start=time.monotonic()
    (value,aux),grad=run(jax.device_put(obj['params']),sub,jnp.asarray(ix),jnp.asarray(st),*data,None)
    jax.block_until_ready((value,aux,grad))
    clip=optax.clip_by_global_norm(cfg['grad_clip'])
    @jax.jit
    def transform(g):
        new,_=clip.update(g,clip.init(g))
        return optax.tree.norm(g,squared=True),new
    sq,out=transform(grad);jax.block_until_ready((sq,out))
    def details(g):
        leaves=[np.asarray(x) for x in jax.tree.leaves(g)]
        n=float(np.sqrt(sum(np.square(x.astype(float)).sum() for x in leaves)))
        return dict(size=sum(x.size for x in leaves),bad=sum(int((~np.isfinite(x)).sum()) for x in leaves),
            nonzero=sum(int(np.count_nonzero(x)) for x in leaves),norm=n if math.isfinite(n) else None)
    raw=details(grad);clipped=details(out);assert raw['size']==clipped['size']==1441838
    result=dict(at=now(),code=c,source=REV,run_id=m['run_id'],backend='cpu',diagnostic_only=True,training_updates=0,
          snapshot_epoch=v['epoch'],checkpoint_sha256=sha(ck),epoch=target,steps=h,batch=b,seed=m['seed'],solver=ver,
          gpu_logged_loss=ds[target]['Loss/Train_Total'],cpu_loss=float(value) if np.isfinite(value) else None,raw=raw,clipped=clipped,
          native_squared_norm_finite=bool(np.isfinite(sq)),seconds=time.monotonic()-start,
          batch_sha256=hashlib.sha256(ix.tobytes()+st.tobytes()+np.asarray(sub).tobytes()).hexdigest())
    write(OUT/(c+'-derivative.json'),result);print(result,flush=True)
if __name__=='__main__':
    if sys.argv[1:] == ['freeze']:freeze()
    else:main(sys.argv[1])
