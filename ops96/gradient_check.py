"""Evidence from unused positional embeddings. Read only the diagnostic snapshot."""
from common import *
import inspect,importlib,importlib.metadata as md,pickle,numpy as np
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and not sys.flags.optimize
import jax,jax.numpy as jnp
assert jax.default_backend()=='cpu'
from s1_policy import SIX
base=ROOT/'gradient-audit-20261212'
case,code,tag=sys.argv[1:4]
directory=base/case/code
assert directory.resolve().is_relative_to(base) and code in SIX
identity=read(directory/'identity.json')
work=base/tag/code
assert work.resolve().is_relative_to(base)
work.mkdir(parents=True,exist_ok=False)
job=identity['job'];epoch=identity['epoch']
item=read(PUBLIC/'r0/jobs.json')[code]
cfg=item['settings']
if case=='mix14-20261214':
    assert code in ('U1','F1') and os.environ.get('CHECK_MODE')=='next'
    live=read(STATE/'jobs'/(code+'.json'))
    assert live['run_id']==identity['run_id'] and live['config_sha256']==identity['config_sha256']
    if code=='U1':
        assert live['restart_of']==SIX[code] and live['mjx']=='3.10.0' and live['seed']==0
        SIX=dict(SIX,U1=live['run_id'])
elif case in ('evening-new','evening-more'):
    from restart_capture import expected
    assert identity['restart_of']==SIX[code] and identity['run_id']==expected[code]
    SIX=expected
run=ROOT/'runs'/SIX[code]
source_ok()
assert SIX[code]==identity['run_id'] and sha(SRC/'configs'/(job+'.yaml'))==identity['config_sha256']
assert sha(run/'original.yaml')==identity['config_sha256'] and identity['dataset_sha256']==item['dataset_sha256']
franka=code=='P1'
module='train_actuator_diffsim'+('_franka' if franka else '')
assert sha(SRC/(module+'.py'))==item['source_sha256']
sys.path.insert(0,str(SRC))
tr=importlib.import_module(module)
assert tr.mujoco.__version__==md.version('mujoco-mjx')
class Captured(Exception):pass
def init():
    def capture(*a,**kw):
        assert kw['desc']=='Training'
        raise Captured(inspect.currentframe().f_back.f_locals.copy())
    tr.tqdm=capture
    os.chdir(SRC)
    argv=[str(SRC/(module+'.py')),'--train_config','configs/'+job+'.yaml','--log_dir',str(work/'diagnostic-logs'),'--model_out',str(work/'unused.pkl')]
    if '--seed' in (SRC/'scripts'/('train_'+job+'.sh')).read_text():argv+=['--seed',str(item['seed'])]
    sys.argv=argv;prev=sys.stdout
    try:tr.main()
    except Captured as e:s=e.args[0]
    else:raise RuntimeError('capture failed')
    finally:sys.stdout=prev
    assert jax.config.jax_enable_x64 and s['batch_size']==16 and s['seed']==identity['seed']==item['seed']
    assert cfg['history_length']==8 and not cfg.get('resume_from') and s['train_config']['model_type']=='transformer'
    assert hasattr(s['state'].opt_state,'notfinite_count')==identity['optimizer_guard_logged']==bool(cfg.get('skip_nonfinite_updates',False))
    return s
def position(p):
    a=np.asarray(p['params']['LearnablePositionalEncoding_0']['pos_embedding'])[9:,:]
    assert a.shape==(7,192) and a.dtype==np.float64
    return a
def load(role):
    p=directory/(role+'.pkl')
    assert sha(p)==identity['hashes'][role]
    return pickle.loads(p.read_bytes())
def decay(s):
    initial=position(s['state'].params)
    rate=np.asarray(jax.vmap(s['lr_or_schedule'])(jnp.arange(epoch+2,dtype=jnp.int32)),dtype='float64')
    factors=np.r_[1.,np.cumprod(1.-float(cfg['weight_decay'])*rate)]
    assert np.all(np.diff(factors)<0)
    data=[]
    for role in ('last','best_train','best_val','best_test'):
        w=load(role)
        raw=position(w['params']);ema=position(w['ema_params'])
        ok=all(np.isfinite(x).all() for x in jax.tree.leaves(w))
        def ratio(z):return float((initial*z).sum()/(initial*initial).sum())
        scale=ratio(raw);count=int(np.argmin(np.abs(factors-scale)));err=abs(factors[count]-scale)
        gap=min(abs(factors[i]-factors[count]) for i in [count-1,count+1] if 0<=i<len(factors))
        dev=float(np.abs(raw-initial*scale).max())
        good=bool(ok and 0<count<=epoch+1 and dev<1e-11 and err<.01*gap)
        row=dict(role=role,all_finite=ok,estimated_updates=count,ratio=scale,ema_ratio=ratio(ema),
               residual=float(err),adjacent_gap=float(gap),residual_over_gap=float(err/gap),max_abs_error=dev,reliable=good)
        if role=='last':
            n=epoch+1
            def bound(early):
                x=1.;beta=cfg['ema_decay']
                for i in range(1,n+1):
                    j=min(i,count) if early else max(0,i-(n-count))
                    x=beta*x+(1-beta)*factors[j]
                return float(x)
            a,b=bound(True),bound(False)
            row.update(attempts=n,estimated_skips=n-count,estimated_skip_pct=100*(n-count)/n,
                ema_lower=a,ema_upper=b,ema_match=bool(a-1e-11<=ratio(ema)<=b+1e-11))
        data.append(row)
    out=dict(**identity,diagnostic_only=True,backend=jax.default_backend(),solver_version=md.version('mujoco-mjx'),
       init_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),results=data)
    write(work/'decay.json',out)
    print('decay',data[0],flush=True)
    assert all(r['reliable'] for r in data) and data[0]['ema_match']
if __name__=='__main__':decay(init())
