"""Fixed recorded inputs, no training. Separate pooled representations and the three original torque layers.
Cross-readouts are a diagnostic decomposition only, never loaded into the simulator, published, or used as parents."""
from fu_replay import *
import jax,jax.numpy as jnp,mujoco
sys.path.insert(0,str(SRC))
import evaluate_actuator as ev
def fn(p,a):
    def dense(x,i):
        v=p['params']['Dense_'+str(i)]
        return x@v['kernel']+v['bias']
    return dense(jax.nn.silu(dense(jax.nn.silu(dense(a,1)),2)),3)
def main(c):
    checkcpu()
    d,v=frozen(c);ver=v['solver'];assert ver==mujoco.__version__ and jax.default_backend()=='cpu'
    cfg=yaml.safe_load((d/'original.yaml').read_text());job=v['job'];os.chdir(SRC)
    assert cfg['pool_type']=='mean' and not cfg['use_residual_torque'] and cfg['history_length']==8
    samples=[ev.load_csv_data(path,float(cfg.get('current_lowpass_alpha',0))) for path in cfg['test_datasets'].values()]
    best=getck(c,'best_test')[0];model,p,h,dim,norm=ev.load_model(str(best),cfg)
    parts=[]
    for data in samples:
        feats=np.stack([ev.build_features(data['goal_positions'][i],data['positions'][i],data['aperture'][i]*1000,
                 data['currents'][i],data['velocities'][i],data['volts'][i],data['temps'][i],data['goal_aperture'][i]) for i in range(data['n_samples']-1)]).astype(np.float32)
        x=np.clip((feats-np.asarray(norm[0]))/np.asarray(norm[1]),-10,10).astype(np.float32)
        hist=np.vstack((np.zeros((8,36),dtype=np.float32),x))
        parts.append(hist[np.arange(len(x))[:,None]+np.arange(9)])
    batch=np.concatenate(parts)
    @jax.jit
    def hidden(p,x):
        a,z=model.apply(p,x[:,:-1,:].reshape(len(x),-1),x[:,-1,:],None,ts=cfg['data_dt'],training=False,
             capture_intermediates=lambda layer,method:layer.name=='LayerNorm_0' and method=='__call__',
             mutable=['intermediates'])
        return a[0],z['intermediates']['LayerNorm_0']['__call__'][0].mean(1)
    roles=['best_test','last']
    vec={};weights={};orig={};limit=np.array([5.]*4+[cfg['gripper_torque_clip']])
    report=[]
    for tag in roles:
        path,_=getck(c,tag);_,p,_,_,stats=ev.load_model(str(path),cfg)
        for i,j in zip(norm,stats):np.testing.assert_array_equal(i,j)
        weights[tag]=p
        rows=[hidden(p,jnp.array(np.pad(a,((0,128-len(a)),(0,0),(0,0)))) ) for a in np.array_split(batch,(len(batch)+127)//128)]
        chunks=np.array_split(batch,len(rows))
        orig[tag],vec[tag]=[np.concatenate([np.asarray(z[j])[:len(x)] for x,z in zip(chunks,rows)]) for j in [0,1]]
    for a in roles:
        for b in roles:
            x=vec[a]
            pred=np.asarray(jax.jit(fn)(weights[b],jnp.asarray(x)))
            assert np.isfinite(pred).all()
            err=None
            if a==b:
                err=float(np.max(abs(pred-orig[a])))
                assert err<1.e-4
                expected=next(float(u['frac_any']) for u in tsv(PUB14/(c+'-controls.tsv')) if u['role']==a and u['mode']=='recorded_input')
                assert abs(float(np.mean((np.abs(pred)>limit).any(1)))-expected)<.001
            delta=x-x.mean(axis=0);spec=np.linalg.eigvalsh(delta.T@delta/len(x)).clip(0)
            frac=float(np.sum(spec)**2/np.sum(spec**2))
            report.append(dict(encoder=a,torque_layers=b,frames=len(pred),any_over_limit=float(np.mean((np.abs(pred)>limit).any(1))),
              output_rms=float(np.sqrt((pred**2).mean())),pooled_effective_rank=frac,pooled_rms_norm=float(np.sqrt((x**2).sum(axis=1).mean())),
              centered_pooled_rms_norm=float(np.sqrt((delta**2).sum(axis=1).mean())),
              original_path_max_delta=err,diagnostic_only=True))
    tab(PUB14/(c+'-layers.tsv'),report)
    print(report)
if __name__=='__main__':main(sys.argv[1])
