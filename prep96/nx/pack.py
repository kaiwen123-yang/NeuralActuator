"""Export a local immutable OMX direct-forward comparison bundle. No device I/O."""
import ast, hashlib, json, shutil, sys, subprocess as sp, re
from pathlib import Path
import numpy as np, yaml, jax
from flax.traverse_util import flatten_dict
REV='3926da3d8631fbe7d7f42ac6f6d116608a001d03'
HASH={'weight_all':('omx_weight_all_ema.pkl','e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b'),
      'force_sensor':('omx_force_sensor.pkl','edceee654507303227c2247217bf643aa316103e0b8b32b6df45c32c603b3776')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(src,*args):return sp.check_output(['git','-C',str(src),*args]).decode().strip()
def package(src,baseline,out):
    assert not sys.flags.optimize and git(src,'rev-parse','HEAD')==REV
    assert not git(src,'status','--porcelain','--untracked-files=no')
    assert jax.default_backend()=='cpu' and not jax.config.jax_enable_x64
    paired=json.loads((baseline/'paired.json').read_text())
    assert paired['rev']==REV and len(paired['results'])==21
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    # The board receives only the pinned model and standalone direct forward function.
    source=(src/'infer_actuator.py').read_text()
    node,=[f for f in ast.parse(source).body if isinstance(f,ast.FunctionDef) and f.name=='_build_force_only']
    snippet=ast.get_source_segment(source,node)
    (out/'direct.py').write_text('import jax\nimport jax.numpy as jnp\nimport numpy as np\n\n'+snippet+'\n')
    shutil.copyfile(src/'models/transformer.py',out/'transformer.py')
    shutil.copyfile(src/'LICENSE',out/'LICENSE')
    sys.path.insert(0,str(src))
    import evaluate_actuator as ev
    doc=dict(revision=REV,mode='OMX force_only',reference_sha256=sha(baseline/'paired.json'),
        source_hashes={name:sha(src/name) for name in ('evaluate_actuator.py','models/transformer.py','infer_actuator.py')},
        body_sha256=hashlib.sha256(snippet.encode()).hexdigest(),groups={})
    for group,(name,digest) in HASH.items():
        ck=src/'checkpoints'/name
        assert sha(ck)==digest
        cfg=src/'configs'/(group+'.yaml')
        conf=yaml.safe_load(cfg.read_text())
        assert conf['model_type']=='transformer'
        # Released EMA file is used by filename, as in original force-only measurements.
        conf['use_ema_params']=False
        model,params,h,w,norm=ev.load_model(str(ck),conf)
        assert (h,w)==(8,36) and norm is not None and model.n_joints==5
        kwargs={k:getattr(model,k) for k in ('hidden_dim','latent_dim','dropout_rate','num_layers','num_heads','d_ff','pool_type','use_gated_attention','n_joints','zero_init_head')}
        opt={k:conf[k] for k in ('data_dt','use_residual_torque','torque_constant','gripper_torque_clip')}
        payload={'/'.join(k):np.asarray(v) for k,v in flatten_dict(params).items()}
        payload.update(norm_mean=np.asarray(norm[0]),norm_std=np.asarray(norm[1]))
        assert all(v.dtype.kind=='f' and np.isfinite(v).all() for v in payload.values())
        assert (payload['norm_std']>0).all()
        np.savez(out/(group+'.npz'),**payload)
        data=dict(checkpoint=name,sha256=digest,parameter_field='params',yaml_sha256=sha(cfg),model=kwargs,config=opt,tasks=[])
        cases=[v for v in paired['results'] if v['group']==group]
        assert set(conf['test_datasets'])=={k['task'] for k in cases} and len(cases)==len(conf['test_datasets'])
        for v in cases:
            t=v['task'];assert re.fullmatch('[a-z0-9_]+',t)
            assert v['checkpoint_sha256']==digest and conf['test_datasets'][t]==v['source']
            csv=src/v['source'];gold=baseline/(t+'.npz')
            assert sha(csv)==v['csv_sha256'] and sha(gold)==v['force_only']['npz_sha256']
            df=ev.load_csv_data(str(csv),float(conf.get('current_lowpass_alpha',0)))
            n=df['n_samples']-1
            x=np.asarray([ev.build_features(df['goal_positions'][i],df['positions'][i],df['aperture'][i]*1000.,
                df['currents'][i],df['velocities'][i],df['volts'][i],df['temps'][i],df['goal_aperture'][i]) for i in range(n)],dtype=np.float32)
            assert x.shape==(v['n'],36) and np.isfinite(x).all()
            with np.load(gold,allow_pickle=False) as z:
                assert 'sim_q' not in z.files
                refs={k:z[k] for k in ['tau','force_pred','gate','cond']}
                assert all(len(b)==n and np.isfinite(b).all() for b in refs.values())
                np.savez(out/(t+'.npz'),x=x,**refs)
            data['tasks'].append(dict(task=t,n=n,csv_sha256=sha(csv),reference_sha256=sha(gold)))
        doc['groups'][group]=data
    doc['files']={f.name:sha(f) for f in sorted(out.iterdir())}
    p=out/'manifest.json';p.write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
    print('BUNDLE',sha(p),len(doc['files']),sum(v['n'] for v in paired['results']))
if __name__=='__main__':package(*(Path(x).resolve() for x in sys.argv[1:]))
