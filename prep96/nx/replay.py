"""Replay measured OMX telemetry, from zero history per file. No control or bus interface."""
import csv, json, hashlib, sys, platform, time, os, argparse
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp, flax
from flax.traverse_util import unflatten_dict

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(t):
    return dict(n=len(t),mean_ms=float(np.mean(t)),median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
                p99_ms=float(np.percentile(t,99)),max_ms=float(max(t)))
def save(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False,sort_keys=True)+'\n')
KEYS=('tau','force_pred','gate','cond')
def check(path,digest):
    m=path/'manifest.json'
    assert sha(m)==digest
    d=json.loads(m.read_text())
    assert d['revision']=='3926da3d8631fbe7d7f42ac6f6d116608a001d03' and d['mode']=='OMX force_only'
    assert {k:len(x['tasks']) for k,x in d['groups'].items()}=={'weight_all':9,'force_sensor':12}
    for fname,h in d['files'].items():
        assert Path(fname).name==fname and not (path/fname).is_symlink() and sha(path/fname)==h
    assert {'transformer.py','direct.py'}<=set(d['files'])
    return d

def run(paths):
    assert not sys.flags.optimize
    root=paths.assets.resolve()
    manifest=check(root,paths.digest)
    sys.path.insert(0,str(root))
    from direct import _build_force_only
    from transformer import TransformerActuator
    assert jax.default_backend()==paths.backend and not jax.config.jax_enable_x64
    device=jax.devices()[0]
    if paths.backend=='gpu':assert device.platform=='gpu'
    dest=paths.output.resolve();dest.mkdir(parents=True,exist_ok=False)
    public=dest/'public';public.mkdir()
    meta=dict(mode='OMX measured forward only',revision=manifest['revision'],bundle=paths.digest,backend=device.platform,
        device=device.device_kind,python=platform.python_version(),machine=platform.machine(),jax=jax.__version__,flax=flax.__version__,
        numpy=np.__version__,x64=bool(jax.config.jax_enable_x64),
        matmul_precision=str(jax.config.jax_default_matmul_precision),xla_flags=os.environ.get('XLA_FLAGS',''),inputs='float32 features, zero initial history per recording',
        timing='One 36D host frame through device input, history, network and all four outputs back to host. Excludes feature construction and initial compile.',
        motor_commands_sent=0,robot_attached_by_runner=False,groups={})
    rows=[]
    for group,doc in manifest['groups'].items():
        model=TransformerActuator(**doc['model'])
        with np.load(root/(group+'.npz'),allow_pickle=False) as z:
            weights=unflatten_dict({tuple(k.split('/')):z[k] for k in z.files if not k.startswith('norm_')})
            norm=[z['norm_mean'],z['norm_std']]
        params=jax.device_put(weights,device)
        assert all(x.device==device for x in jax.tree.leaves(params))
        _,step=_build_force_only(model,doc['config'],norm,'omx')
        zero=jax.device_put(np.zeros((8,36),np.float32),device)
        t0=time.perf_counter()
        warm=step((zero,params),jax.device_put(np.zeros(36,np.float32),device))
        jax.block_until_ready(warm)
        assert all(a.device==device for a in jax.tree.leaves(warm[1]))
        compile_s=time.perf_counter()-t0
        timing=[];diffs={k:[] for k in KEYS};flips=0
        for task in doc['tasks']:
            n=task['n'];name=task['task']
            with np.load(root/(name+'.npz'),allow_pickle=False) as blob:
                features=blob['x'];ref={k:blob[k] for k in KEYS}
            assert features.shape==(n,36) and np.isfinite(features).all()
            carry=(zero,params)
            samples=[];outputs=[]
            for frame in features:
                t0=time.perf_counter_ns()
                carry,v=step(carry,jax.device_put(frame,device))
                y=jax.device_get(v)
                samples.append((time.perf_counter_ns()-t0)*1.e-6)
                outputs.append(y)
            timing.extend(samples)
            arrays={k:np.stack(v) for k,v in zip(KEYS,zip(*outputs))}
            assert all(a.shape==ref[k].shape and np.isfinite(a).all() and np.isfinite(ref[k]).all() for k,a in arrays.items())
            assert np.all((arrays['gate']>=0)&(arrays['gate']<=1))
            f=int(np.count_nonzero((arrays['gate']>.5)!=(ref['gate']>.5)))
            flips+=f
            row=dict(group=group,task=name,frames=n,gate_decision_differences=f,p95_ms=pct(samples)['p95_ms'])
            for k in KEYS:
                delta=np.abs(arrays[k].astype(np.float64)-ref[k])
                row[k+'_max_abs_delta']=float(delta.max());diffs[k].append(delta.ravel())
            np.savez(dest/(name+'.npz'),**arrays,ms=np.asarray(samples))
            rows.append(row)
            print(group,name,n,'force_max_delta',row['force_pred_max_abs_delta'],'gate_flips',f,flush=True)
        all_delta={k:np.concatenate(v) for k,v in diffs.items()}
        meta['groups'][group]=dict(tasks=len(doc['tasks']),frames=len(timing),first_call_s=compile_s,
            synchronized=pct(timing),over_recording_interval=int(np.sum(np.array(timing)>doc['config']['data_dt']*1000)),
            interval_ms=doc['config']['data_dt']*1000,gate_decision_differences=flips,checkpoint_sha256=doc['sha256'],
            max_abs_delta={k:float(v.max()) for k,v in all_delta.items()},
            mean_abs_delta={k:float(v.mean()) for k,v in all_delta.items()})
    assert len(rows)==21 and sum(x['frames'] for x in rows)==15037
    with (public/'tasks.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    meta['total_frames']=sum(x['frames'] for x in rows)
    meta['tasks_sha256']=sha(public/'tasks.tsv')
    save(public/'summary.json',meta)
    print('COMPLETED',meta['total_frames'],device.platform,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('assets',type=Path);p.add_argument('digest');p.add_argument('output',type=Path)
    p.add_argument('--backend',choices=['cpu','gpu'],required=True)
    run(p.parse_args())
