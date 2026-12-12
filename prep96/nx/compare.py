"""Compare direct-forward outputs across machines. Private traces stay outside git."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
from collections import Counter

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def check(work,dest):
    assert not sys.flags.optimize
    dest.mkdir(parents=True,exist_ok=False)
    m=work/'bundle01/manifest.json';manifest=read(m)
    paths={name:work/'results'/name for name in ('pc01','gpu01','gpu02','orin02','orin03')}
    labels={'pc01':'desktop_CPU','gpu01':'desktop_GPU_default','gpu02':'desktop_GPU_highest','orin02':'NX_GPU_default','orin03':'NX_GPU_highest'}
    meta={k:read(d/'public/summary.json') for k,d in paths.items()}
    for k,info in meta.items():
        assert info['total_frames']==15037 and info['bundle']==digest(m)
        assert info['revision']==manifest['revision'] and info['mode']=='OMX measured forward only'
        assert info['backend']==('cpu' if k=='pc01' else 'gpu') and not info['x64']
        assert info['tasks_sha256']==digest(paths[k]/'public/tasks.tsv')
        if k.startswith('orin'):assert info['device']=='Orin' and info['machine']=='aarch64'
        if k in ('gpu02','orin03'):assert info['matmul_precision']=='highest'
        for g,q in info['groups'].items():assert q['checkpoint_sha256']==manifest['groups'][g]['sha256']
        save(dest/(labels[k]+'.json'),info)
    # The two default GPU runs are the first comparison. Explicit precision is a separate diagnostic.
    cols=['tau','force_pred','gate','cond']
    comparisons=[('gpu01','reference'),('orin02','gpu01'),('orin03','gpu02'),('orin02','pc01'),('orin03','pc01')]
    rows=[];summary=[];hashes=[]
    for group,groupinfo in manifest['groups'].items():
        for test,base in comparisons:
            aset={k:[] for k in cols};timing=[];flips=0
            worst={'max':-1}
            for record in groupinfo['tasks']:
                name=record['task'];n=record['n'];fn=name+'.npz'
                a=paths[test]/fn;b=(m.parent if base=='reference' else paths[base])/fn
                if base=='reference':assert digest(b)==manifest['files'][fn]
                with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
                    d=dict(group=group,task=name,source=labels[test],comparison=labels.get(base,base),n=n)
                    for k in cols:
                        assert x[k].shape==y[k].shape and len(x[k])==n and x[k].dtype==y[k].dtype
                        error=np.abs(x[k].astype(float)-y[k].astype(float))
                        assert np.isfinite(error).all()
                        d[k+'_max_abs']=float(error.max());aset[k].append(error.ravel())
                        if k=='force_pred' and error.max()>worst['max']:
                            i,j=np.unravel_index(np.argmax(error),error.shape)
                            worst=dict(max=float(error[i,j]),task=name,frame_index=int(i),axis='XYZ'[j])
                    f=int(np.count_nonzero((x['gate']>.5)!=(y['gate']>.5)))
                    flips+=f;d['gate_flips']=f
                    timing.extend(x['ms'].tolist())
                    rows.append(d)
                    hashes.append(dict(source=d['source'],comparison=d['comparison'],task=name,source_sha256=digest(a),ref_sha256=digest(b)))
            s=dict(group=group,source=labels[test],comparison=labels.get(base,base),frames=len(timing),gate_flips=flips,
                   worst_force_task=worst['task'],frame_index=worst['frame_index'],axis=worst['axis'])
            for k,v in aset.items():
                e=np.concatenate(v)
                s[k+'_mean_abs']=float(e.mean());s[k+'_max_abs']=float(e.max());s[k+'_p99_abs']=float(np.percentile(e,99))
            for p in (50,95,99,100):s['latency_p'+str(p)+'_ms']=float(np.percentile(timing,p))
            s['interval_exceeded']=int((np.asarray(timing)>groupinfo['config']['data_dt']*1e3).sum())
            summary.append(s)
    assert len(rows)==105 and len(summary)==10
    table(dest/'comparisons.tsv',summary);table(dest/'per_task.tsv',rows);table(dest/'trace_hashes.tsv',hashes)
    save(dest/'provenance.json',dict(bundle_sha256=digest(m),upstream=manifest['revision'],source_hashes=manifest['source_hashes'],
         direct_body_sha256=manifest['body_sha256'],reference_sha256=manifest['reference_sha256'],
         keys=cols,groups={g:{k:x[k] for k in ('checkpoint','sha256','parameter_field','yaml_sha256','model','config')} for g,x in manifest['groups'].items()},
         measured_NX={'initial_attempt':'orin01: CUDA RepeatBufferKernel during GEMM autotuning, aborted',
          'compatibility':'orin02 and orin03 use --xla_gpu_autotune_level=0 for the offline inference process only',
          'offline_only':True,'live_PiPER_H':False,'rollouts':False}))
    print('All sources verified. Paired task rows',len(rows))
    for s in summary[:3]+summary[5:8]:
        print(s['group'],s['source'],s['comparison'],s['force_pred_max_abs'],s['gate_flips'],s['latency_p95_ms'])
if __name__=='__main__':check(*(Path(s).resolve() for s in sys.argv[1:]))
