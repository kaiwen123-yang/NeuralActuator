"""R1-D: original force-only CLI, isolated CPU runs, no edits to R1 outputs."""
import sys,os,subprocess,hashlib,json,csv,tempfile,time
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_SKIP_CUDA_CONSTRAINTS_CHECK='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np, yaml, pandas as pd
kit=Path(__file__).resolve().parents[1];sys.path.insert(0,str(kit/'offline'))
from inventory import REV,git,save,tab,blob
from metrics import WEIGHTS,digest,gt,gate_stats,payload
def main(r):
    src=r/'upstream/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','--name-only','HEAD','--','.')
    work=Path(tempfile.mkdtemp(prefix='direct-cpu-',dir=r/'review'))
    public=work/'public';public.mkdir()
    print('run',work.name,flush=True)
    dev=subprocess.check_output([sys.executable,'-B','-c','import jax; assert jax.default_backend()=="cpu"; print(jax.__version__,jax.devices())'],text=True).strip()
    print(dev,flush=True)
    manifest={p:h for h,p in (row.split('  ')for row in (kit/'csv_git_blobs.txt').read_text().splitlines())}
    weights={n:h for h,n in (row.split()for row in (kit/'weights.sha256').read_text().splitlines())}
    tasks=[];windows=[];ids=[];loads=[];events=[];allgroups={}
    for group,size in [('weight_all',9),('force_sensor',12)]:
        cfg=src/'configs'/(group+'.yaml');inputs=yaml.safe_load(cfg.read_text())['test_datasets']
        assert len(inputs)==size
        ck=src/'checkpoints'/WEIGHTS[group]
        assert digest(ck)==weights[ck.name]
        for key,path in inputs.items():
            assert manifest[path]==blob((src/path).read_bytes())
            out=work/(key+'.npz');log=work/(key+'.log')
            cmd=[sys.executable,'-B','infer_actuator.py','--robot','omx','--checkpoint',str(ck.relative_to(src)),
                 '--config',str(cfg.relative_to(src)),'--csv',path,'--force_only','--out',str(out)]
            start=time.monotonic()
            with log.open('x') as f:subprocess.run(cmd,cwd=src,stdout=f,stderr=subprocess.STDOUT,check=True)
            elapsed=time.monotonic()-start
            df=pd.read_csv(src/path);ref=gt(df)[:-1];n=len(df)-1
            with np.load(out,allow_pickle=False) as z:
                assert set(z.files)=={'gt_q','tau','force_pred','force_gt','gate','cond'}
                assert all(np.isfinite(z[x]).all() and len(z[x])==n for x in z.files)
                pred=z['force_pred'];gate=z['gate']
                assert gate.shape==(n,) and np.all((gate>=0)&(gate<=1)) and pred.shape==(n,3)
                np.testing.assert_allclose(z['force_gt'],ref,atol=1e-5)
            label=np.linalg.norm(ref,axis=1)>.01
            sub=('reference' if key.endswith('_ref') else 'contact') if group=='force_sensor' else ('empty' if 'no_force' in key else 'loaded')
            row=dict(group=group,task=key,subset=sub,n=n)
            err=np.abs(pred-ref)
            for m in [100,300,500,600,'full']:
                k=n if m=='full' else m
                if k>n:continue
                win=dict(window=m,used=k,xyz_N=float(err[:k].mean()),Fx_N=float(err[:k,0].mean()),Fy_N=float(err[:k,1].mean()),Fz_N=float(err[:k,2].mean()))
                windows.append({**row,**win})
            stats=gate_stats(label,gate)
            tasks.append(dict(**row,xyz_N=win['xyz_N'],Fz_N=win['Fz_N'],**stats))
            allgroups.setdefault(sub,[]).append((label,gate,err))
            if group=='weight_all':
                load,trans=payload(df,key,pred,gate,ref);loads.append(load);events+=trans
            ids.append(dict(group=group,task=key,source=path,git_blob=manifest[path],config_sha256=digest(cfg),checkpoint=ck.name,sha256=weights[ck.name],output_sha256=digest(out),wall_s=round(elapsed,3)))
            print(len(tasks),key,n,win['xyz_N'],win['Fz_N'],flush=True)
    assert len(tasks)==len(set(r['task'] for r in tasks))==21 and sum(k['n'] for k in tasks)==15037
    summary=[]
    for sub,samples in allgroups.items():
        a,g,e=(np.concatenate(b)for b in zip(*samples))
        summary.append(dict(subset=sub,tasks=len(samples),n=len(g),xyz_macro_N=float(np.mean([v.mean() for _,_,v in samples])),
            Fz_macro_N=float(np.mean([v[:,2].mean() for _,_,v in samples])),xyz_frame_N=float(e.mean()),**gate_stats(a,g)))
    for name,rows in [('tasks',tasks),('windows',windows),('sources',ids),('payload',loads),('transitions',events),('summary',summary)]:
        if rows:tab(public/(name+'.tsv'),rows)
    assert not git(src,'diff','--name-only','HEAD','--','.')
    save(public/'verification.json',dict(stage='R1-D',run=work.name,version=REV,device=dev,command='infer_actuator.py --robot omx --checkpoint CHECKPOINT --config CONFIG --csv CSV --force_only --out OUTPUT',
        groups={'weight_all':9,'force_sensor':12},steps=sum(k['n']for k in tasks),windows=len(windows),signed_gate_threshold='p > 0.5',label='norm(mapped force) > 0.01 N',
        tagged_macro_Fz_N=float(np.mean([x['tagged_z_mae_N']for x in loads if x['tagged']])),source_script_sha256=digest(src/'infer_actuator.py')))
    print('Verified',len(tasks),len(windows),15037,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
