"""Read live formal trainer evidence after the authorized fresh attempts. No queue writes."""
from pathlib import Path
import os,sys,math,statistics as st,time,pickle
root=Path(os.environ['NA_ROOT']);kit=Path(os.environ.get('WIDE_KIT',root/'project'))
sys.path.insert(0,str(kit/'server96'))
from common import *
from history import events,window
from weights96 import summarize
from wide_safety import servers,clients
from measure import check_free,procs
import psutil,numpy as np
PUB=PUBLIC/'parallel/expansion-20261212'
def live(save=False):
    conf=read(PUBLIC/'r0/jobs.json')
    current=sorted((read(p) for p in (STATE/'jobs').glob('*.json') if read(p).get('status')=='training'),key=lambda m:list(JOBS).index(m['code']))
    members=set()
    for sid in servers():members.update(clients(sid))
    apps=procs();data=[];weights=[]
    prior={}
    for c in ['F1','F2']:
        x=read(PUB/(c+'-incident.json'))
        prior[c]=set(r['raw_sha256'] for r in x['checkpoints'])
    for m in current:
        c=m['code'];job=m['job'];cfg=conf[c]['settings']
        cwd=ROOT/m['training_path'];run=ROOT/'runs'/m['run_id'];out=ROOT/m['output_path']
        source_ok(cwd)
        assert sha(cwd/'configs'/(job+'.yaml'))==conf[c]['config_sha256']==m['config_sha256']
        candidates=[]
        for pid in apps:
            try:
                p=psutil.Process(pid)
                if Path(p.cwd()).resolve()==cwd and any('train_actuator_diffsim' in v for v in p.cmdline()):candidates.append(p)
            except psutil.NoSuchProcess:pass
        if not candidates:continue
        p,=candidates
        assert (c=='W1')==(p.pid not in members)
        if c!='W1':
            assert Path(p.environ()['CUDA_MPS_PIPE_DIRECTORY']).resolve().parent.name.startswith('formal-')
            assert m.get('initialization')=='fresh_original_seed' and m.get('parent_checkpoint_sha256') is None
        log=(run/'console.log').read_text(errors='replace')
        assert 'Random seed: '+str(m['seed']) in log and 'Loading pretrained params from' not in log
        ds=events(out/('logs_'+job));ids=sorted(i for i,v in ds.items() if 'time' in v)
        if not ids:continue
        last=ids[-1]
        assert ids==list(range(last+1)) and all(math.isfinite(ds[i]['Loss/Train_Total']) for i in ids)
        val=[i for i in ids if 'Loss/Val_Total' in ds[i]]
        test=[i for i in ids if 'Test/Max_deg' in ds[i]]
        assert val and all(math.isfinite(ds[i]['Loss/Val_Total']) for i in val)
        times=[ds[i+1]['time']-ds[i]['time'] for i in ids[-41:-1] if i%10!=0]
        data.append(dict(at=now(),code=c,run_id=m['run_id'],restart_of=m.get('restart_of'),seed=m['seed'],batch=m['batch'],
          epoch=last,train_events=len(ids),window=window(cfg,last),train_loss=ds[last]['Loss/Train_Total'],
          val_epoch=val[-1],val_loss=ds[val[-1]]['Loss/Val_Total'],test_epoch=test[-1] if test else None,
          test_max_deg=ds[test[-1]]['Test/Max_deg'] if test else None,process_mib=apps[p.pid]/2**20,
          median_recent_ordinary_s=st.median(times) if times else None,all_logged_finite=True))
        for file in sorted(out.glob(job+'_params*.pkl')):
            mt=file.stat().st_mtime_ns;b=file.read_bytes()
            if file.stat().st_mtime_ns!=mt:continue
            try:
                ck=pickle.loads(b);a,e=[summarize(ck[k]) for k in ('params','ema_params')]
            except (EOFError,pickle.UnpicklingError):continue
            assert a[:2]==e[:2] and a[0]>0
            if cfg.get('normalize_features'):assert all(np.isfinite(ck[k]).all() for k in ('feature_mean','feature_std')) and (ck['feature_std']>0).all()
            weights.append(dict(code=c,run_id=m['run_id'],role=file.name,sha256=hashlib.sha256(b).hexdigest(),raw_sha256=a[2],
                   ema_sha256=e[2],param_count=a[0],matched_any_interrupted_raw=a[2] in prior[c] if c in prior else None))
    if save:
        assert len(data)==len(current) and all(r['train_events']>=3 for r in data)
        dest=PUB/'production';dest.mkdir(parents=True,exist_ok=True)
        tab(dest/'live.tsv',data);tab(dest/('intermediate-'+datetime.now().strftime('%H%M%S')+'.tsv'),weights)
        write(dest/'resources.json',dict(at=now(),**{k:v for k,v in check_free().items() if k!='at'}))
    for r in data:print(r['code'],r['run_id'],r['epoch'],r['val_epoch'],r['test_epoch'],r['process_mib'],r['median_recent_ordinary_s'])
    return data
if __name__=='__main__':live('--save' in sys.argv)
