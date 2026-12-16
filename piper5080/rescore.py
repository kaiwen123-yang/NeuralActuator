"""Evaluate a local checkpoint without touching the optimizer or any robot."""
import argparse,json,pickle,os
from recordings import Split,config,ROOT,HERE,require,sha,dump,CONFIG,MANIFEST,REV
from engine import Engine,jax
from evaluate import raw_predictions,score_all,archive
from train import save_pred,snapshot_hash
import numpy as np

def score_checkpoint(e,path,name,selection,out,expected=None):
    file=path/name/(selection+'.pkl')
    raw=file.read_bytes()
    ck=pickle.loads(raw)
    import hashlib
    digest=hashlib.sha256(raw).hexdigest()
    meta=ck["identity"]
    require(meta["name"]==name and meta["dataset"]==MANIFEST and meta["source"]==REV,"model identity")
    require(meta['code']==snapshot_hash(),'source mismatch')
    if expected is not None:require(ck['epoch']==expected,'wrong epoch')
    split=Split(name,'test')
    statistics=Split(name,'train').normalize()
    require(all(np.array_equal(a,b) for a,b in zip(statistics,ck['normalization'])),'normalization')
    results={}
    for track in ['params','ema_params']:
        pred=raw_predictions(e,ck[track],statistics,split)
        results[track]=score_all(split,pred)
        save_pred(out/f'{name}_{selection}_{track}.npz',archive(split,pred))
        print(name,selection,ck['epoch'],track,results[track]['segmented']['mae'],flush=True)
    info=dict(selection=selection,source_epoch=ck['epoch'],checkpoint_sha256=digest,
              backend=jax.default_backend(),scores=results)
    dump(out/f'{name}_{selection}.json',info)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run');ap.add_argument('folder')
    ap.add_argument('keys',nargs='+')
    a=ap.parse_args()
    root=ROOT/a.run
    out=root/a.folder
    out.mkdir(exist_ok=False)
    e=Engine(config('fixed'))
    for name in CONFIG:
        for sel in a.keys:
            score_checkpoint(e,root,name,sel,out)
