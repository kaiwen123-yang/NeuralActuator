"""Summarize CPU rescoring and GPU/CPU drift on identical test starts."""
from pathlib import Path
import argparse,json
import numpy as np
from recordings import Split,ROOT,require,sha,dump,CONFIG
from snapshot import read
from evaluate import SCALE

HERE=Path(__file__).resolve().parent
def compare(root,mode,ep):
    dst=root/f'comparison{ep}'
    tag=f'at_{ep:06d}'
    m=root/mode
    raw=read(dst/f'{mode}_{tag}.json')
    best=read(dst/f'{mode}_best_val.json')
    require(raw['backend']==best['backend']=='cpu','CPU required')
    require(raw['source_epoch']==ep and sha(m/(tag+'.pkl'))==raw['checkpoint_sha256'],'identity')
    ds=Split(mode,'test')
    diff=[]
    with np.load(m/(tag+'.npz'),allow_pickle=False) as g,np.load(dst/f'{mode}_{tag}_params.npz',allow_pickle=False) as c:
        for tr in ds.items:
            key=tr['id']
            require(np.array_equal(g[key+'_start'],c[key+'_start']),'starts')
            x,y=g[key+'_q'],c[key+'_q']
            require(np.array_equal(np.isfinite(x),np.isfinite(y)),'finite coverage')
            for a,b in tr['segs']:
                if b-a>1:diff.append(np.abs(x[a+1:b]-y[a+1:b])*SCALE)
    growth={}
    for k in (1,10,100,300,600):
        pairs=np.array([a[k-1] for a in diff if len(a)>=k])
        growth[str(k)]=dict(segments=len(pairs),mean_arm_backend_delta_deg=pairs[:,:6].mean(),finger_backend_delta_mm=pairs[:,6].mean())
    scores={}
    for item in (raw,best):
        row=dict(epoch=item['source_epoch'],checkpoint_sha256=item['checkpoint_sha256'])
        for key,full in item['scores'].items():
            s=full['segmented']
            row[key]=dict(arm_deg=s['mean_arm_deg'],finger_mm=s['mae'][6],worst_task_arm_deg=s['worst_arm_deg'])
        scores[item['selection']]=row
    return dict(cpu_scores=scores,equal_segment_backend_deltas=growth)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run');ap.add_argument('epoch',type=int);a=ap.parse_args()
    result={g:compare(ROOT/a.run,g,a.epoch)for g in CONFIG}
    dump(HERE/f'independent_{a.epoch:06d}.json',result)
    print(json.dumps(result,indent=2))
