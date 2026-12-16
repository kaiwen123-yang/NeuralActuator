"""Compare the diagnostic pilot and rerun on matched saved predictions, without model loading."""
import json, argparse
from pathlib import Path
import numpy as np
from recordings import ROOT,Split,require,sha,dump,MANIFEST
from evaluate import SCALE
from snapshot import table, read
HERE=Path(__file__).resolve().parent
def compare(mode,ep,rows):
    r1=ROOT.parent/'private/primary01'/mode
    r2=ROOT/'primary02'/mode
    paths=[r1,r2]
    meta=[read(p/'identity.json')for p in paths]
    for k in ('train','validation','test','name','dataset','source','seed','params'):
        require(meta[0][k]==meta[1][k],'identity mismatch '+k)
    require(meta[1]['dataset']==MANIFEST,'dataset')
    ds=Split(mode,'test')
    tag=f'at_{ep:06d}.npz'
    test=[read(p/f'test_{ep:06d}.json')['scores']['segmented'] for p in paths]
    results={'predictions_sha256':[sha(p/tag) for p in paths],'files':len(ds.items)}
    with np.load(r1/tag,allow_pickle=False) as a,np.load(r2/tag,allow_pickle=False) as b:
        for t in ds.items:
            rid=t['id']
            ka,kb=rid+'_q',rid+'_start'
            require(np.array_equal(a[kb],b[kb]),'start markers')
            start=a[kb]
            require(np.array_equal(a[ka][start],b[ka][start]),'start states')
            masks=[np.isfinite(z[ka]).all(1)&~start for z in (a,b)]
            require(np.array_equal(*masks),'valid steps')
            m=masks[0]
            old,new=[np.mean(abs(z[ka][m]-t['state'][m])*SCALE,axis=0) for z in (a,b)]
            for d,x in zip(test,[old,new]):
                task=d['tasks'][rid]
                require(task['n']==m.sum() and np.allclose(task['mae'],x,atol=1e-10,rtol=1e-10),'scores')
            rows.append(dict(group=mode,trial=rid,epoch=ep,steps=int(m.sum()),
                         pilot_deg=old[:6].mean(),rerun_deg=new[:6].mean(),change_deg=(new-old)[:6].mean(),
                         pilot_mm=old[6],rerun_mm=new[6],change_mm=new[6]-old[6]))
    sel=[r for r in rows if r['group']==mode]
    results['rerun_lower_arm_count']=sum(int(r['change_deg']<0) for r in sel)
    results['rerun_lower_finger_count']=sum(int(r['change_mm']<0) for r in sel)
    for name,p,g in zip(['pilot','rerun'],paths,test):
        trace=[json.loads(q)for q in (p/'steps.jsonl').read_text().splitlines()[:ep+1]]
        require([q['epoch'] for q in trace]==list(range(ep+1)),'updates')
        results[name]=dict(arm_deg=g['mean_arm_deg'],finger_mm=g['mae'][6],worst_task_arm_deg=g['worst_arm_deg'],
            worst_task_finger_mm=g['worst_slide_mm'],num_grad_clipped=sum(q['grad_norm']>1 for q in trace),
            nonfinite_replacements=sum(q['fallbacks'] for q in trace),median_grad_norm=float(np.median([q['grad_norm']for q in trace])))
    return results

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('epoch',type=int)
    args=ap.parse_args()
    rows=[]
    results={k:compare(k,args.epoch,rows) for k in ('fixed','moving')}
    table(HERE/f'paired_{args.epoch:06d}.tsv',rows)
    dump(HERE/f'paired_{args.epoch:06d}.json',results)
    print(json.dumps(results,indent=2))
