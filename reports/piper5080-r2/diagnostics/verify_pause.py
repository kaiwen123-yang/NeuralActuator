"""Inspect locally produced trusted files after an explicitly requested pause. No trainer entry."""
import argparse
import fcntl
import json
import pickle
from pathlib import Path
import numpy as np
from recordings import ROOT, MANIFEST, require, sha, dump, CONFIG
from snapshot import read
from train import jax,snapshot_hash

def identical(a,b):
    return jax.tree.structure(a)==jax.tree.structure(b) and all(
        np.array_equal(x,y) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))

def verify(run,log,ep):
    job=ROOT/run
    out=Path(__file__).resolve().parent.parent
    require(jax.default_backend()=='cpu','CPU inspection only')
    require((ROOT/f'{log}.exit').read_text().strip()=='75','missing clean pause')
    pause=read(job/'PAUSE')
    require(pause['target_epoch']==ep and pause['run']==run,'pause target')
    checked=read(out/'recovery.json')
    result=dict(paused=True,requested_epoch=ep,zero_based=True,trainer_exit=75,lock_free=True,
                groups={},completed_budget_or_early_stop=False)
    # Shared nonblocking lock would fail if a trainer still held its exclusive lock.
    with (ROOT/'gpu.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        for name in CONFIG:
            p=job/name
            status=read(p/'status.json')
            require(not (p/'finish.json').exists() and not list(p.glob('*.writing')),'finished or partial')
            rows=[json.loads(l) for l in (p/'steps.jsonl').read_text().splitlines()]
            require([r['epoch'] for r in rows]==list(range(ep+1)) and status['epoch']==ep and not status['stopped'],'unexpected last update')
            require([r['epoch']for r in rows if 'test' in r]==list(range(100,ep+1,100)),'missing evaluation')
            require(status['next_epoch']==ep+1 and checked[name]['next_epoch']==ep+1,'unexpected destination')
            require(checked[name]['seed_replay'] and checked[name]['finite'] and checked[name]['sha256']==sha(p/'resume.pkl'),'not the verified restore point')
            with (p/'resume.pkl').open('rb') as f0:resume=pickle.load(f0)
            require(resume['next']==ep+1 and resume['meta']['dataset']==MANIFEST and resume['meta']['code']==snapshot_hash(),'model identity')
            for tag in ('last',f'at_{ep:06d}'):
                with (p/(tag+'.pkl')).open('rb') as f0:ck=pickle.load(f0)
                require(ck['identity']==resume['meta'] and ck['epoch']==ep,'snapshot identity')
                require(identical(ck['params'],resume['state'][0]) and identical(ck['ema_params'],resume['state'][2]),'weight mismatch')
            test=read(p/f'test_{ep:06d}.json')
            require(test['epoch']==ep,'expected evaluation')
            hashes={z:sha(p/z) for z in ['resume.pkl','last.pkl',f'at_{ep:06d}.pkl',f'at_{ep:06d}.npz','best_train.pkl','best_val.pkl','best_test.pkl']}
            score=test['scores']['segmented']
            result['groups'][name]=dict(last_epoch=ep,updates=len(rows),next_epoch=ep+1,
                ended_at=status['stamp'],resume_matches_raw_and_ema_snapshots=True,seed_replay=True,passed=test['pass_all'],
                hash_sha256=hashes,best_epoch={k:a[1] for k,a in status['best'].items()},
                arm_deg=score['mean_arm_deg'],slide_mm=score['mae'][6],
                grad_clipped=sum(r['grad_norm']>1 for r in rows),fallbacks=sum(r['fallbacks']for r in rows))
    dump(out/'pause.json',result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run');p.add_argument('log');p.add_argument('epoch',type=int)
    a=p.parse_args()
    verify(a.run,a.log,a.epoch)
