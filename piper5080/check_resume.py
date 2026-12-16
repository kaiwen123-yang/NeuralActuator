"""Read an atomic job checkpoint, replay only RNG indexing, never modify the job."""
from pathlib import Path
import sys,json,pickle,hashlib
import numpy as np
from engine import jax
from recordings import Split,config,ROOT,HERE,dump,require,CONFIG,MANIFEST
from train import horizon,snapshot_hash

def test(name,run):
    file=ROOT/run/name/'resume.pkl'
    raw=file.read_bytes()
    c=pickle.loads(raw)
    require(c['meta']['dataset']==MANIFEST and c['meta']['code']==snapshot_hash(),'provenance')
    cfg=config(name)
    train,val=Split(name,'train'),Split(name,'validation')
    numpy_rng=np.random.default_rng(0)
    key,_=jax.random.split(jax.random.PRNGKey(0))
    for i in range(c['next']):
        train.draw(numpy_rng,horizon(cfg,i))
        key,_=jax.random.split(key)
        if i%10==0:
            val.draw(numpy_rng,256)
            key,_=jax.random.split(key)
    require(numpy_rng.bit_generator.state==c['random'] and np.array_equal(key,c['key']),'random state')
    p,o,e=c['state']
    require(all(np.isfinite(v).all() for v in jax.tree.leaves((p,o,e))),'optimizer state')
    require(jax.tree.structure(p)==jax.tree.structure(e),'EMA layout')
    leaves=[int(x) for x in jax.tree.leaves(o) if np.issubdtype(np.asarray(x).dtype,np.integer) and np.ndim(x)==0]
    require(leaves.count(c['next'])>=2,'optimizer count and schedule')
    return dict(next_epoch=c['next'],sha256=hashlib.sha256(raw).hexdigest(),seed_replay=True,
                finite=True,optimizer_counters=leaves,checkpoint_bytes=len(raw))

if __name__=='__main__':
    results={n:test(n,sys.argv[1]) for n in CONFIG}
    print(results)
    dump(HERE.parent/'reports/piper5080-r2/recovery.json',results)
