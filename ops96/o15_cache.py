"""Validate actual native JAX key for this new private cache. Only supply missing windows."""
from accel_deliver import compare,mapping,copy_absent
from common import *
import os
def deliver(tag):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and not sys.flags.optimize
    assert tag in ('O1-boundaries-20261215','O1-guard-20261215','O1-resource-20261215')
    folder=ROOT/'backfill-mjx310/probes'/tag
    path=folder/'cache'
    proof=compare('O1')
    assert path.is_dir() and path.resolve()==path
    rows=[]
    for src,dest,row in mapping('O1',path,proof):
        h=row.get('window',row.get('horizon'))
        assert h in [128,256,320]
        if tag=='O1-boundaries-20261215' and h==128:continue
        copied=copy_absent(src,dest,row['sha256'])
        assert sha(dest)==sha(src)==row['sha256']
        rows.append(dict(horizon=h,cache_key=dest.name,sha256=sha(dest),added=copied,build_s=row['compile_or_load_s']))
    print(rows)
    write(PUBLIC/'parallel/o1-20261215'/(tag+'-cache.json'),dict(at=now(),files=rows,formal_credit=False))
if __name__=='__main__':deliver(sys.argv[1])
