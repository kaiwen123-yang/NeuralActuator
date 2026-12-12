"""Report only aggregate numerical differences. No arrays leave D54."""
from common import *
import numpy as np
def compare():
    base=ROOT/'gradient-audit-20261212'
    dirs=[base/('cores-recheck-'+str(n))/'U1' for n in [4,12]]
    for d in dirs:assert read(d/'matched.json')['verified']
    rows=[]
    for name in ['params','ema','optimizer','counter','loss','aux']:
        total=changed=0;max_abs=0.;sq=0.
        with np.load(dirs[0]/(name+'.npz'),allow_pickle=False) as a, np.load(dirs[1]/(name+'.npz'),allow_pickle=False) as b:
            assert a.files==b.files
            for key in a.files:
                x,y=a[key],b[key]
                assert x.shape==y.shape and x.dtype==y.dtype
                assert np.isfinite(x).all() and np.isfinite(y).all()
                diff=x.astype(float)-y.astype(float)
                total+=x.size
                changed+=int(np.sum(x!=y))
                max_abs=max(max_abs,float(np.abs(diff).max(initial=0)))
                sq+=float(np.sum(diff**2))
        rows.append(dict(component=name,scalars=total,unequal=changed,max_absolute_difference=max_abs,rmse=(sq/total)**.5))
    print(json.dumps(rows,allow_nan=False))
if __name__=='__main__':compare()
