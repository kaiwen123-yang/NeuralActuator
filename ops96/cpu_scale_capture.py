"""Capture one extra synchronized CPU result and compare its leaves locally."""
import cpu_scale as c
import numpy as np
from common import *
import jax
class Done(Exception):pass
original=c.fingerprint
n=len(os.sched_getaffinity(0))
prior=read(c.base/('cores-p1a-'+str(n))/'U1/scaling.json')
def capture(tree):
    h=original(tree)
    if len(tree)==2:
        assert h==prior['input_sha256']
        return h
    assert h==prior['calls'][0]['output_sha256']
    st,loss,aux,ema=tree
    parts={'params':st.params,'optimizer':st.opt_state,'counter':st.step,'loss':loss,'aux':aux,'ema':ema}
    for k,p in parts.items():
        np.savez(c.work/(k+'.npz'),*map(np.asarray,jax.tree.leaves(p)))
    write(c.work/'matched.json',dict(verified=True,cores=n,output_sha256=h))
    print('reproduced',n,h,flush=True)
    raise Done
c.fingerprint=capture
try:c.measure()
except Done:pass
else:raise AssertionError('missing CPU output')
