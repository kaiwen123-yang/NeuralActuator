"""Read all 11 author payloads only after release hash verification."""
from common import *
import pickle,numpy as np
def walk(node,path=()):
    if hasattr(node,'items'):
        for k,v in sorted(node.items()):yield from walk(v,path+(str(k),))
    else:
        a=np.asarray(node)
        assert a.size and np.isfinite(a).all()
        yield '/'.join(path),a
def summarize(params):
    arrays=list(walk(params))
    layout=[(k,a.shape,str(a.dtype)) for k,a in arrays]
    return (sum(a.size for _,a in arrays),hashobj(layout),
            hashobj([(k,hashlib.sha256(a.tobytes()).hexdigest()) for k,a in arrays]))
def run():
    rows=[]
    for line in (KIT/'weights.sha256').read_text().splitlines():
        h,n=line.split()
        b=(ROOT/'assets'/n).read_bytes()
        assert hashlib.sha256(b).hexdigest()==h
        payload=pickle.loads(b)
        raw,ema=[summarize(payload[k]) for k in ('params','ema_params')]
        assert raw[:2]==ema[:2]
        norm=not n.startswith('franka')
        dim=42 if n.startswith('so101') else 36
        if norm:
            a,c=[np.asarray(payload[k]) for k in ('feature_mean','feature_std')]
            assert a.size==c.size==dim and np.isfinite(a).all() and np.isfinite(c).all() and (c>0).all()
        else:assert not {'feature_mean','feature_std'}.intersection(payload)
        rows.append(dict(name=n,parameters=raw[0],finite=True,layout_sha256=raw[1],params_sha256=raw[2],
                         ema_params_sha256=ema[2],normalization_dimension=dim if norm else None))
    assert len(rows)==11
    tab(PUBLIC/'r0/weight_contents.tsv',rows)
    print('Finite parameters, EMA structures and applicable normalization verified:',len(rows))
if __name__=='__main__':run()
