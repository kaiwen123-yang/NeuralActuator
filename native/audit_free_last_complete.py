"""Provide optional last-complete-command indices, keeping all original masks intact."""
import numpy as np
from pathlib import Path
import os,json,csv
from audit_free_horizons import contiguous


def index_view(z):
    t=z['t_ns']
    s=z['arm_submitted_ns']
    g=z['grip_submitted_ns']
    a=np.searchsorted(s,t,'right')-1
    b=np.searchsorted(g,t,'right')-1
    available=(a>=0)&(b>=0)&(t<=s[-1]) & (t-s[np.maximum(a,0)]<=75_000_000)&(t-g[np.maximum(b,0)]<=60_000_000_000)
    good=z['valid']
    if not (available[good].all() and np.array_equal(z['arm_source_row'][good],a[good])
            and np.array_equal(z['grip_source_row'][good],b[good])):
        raise ValueError('alignment mismatch')
    # A second command may already be in transit at these instants. Never
    # treat an in-progress setpoint as fully applied. No sensor interpolation.
    inflight=available & ~good
    assert (s[a[available]]<=t[available]).all() and (g[b[available]]<=t[available]).all()
    return dict(arm_index=np.where(available,a,-1),grip_index=np.where(available,b,-1),
                available=available,in_flight=inflight)


def audit(directory,out=None):
    table=[]
    for p in sorted(directory.glob('*/*/metadata.json')):
        row=json.loads(p.read_text())
        with np.load(p.with_name("nad17.npz"),allow_pickle=False) as z:
            m=index_view(z)
            runs=contiguous(dict(t_ns=z['t_ns'],valid=m['available'],block=z['block']))
            instants=int(m['available'].sum())
            mixed=int(m['in_flight'].sum())
            if out is not None:
                with p.with_name("last_complete.npz").open('xb') as f:
                    np.savez_compressed(f,**m,segments=np.array(runs))
            table.append(dict(id=row['id'],family=row['family'],split=row['split'],rows=instants,
                              in_flight=mixed,longest=max(j-i for i,j in runs),
                              **{"length_"+str(length):sum(max(0,j-i-length-8) for i,j in runs)
                                 for length in [100,128,192,256,300,600]}))
    if out is not None:
        with (out/'last_complete_counts.tsv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]),delimiter='\t',lineterminator='\n')
            w.writeheader();w.writerows(table)
    summary={key:{str(n):sum(t['longest']>=n+9 for t in table if key=='all' or t['split']==key) for n in [100,128,192,256,300,600]} for key in ('all','train','validation','test')}
    summary.update(total_rows=sum(t['rows'] for t in table),in_flight=sum(t['in_flight'] for t in table))
    if out is not None:
        with (out/'last_complete_coverage.json').open('x') as f:json.dump(summary,f,indent=2)
    return summary
if __name__=="__main__":
    import sys
    root=Path(sys.argv[1])
    print(audit(root,root if '--save' in sys.argv else None))
