"""List contiguous segments for the 17 ms view. No stitching or padding."""
from pathlib import Path
import numpy as np,csv,json
def contiguous(x):
    ok=x["valid"]
    cuts=np.flatnonzero(np.diff(x['t_ns'])!=17_000_000)+1
    block=np.flatnonzero(np.diff(x['block'])!=0)+1
    transitions=np.flatnonzero(np.diff(ok.astype(np.int16))!=0)+1
    edges=np.unique(np.r_[0,cuts,block,transitions,len(ok)])
    return [(int(i),int(j)) for i,j in zip(edges,edges[1:]) if ok[i] and j>i]

def audit(root,output=None):
    trials=[];segments=[];horizons=(100,128,192,256,300,600)
    for item in sorted(root.glob('*/*/metadata.json')):
        row=json.loads(item.read_text())
        with np.load(item.with_name('nad17.npz'),allow_pickle=False) as x:
            ranges=contiguous(x)
            assert sum(j-i for i,j in ranges)==row["rows17"]
            assert sum(max(0,j-i-9)for i,j in ranges)==len(x["history9_next"])
            for i,j in ranges:
                segments.append(dict(id=row['id'],split=row['split'],start_inclusive=i,end_exclusive=j,n=j-i))
            usable=sum(j-i for i,j in ranges)
            longest=max(j-i for i,j in ranges)
            t=dict(id=row["id"],family=row["family"],split=row["split"],usable=usable,segments=len(ranges),longest=longest)
            # For T future states need T+9 rows: 8 past, current and T targets.
            for n in horizons:
                t['possible_'+str(n)]=sum(max(0,j-i-8-n) for i,j in ranges)
            trials.append(t)
    if output:
        for name,rows in (("rollout_counts.tsv",trials),("segments17.tsv",segments)):
            with (output/name).open("x",newline="")as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    summary={s:dict(trajectories=sum(s=="all" or t["split"]==s for t in trials),
              **{str(n):int(sum(t['possible_'+str(n)]>0 for t in trials if s=="all" or t["split"]==s)) for n in horizons})
              for s in ("all","train","validation","test")}
    if output:
        with (output/'horizon_coverage.json').open('x')as f:json.dump(summary,f,indent=2)
    return summary
if __name__=='__main__':
    import sys
    print(audit(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None))
