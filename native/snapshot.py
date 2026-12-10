"""Read a training snapshot from a named chain with the matching TensorBoard, process and board samples."""
import sys, json, csv
from pathlib import Path
import pandas as pd
from follow import R, REPORT, progress, scope_plot, current
from eval_chain import JOBS
from inventory import save
current()
scope_plot()
chain,job=sys.argv[1:]
assert job in JOBS[chain]
q,=R.glob('queue-*')
dst=REPORT/'r2'/job
progress.snapshot(q,chain,job,dst)
a=pd.read_table(R/'native-process.tsv')
v=a[a.job==job].dropna()
assert not v.empty
stats=dict(job=job,samples=len(v),start=v.time.iloc[0],latest=v.time.iloc[-1],
    gpu_peak_MiB=int(v.process_gpu_MiB.max()),rss_peak_MiB=int(v.rss_MiB.max()),
    minimum_available_ram_MiB=int(v.available_ram_MiB.min()),minimum_free_swap_MiB=int(v.swap_free_MiB.min()))
save(dst/'process.json',stats)
v.iloc[::max(1,(len(v)+2499)//2500)].to_csv(dst/'process.tsv',sep='\t',index=False)
print(stats)
