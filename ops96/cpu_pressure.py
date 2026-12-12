"""Low-priority /proc samples only. No process attachment or signals."""
from common import *
import psutil,time
from statistics import mean,median
from measure import procs
PID={'W1':41479,'F1':68857,'F2':69057,'P1':159394,'U1':166501,'U2':70067}
def cpu():
    return {k:int(v) for k,v in (x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())}
def sample():
    fb=read(PUBLIC/'parallel/mixing-20261212/feedback.json')
    ids=procs();assert set(PID.values())<=set(ids) and os.getpid() not in ids
    arr={}
    for c,p in PID.items():
        proc=psutil.Process(p)
        assert Path(proc.cwd())==ROOT/read(STATE/'jobs'/(c+'.json'))['training_path']
        threads=proc.threads()
        stats=list(map(int,Path('/proc',str(p),'task',str(p),'schedstat').read_text().split()))
        arr[c]=dict(run_id=fb['tracks'][c]['run'],epoch=fb['tracks'][c]['epoch'],
             window=fb['tracks'][c]['horizon'],num_cpus=len(proc.cpu_affinity()),
             run_ns=stats[0],wait_ns=stats[1],switches=stats[2],threads={v.id:(v.user_time,v.system_time) for v in threads})
    return time.monotonic(),cpu(),arr
def difference(before,after):
    a,u,x=before;b,v,y=after;span=b-a
    out=[]
    for c,p in PID.items():
        f=x[c];g=y[c]
        assert f['run_id']==g['run_id'] and f['num_cpus']==g['num_cpus'] and f['window']==g['window']
        delta={t:sum(g['threads'][t])-sum(r) for t,r in f['threads'].items() if t in g['threads']}
        assert max(delta,key=delta.get)==p
        main_cpu=(g['run_ns']-f['run_ns'])*1e-9
        wait=(g['wait_ns']-f['wait_ns'])*1e-9
        out.append(dict(code=c,pid=p,run_id=g['run_id'],allowed_cpus=g['num_cpus'],steps=g['window'],
          epoch_start=f['epoch'],epoch_end=g['epoch'],main_cpu_s=round(main_cpu,5),main_runqueue_wait_ms=round(wait*1000,4),
          main_runqueue_pct=round(wait*100/span,6),cpu_cores=round(sum(delta.values())/span,5),
          main_thread_share_pct=round(delta[p]/sum(delta.values())*100,4),schedule_count=g['switches']-f['switches']))
    return dict(at=now(),seconds=round(span,4),cgroup_cores=round((v['usage_usec']-u['usage_usec'])*1e-6/span,3),
                throttled_periods=v['nr_throttled']-u['nr_throttled'],owners=out)
def observe():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    start=sample();time.sleep(60)
    print(json.dumps(difference(start,sample()),allow_nan=False))
if __name__=='__main__':observe()
