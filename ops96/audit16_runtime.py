"""Finite passive sample during four production jobs. No CUDA client, tracing, process changes or timer jobs."""
from audit16_capture import *
from measure import nv,card,procs,cg,check_free
from eval15_driver import LIVE,check
from statistics import mean
import psutil,time
def cpu():
    return {k:int(v) for k,v in (s.split() for s in (cg/'cpu.stat').read_text().splitlines())}
def threads(pid):
    out={}
    for p in Path('/proc',str(pid),'task').iterdir():
        try:out[int(p.name)]=[int(k) for k in (p/'schedstat').read_text().split()[:2]]
        except FileNotFoundError:pass
    return out
def run():
    check()
    before=check_free()
    tc=cpu();pp={c:psutil.Process(pid) for c,pid in LIVE.items()}
    orig={c:(q.cpu_times(),threads(q.pid),q.io_counters(),q.cpu_affinity()) for c,q in pp.items()}
    start=time.monotonic();rows=[]
    for i in range(61):
        assert set(procs())==set(LIVE.values())|{68876}
        u=nv.nvmlDeviceGetUtilizationRates(card);mem=nv.nvmlDeviceGetMemoryInfo(card)
        rows.append(dict(at=now(),gpu_pct=u.gpu,memory_pct=u.memory,free_mib=mem.free/2**20,
             power=nv.nvmlDeviceGetPowerUsage(card)/1000,clock=nv.nvmlDeviceGetClockInfo(card,nv.NVML_CLOCK_SM),
             throttle=int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(card)),
             temp=nv.nvmlDeviceGetTemperature(card,nv.NVML_TEMPERATURE_GPU)))
        if i<60:time.sleep(1)
    elapsed=time.monotonic()-start
    res=[]
    for c,q in pp.items():
        prev,old,io,aff=orig[c]
        assert q.cpu_affinity()==aff
        th=threads(q.pid);d=[(th[k][0]-j[0],th[k][1]-j[1]) for k,j in old.items() if k in th]
        t=q.cpu_times()
        res.append(dict(code=c,pid=q.pid,active_cores=(t.user+t.system-prev.user-prev.system)/elapsed,
            allowed=len(aff),thread_cpu_s=sum(r for r,w in d)/1e9,most_active_cpu_s=max(r for r,w in d)/1e9,
            runnable_wait_s=sum(w for r,w in d)/1e9,read_bytes=q.io_counters().read_bytes-io.read_bytes,
            write_bytes=q.io_counters().write_bytes-io.write_bytes))
    delta={k:v-tc[k] for k,v in cpu().items() if k in tc}
    check()
    tab(OUT/'runtime-samples.tsv',rows);tab(OUT/'runtime-threads.tsv',res)
    report=dict(start=rows[0]['at'],end=rows[-1]['at'],wall_s=elapsed,cgroup=delta,cgroup_cores=delta['usage_usec']/1e6/elapsed,
        before=before,pids=LIVE,observations=len(rows),power_w=mean(r['power'] for r in rows),clock_mhz=mean(r['clock'] for r in rows),
        gpu_mean=mean(r['gpu_pct'] for r in rows),memory_mean=mean(r['memory_pct'] for r in rows),peak_c=max(r['temp'] for r in rows),
        event_masks=sorted(set(r['throttle'] for r in rows)))
    write(OUT/'runtime.json',report);print(report['cgroup_cores'],delta.get('nr_throttled'),report['gpu_mean'],report['power_w'],report['event_masks'])
if __name__=='__main__':run()
