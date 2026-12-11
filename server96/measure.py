"""Observe a process tree externally. NVML PIDs can be in the host namespace."""
from common import *
import psutil, time, shutil, traceback
import pynvml as nv
nv.nvmlInit()
card=nv.nvmlDeviceGetHandleByIndex(0)
cg=Path('/sys/fs/cgroup')
def procs():
    return {p.pid:p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(card)}
def check_free():
    mem=nv.nvmlDeviceGetMemoryInfo(card)
    cpu_stat={k:int(v) for k,v in (l.split() for l in (cg/'memory.stat').read_text().splitlines())}
    return dict(at=now(),gpu=nv.nvmlDeviceGetName(card),driver=nv.nvmlSystemGetDriverVersion(),
         compute_capability=nv.nvmlDeviceGetCudaComputeCapability(card),gpu_process_count=len(procs()),
         total_mib=mem.total/2**20,free_mib=mem.free/2**20,cpu_max=(cg/'cpu.max').read_text().strip(),
         memory_max=int((cg/'memory.max').read_text()),anon_mib=cpu_stat['anon']/2**20,
         cgroup_memory_events=(cg/'memory.events').read_text(),disk_free_gib=shutil.disk_usage(ROOT).free/2**30)
def wait_idle():
    while True:
        d=check_free()
        assert 'RTX PRO 6000' in d['gpu'] and d['total_mib']>95000
        if not d['gpu_process_count'] and d['free_mib']>d['total_mib']*.94 and d['anon_mib']<80000 and d['disk_free_gib']>20:
            return d
        print(now(),'Waiting for available GPU, RAM and disk',d,flush=True)
        time.sleep(60)

def observe(cmd,cwd,dest,diagnostic=False):
    dest.mkdir(exist_ok=True,parents=True)
    if os.environ.get('NA96_COHORT'):
        from cohort import observe_lane
        assert not diagnostic
        return observe_lane(cmd,cwd,dest)
    initial=wait_idle()
    write(dest/'launch.json',dict(at=now(),resource=initial,env=env_info(),cwd=str(cwd),cmd=cmd,
        git=git(KIT,'rev-parse','HEAD'),scripts={p.name:sha(p) for p in HERE.glob('*.py')}))
    start=time.monotonic()
    peak={}; ident=None; last_t=start; last_cpu=0; samples=0
    with (dest/'console.log').open('xb') as log, (dest/'samples.tsv').open('x',buffering=1) as out:
        p=sp.Popen(cmd,cwd=cwd,stdout=log,stderr=sp.STDOUT)
        root=psutil.Process(p.pid)
        print('started',p.pid,now(),cmd)
        while p.poll() is None:
            try:
                tree=[root]+root.children(recursive=True)
                rss=cpu=0
                for ch in tree:
                    try:
                        rss+=ch.memory_info().rss
                        times=ch.cpu_times()
                        cpu+=times.user+times.system
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                mem=nv.nvmlDeviceGetMemoryInfo(card)
                usage=nv.nvmlDeviceGetUtilizationRates(card)
                apps=procs()
                if ident is None and len(apps)==1:ident=next(iter(apps))
                pmem=apps.get(ident)
                ts=time.monotonic()
                phase=(dest/'phase').read_text().strip() if diagnostic and (dest/'phase').is_file() else 'run'
                m=dict(card_mib=mem.used/2**20,process_mib=pmem/2**20 if pmem and 0<pmem<=mem.total else 0,
                       gpu_pct=usage.gpu,rss_mib=rss/2**20,cpu_pct=max(0,100*(cpu-last_cpu)/max(.001,ts-last_t)),
                       cgroup_mib=int((cg/'memory.current').read_text())/2**20,compute_processes=len(apps))
                if not samples:print('unix_s','elapsed_s','phase',*m,sep='\t',file=out)
                print(round(time.time(),3),round(ts-start,3),phase,*[round(x,2) for x in m.values()],sep='\t',file=out)
                for tag in ('all',phase):
                    a=peak.setdefault(tag,{})
                    for k,x in m.items():a[k]=max(a.get(k,0),round(x,2))
                if samples%20==0:write(dest/'peak.json',peak)
                last_t=ts;last_cpu=cpu;samples+=1
            except Exception:
                with (dest/'sampler-errors.log').open('a') as f:traceback.print_exc(file=f)
            time.sleep(.1 if diagnostic else 1)
        rc=p.wait()
    write(dest/'peak.json',peak)
    result=dict(exit_code=rc,elapsed_s=round(time.monotonic()-start,3),at=now(),samples=samples,peaks=peak,after=check_free())
    write(dest/'exit.json',result)
    return result
