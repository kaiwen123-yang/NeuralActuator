"""D54 external telemetry. The primary training process remains untouched."""
from common import *
from measure import nv,card,procs,check_free
import time,psutil,shutil,resource
def observe_new(cmd,cwd,root,env,baseline,mode,admission=None):
    assert not (root/'console.log').exists()
    initial=check_free()
    if mode=='diagnostic':assert set(procs())==set(baseline)|set(map(int,env.get('NA96_PEERS','').split()))
    assert initial['disk_free_gib']>45 and initial['anon_mib']<62000
    assert initial['free_mib']>float(env['XLA_CLIENT_MEM_FRACTION'])*initial['total_mib']+12000
    keys=['PYTHONPATH','NA96_EXPECTED_MJX','CUDA_VISIBLE_DEVICES','JAX_PLATFORMS','JAX_PLATFORM_NAME','JAX_COMPILATION_CACHE_DIR','XLA_FLAGS','XLA_PYTHON_CLIENT_ALLOCATOR','XLA_PYTHON_CLIENT_PREALLOCATE','XLA_CLIENT_MEM_FRACTION','CUDA_MPS_PIPE_DIRECTORY','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']
    write(root/'launch.json',dict(at=now(),cmd=cmd,affinity=sorted(os.sched_getaffinity(0)),
         env={k:env[k] for k in keys if k in env},resource=initial,baseline=baseline,mode=mode,cwd=str(cwd),
         git=git(KIT,'rev-parse','HEAD'),scripts={p.name:sha(p) for p in HERE.glob('*.py')}))
    start=time.monotonic(); peaks={}; samples=0
    libraries=set()
    with (root/'console.log').open('xb') as log,(root/'samples.tsv').open('x',buffering=1) as out:
        p=sp.Popen(cmd,cwd=cwd,stdout=log,stderr=sp.STDOUT,env=env)
        tree=psutil.Process(p.pid)
        write(root/'live.json',dict(pid=p.pid,at=now(),created=tree.create_time()))
        last=start;last_cpu=0
        while p.poll() is None:
            try:
                children=[tree]+tree.children(recursive=True)
                rss=cpu=0
                for child in children:
                    try:
                        rss+=child.memory_info().rss
                        t=child.cpu_times();cpu+=t.user+t.system
                    except psutil.NoSuchProcess:pass
                mypids={ch.pid for ch in children}
                if env.get('NA96_EXPECTED_MJX') and not libraries:
                    for child in children:
                        try:
                            for line in Path('/proc',str(child.pid),'maps').read_text().splitlines():
                                if '/libmujoco.so.' in line:libraries.add(Path(line.split()[-1]).name)
                        except (FileNotFoundError,ProcessLookupError):pass
                apps=procs()
                mb=lambda group:sum(v or 0 for k,v in apps.items() if k in group)/2**20
                # The supervisor holds its registration lock until the first
                # measured allocation. Existing tasks stay externally observed.
                if admission is not None and mb(mypids)>initial['total_mib']*float(env['XLA_CLIENT_MEM_FRACTION'])*.98:
                    admission(set(mypids)&set(apps))
                    admission=None
                phase=(root/'phase').read_text().strip() if (root/'phase').exists() else 'run'
                t=time.monotonic()
                cardmem=nv.nvmlDeviceGetMemoryInfo(card)
                util=nv.nvmlDeviceGetUtilizationRates(card)
                m=dict(card_mib=cardmem.used/2**20,process_mib=mb(mypids),gpu_pct=util.gpu,rss_mib=rss/2**20,
                    cpu_pct=max(0,100*(cpu-last_cpu)/max(.001,t-last)),cgroup_mib=int(Path('/sys/fs/cgroup/memory.current').read_text())/2**20,
                    compute_processes=len(apps),w1_mib=mb(set(baseline)),other_mib=mb(set(apps)-mypids-set(baseline)),
                    watts=nv.nvmlDeviceGetPowerUsage(card)/1000,mem_busy=util.memory,free_mib=cardmem.free/2**20)
                if not samples:print('unix_s','elapsed_s','phase',*m,sep='\t',file=out)
                print(round(time.time(),3),round(t-start,3),phase,*[round(v,2) for v in m.values()],sep='\t',file=out)
                for name in ('all',phase):
                    a=peaks.setdefault(name,{})
                    for k,v in m.items():
                        if k=='free_mib':a['min_free_mib']=min(a.get('min_free_mib',1e9),round(v,2))
                        else:a[k]=max(a.get(k,0),round(v,2))
                last_cpu=cpu;last=t;samples+=1
                if samples%30==0:write(root/'peak.json',peaks)
            except Exception as ex:
                with (root/'sampler-errors.log').open('a') as f:print(now(),str(ex),file=f)
            time.sleep(.2 if mode=='diagnostic' else 1)
        rc=p.wait()
    write(root/'peak.json',peaks)
    result=dict(exit_code=rc,elapsed_s=round(time.monotonic()-start,3),at=now(),samples=samples,peaks=peaks,after=check_free())
    if env.get('NA96_EXPECTED_MJX'):
        result['solver_library']=next(iter(libraries)) if len(libraries)==1 else None
        result['observed_mujoco_libraries']=sorted(libraries)
    write(root/'exit.json',result)
    return result
if __name__=='__main__':
    from preflight import link_inputs,attempt
    job=sys.argv[1]
    primary=int(sys.argv[2])
    dest=attempt(ROOT/'parallel',job)
    assert job in ('weight_all','force_sensor','no_load_no_gripper','no_load_with_gripper','lift_hold','pick_place')
    code=next(k for k,v in JOBS.items() if v[0]==job)
    if code in ('W1','S1'):assert read(STATE/(job+'.diagnostic.json'))['status']=='passed'
    source_ok()
    assert sha(SRC/'configs'/(job+'.yaml'))==read(PUBLIC/'r0/jobs.json')[code]['config_sha256']
    link_inputs(dest)
    print(dest,flush=True)
    res=observe_new([sys.executable,str(Path(__file__).with_name('diag.py')),job],dest,dest,dict(os.environ),[primary],'diagnostic')
    print(res,flush=True)
    sys.exit(res['exit_code'])
