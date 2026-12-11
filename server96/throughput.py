"""Isolated throughput experiment. Two W1-shaped probes and one S1 probe share MPS.
Only disposable diagnostic state is used. No task is claimed or marked complete."""
from common import *
import time,threading,statistics as st,re
from signals96 import Changes,CLOSE,MOVED,MODIFY
from parallel_measure import observe_new
from measure import procs
from preflight import attempt,link_inputs
from cohort import PROFILES,servers,client_ids
def child():
    global base
    # diag reads job from argv and imports the unchanged upstream module from cwd.
    base=Path(os.environ['BENCH_GROUP'])
    code=os.environ['BENCH_ID']
    import diag as d
    class End(Exception):pass
    class Windows:
        def __init__(self,it,*a,**kw):assert len(it)==100000
        def set_postfix(self,*a,**kw):pass
        def __iter__(self):
            for h,ep,n in [(128,1,22),(320,5001,6)]:
                d.phase(h)
                samples=0
                for i in range(40):
                    if (ep+i)%10==0:continue
                    t=time.time()
                    yield ep+i
                    end=time.time()
                    r=d.results[-1]
                    assert r['window']==h and r['x64'] and r['backend']=='gpu'
                    with open('timings.jsonl','a') as f:
                        print(json.dumps(dict(start=t,end=end,**r)),file=f)
                    if samples==0:
                        ch=Changes()
                        ch.add(base,MOVED|CLOSE)
                        write(base/(code+'-'+str(h)+'.ready'),dict(at=now()))
                        def ok():
                            if (base/'abort').exists():raise RuntimeError('another diagnostic failed')
                            return all((base/(c+'-'+str(h)+'.ready')).exists() for c in PROFILES)
                        while not ok():list(ch.take())
                    samples+=1
                    if samples>n:break
            raise End
    d.trainer.tqdm=Windows
    d.trainer.jax=d.JaxProxy()
    sys.argv=['train_actuator_diffsim.py','--train_config','configs/'+d.job+'.yaml','--seed','0',
              '--log_dir','diagnostic-logs','--model_out','diagnostic-outputs/params.pkl']
    try:d.trainer.main()
    except End:
        assert len(d.results)==30
        print('Finished diagnostic window timing')
    else:raise RuntimeError('Unexpected return')
def run(base,code,pid):
    try:
        job='force_sensor' if code=='S1' else 'weight_all'
        fraction,cpus=PROFILES[code]
        dest=base/code
        dest.mkdir()
        link_inputs(dest)
        env=dict(os.environ,BENCH_GROUP=str(base),BENCH_ID=code,
                 XLA_PYTHON_CLIENT_PREALLOCATE='true',XLA_CLIENT_MEM_FRACTION=str(fraction))
        cmd=['taskset','-c',cpus,sys.executable,'-B',str(Path(__file__).resolve()),job]
        result=observe_new(cmd,dest,dest,env,[pid],'timing')
        if result['exit_code']:raise RuntimeError('timing '+code)
    except BaseException:
        write(base/'abort',dict(at=now(),code=code))
        raise
def main():
    from concurrent.futures import ThreadPoolExecutor
    m=read(STATE/'jobs/W1.json')
    pid=int(sys.argv[1])
    assert m['status']=='training'
    server,=servers()
    assert not client_ids(server) and set(procs())=={pid,server}
    root=Path('runs')/m['run_id']
    def good():
        with (root/'console.log').open('rb') as f:
            f.seek(max(0,(root/'console.log').stat().st_size-60000))
            nums=re.findall(rb'\|\s*(\d+)/100000\s*\[',f.read())
            if not nums:return False
            i=int(nums[-1])
            return 1<=i%100<=42 and i<1850
    changes=Changes();changes.add(root,MODIFY|CLOSE|MOVED)
    while not good():
        if (root/'exit.json').exists():raise RuntimeError('primary finished')
        list(changes.take())
    source_ok()
    base=attempt(ROOT/'parallel','saturation')
    print(base,flush=True)
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(run,base,k,pid) for k in PROFILES]
        for job in jobs:job.result()
    print('All timing clients finished',now(),flush=True)
if __name__=='__main__':
    if 'BENCH_ID' in os.environ:child()
    else:main()
