"""Short matched paired measurement, only on a dedicated diagnostic service.
Fixed sensor inputs. Does not launch trainers, send signals or edit formal service settings.
"""
from common import *
import tempfile,os,sys,fcntl,statistics,time,socket,pickle
import numpy as np
from accel_driver import BASE,OUT,LIVE,check
from measure import procs,check_free
import wide_safety as safety
from importlib.metadata import version
SRC14=ROOT/'s1-investigation/mix14'
PREVIOUS=ROOT/'mix14/probe14-851q2igl'
REFERENCE=PUBLIC/'parallel/mix-20261214'
ORIGINAL=set(LIVE.values())|{68876}
N=32
BLOCKS=5

def client(d,fd,mode,lane):
    if mode=='mps':safety.require_diagnostic_service()
    else:assert mode=='direct' and not any(k.startswith('CUDA_MPS_') for k in os.environ)
    assert version('mujoco-mjx')==version('mujoco')=='3.10.0'
    import jax,jax.numpy as jnp,mujoco,mujoco.mjx as mjx
    jax.config.update('jax_enable_x64',True)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'RTX PRO 6000' in jax.devices()[0].device_kind
    sid=safety.registered() if mode=='mps' else None
    assert sid!=68876
    try:
        inp=read(SRC14/'input.json')
        assert sha(SRC14/'model.pkl')==inp['model_sha256'] and sha(SRC14/'inputs.npy')==inp['input_sha256']
        assert inp['input_sha256']==read(REFERENCE/'solver-direct.json')['fixture']['input_sha256']
        m=jax.device_put(pickle.loads((SRC14/'model.pkl').read_bytes()))
        x=jax.device_put(np.load(SRC14/'inputs.npy',allow_pickle=False))
        assert x.shape==(3,32,23) and x.dtype==jnp.float64
        def dynamics(v):
            data=mjx.make_data(m).replace(qpos=v[:6],qvel=v[6:12],qacc_warmstart=v[12:18],ctrl=v[18:])
            def step(_,state):return mjx.step(m,state)
            z=jax.lax.fori_loop(0,4,step,data)
            return jnp.sum(z.qpos**2)+jnp.sum(z.qvel**2),jnp.concatenate([z.qpos,z.qvel])
        run=jax.jit(jax.vmap(jax.vmap(jax.value_and_grad(dynamics,has_aux=True))))
        compiled=run.lower(x).compile()
        assert compiled.memory_analysis().temp_size_in_bytes<120*1024**2
        for i in range(3):jax.block_until_ready(compiled(x))
        s=socket.socket(fileno=fd);s.settimeout(150)
        s.sendall(b'r')
        times=[]
        for i in range(BLOCKS):
            assert s.recv(1)==b'g'
            a=time.monotonic()
            for k in range(N):result=jax.block_until_ready(compiled(x))
            b=time.monotonic();times.append([a,b]);s.sendall(b'd')
        (loss,z),grads=jax.device_get(result)
        assert all(np.isfinite(v).all() for v in [loss,z,grads])
        ref=np.load(PREVIOUS/'direct.npz',allow_pickle=False)
        delta={k:float(np.max(np.abs(q-ref[k]))) for k,q in [('states',z),('grads',grads),('loss',loss)]}
        assert all(np.allclose(q,ref[k],rtol=1e-10,atol=1e-12) for k,q in [('states',z),('grads',grads),('loss',loss)])
        assert 'libmujoco.so.3.10.0' in Path('/proc/self/maps').read_text()
        if sid:assert sid==safety.registered()
        write(d/(lane+'.json'),dict(pid=os.getpid(),gpu=jax.devices()[0].device_kind,mps=sid,solver=mujoco.__version__,x64=True,
            times=times,max_abs_delta=delta,input_sha256=inp['input_sha256']))
        s.sendall(b'v')
        assert s.recv(1)==b'e'
    finally:
        safety.synchronize()

def formal():
    env=dict(os.environ,CUDA_MPS_PIPE_DIRECTORY=str(ROOT/'wide-services/formal-1797012173/pipe'))
    def query(q):return sp.check_output(['nvidia-cuda-mps-control'],env=env,input=q+'\n',text=True).strip()
    assert query('get_server_list')=='68876' and query('get_server_status 68876')=='ACTIVE'
    assert set(query('get_client_list 68876').split())=={'68857','70067'}
    assert set(procs())==ORIGINAL
    return check('S1')

def measure(tag):
    import threading
    mode='mps' if tag.startswith('mps') else 'direct'
    _,budget=formal();assert budget['available_mib']-budget['reserve_mib']>=2300
    d=Path(tempfile.mkdtemp(prefix=tag+'-',dir=BASE))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',JAX_PLATFORMS='cuda',JAX_PLATFORM_NAME='gpu',XLA_CLIENT_MEM_FRACTION='0.002',
            XLA_PYTHON_CLIENT_PREALLOCATE='true',JAX_COMPILATION_CACHE_DIR=str(PREVIOUS/'cache'))
    assert not any(k.startswith('CUDA_MPS_') for k in env)
    svc=None
    if mode=='mps':
        svc=Path(tempfile.mkdtemp(prefix='pair14-diagnostic-',dir=ROOT/'wide-services'))
        (svc/'pipe').mkdir();(svc/'logs').mkdir()
        write(svc/'purpose.json',dict(purpose='diagnostics_only'))
        env.update(CUDA_MPS_PIPE_DIRECTORY=str(svc/'pipe'),CUDA_MPS_LOG_DIRECTORY=str(svc/'logs'),WIDE_DIAGNOSTICS_ONLY='1')
        sp.run(['nvidia-cuda-mps-control','-d'],env=env,check=True)
    def private(cmd):
        assert svc and svc.parent==ROOT/'wide-services' and svc.name.startswith('pair14-diagnostic-')
        assert env['CUDA_MPS_PIPE_DIRECTORY']==str(svc/'pipe') and read(svc/'purpose.json')['purpose']=='diagnostics_only'
        return sp.check_output(['nvidia-cuda-mps-control'],env=env,input=cmd+'\n',text=True).strip()
    socks=[];children=[];samples=[];stop=threading.Event()
    def sample():
        while not stop.is_set():
            used=procs()
            samples.append((sum(n or 0 for pid,n in used.items() if pid not in ORIGINAL)/2**20,check_free()['free_mib'],ORIGINAL<=set(used)))
            stop.wait(.12)
    recorder=threading.Thread(target=sample,daemon=True);recorder.start()
    try:
        for lane,cpus in [('A','94-97'),('B','98-101')]:
            p,q=socket.socketpair()
            p.settimeout(150);socks.append(p)
            with q,(d/(lane+'.log')).open('xb') as log:
                args=['taskset','-c',cpus,sys.executable,'-B','-u',str(BASE/'accel_pair.py'),'client',str(d),str(q.fileno()),mode,lane]
                children.append(sp.Popen(args,pass_fds=(q.fileno(),),env=env,cwd=d,stdout=log,stderr=sp.STDOUT))
        assert all(s.recv(1)==b'r' for s in socks)
        ids={j.pid for j in children};server=set()
        if svc:
            sid=int(private('get_server_list'));assert sid!=68876
            assert set(map(int,private('get_client_list '+str(sid)).split()))==ids;server={sid}
        assert set(procs())==ORIGINAL|ids|server
        for i in range(BLOCKS):
            assert check_free()['free_mib']>12000 and set(procs())==ORIGINAL|ids|server
            for s in socks:s.sendall(b'g')
            assert all(s.recv(1)==b'd' for s in socks)
        assert all(s.recv(1)==b'v' for s in socks)
        for s in socks:s.sendall(b'e')
    finally:
        for s in socks:s.close()
        rc=[p.wait() for p in children];stop.set();recorder.join()
        if svc:
            ids=private('get_server_list').split()
            assert all(s.isdigit() and int(s)!=68876 and not private('get_client_list '+s) for s in ids)
            private('quit')
    peak=max(t[0] for t in samples);low=min(t[1] for t in samples)
    assert rc==[0,0] and low>=12000 and peak<=budget['available_mib']-budget['reserve_mib'] and all(t[2] for t in samples)
    formal()
    a,b=[read(d/(f+'.json')) for f in ['A','B']]
    intervals=[]
    for av,bv in zip(a.pop('times'),b.pop('times'),strict=True):
        dt=max(av[1],bv[1])-min(av[0],bv[0])
        overlap=min(av[1],bv[1])-max(av[0],bv[0])
        assert overlap>0
        intervals.append(dict(wall_s=dt,completed_calls=2*N,calls_per_s=2*N/dt,start_skew_s=abs(av[0]-bv[0]),overlap_s=overlap))
    rate=statistics.median(x['calls_per_s'] for x in intervals)
    r=dict(at=now(),tag=tag,workers=[a,b],measured=intervals,median_calls_s=rate,additional_peak_mib=peak,min_free_mib=low,
        exit_codes=rc,formal_group_unchanged=True,diagnostic_only=True)
    write(OUT/(tag+'.json'),r)
    print(tag,rate,peak,low,flush=True)
    return rate

def main():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']==''
    with (BASE/'compiler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        names=('direct-A','mps-A','mps-B','direct-B')
        assert not any((OUT/(n+'.json')).exists() for n in names)
        rates={n:measure(n) for n in names}
        md=statistics.median(rates[k] for k in names if k.startswith('direct'))
        mm=statistics.median(rates[k] for k in names if k.startswith('mps'))
        write(OUT/'pair.json',dict(at=now(),rates=rates,direct=md,mps=mm,ratio=mm/md,blocks_per_mode=10,calls_per_block=64,
            fixture='Three S1 inputs, batch 32, 4 real MJX substeps, input derivative, x64',formal_training=False,
            complete_optimizer_qualification=False))
if __name__=='__main__':
    if len(sys.argv)>1:client(Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
    else:main()
