"""Isolated S1 solver check. Never joins, signals or reconfigures a formal MPS service."""
from common import *
import os,sys,time,statistics,pickle,tempfile,fcntl
import numpy as np
import wide_safety as safety
from measure import procs,check_free
from importlib.metadata import version
BASE=ROOT/'mix14'
PUB=PUBLIC/'parallel/mix-20261214'
SRC14=ROOT/'s1-investigation/mix14'
GROUP={68857,69057,70067,166501,336007,373606,68876}
def client(d,mode):
    if mode=='mps':safety.require_diagnostic_service()
    else:assert not any(k.startswith('CUDA_MPS_') for k in os.environ)
    assert version('mujoco-mjx')==version('mujoco')=='3.10.0'
    import jax,jax.numpy as jnp,mujoco,mujoco.mjx as mjx
    jax.config.update('jax_enable_x64',True)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'RTX PRO 6000' in jax.devices()[0].device_kind
    sid=safety.registered() if mode=='mps' else None
    assert sid!=68876
    try:
        inp=read(SRC14/'input.json')
        assert sha(SRC14/'model.pkl')==inp['model_sha256'] and sha(SRC14/'inputs.npy')==inp['input_sha256']
        m=jax.device_put(pickle.loads((SRC14/'model.pkl').read_bytes()))
        x=jax.device_put(np.load(SRC14/'inputs.npy',allow_pickle=False))
        assert x.shape==(3,32,23) and x.dtype==jnp.float64
        def dynamics(v):
            data=mjx.make_data(m).replace(qpos=v[:6],qvel=v[6:12],qacc_warmstart=v[12:18],ctrl=v[18:])
            def step(_,state):return mjx.step(m,state)
            z=jax.lax.fori_loop(0,4,step,data)
            return jnp.sum(z.qpos**2)+jnp.sum(z.qvel**2),jnp.concatenate([z.qpos,z.qvel])
        run=jax.jit(jax.vmap(jax.vmap(jax.value_and_grad(dynamics,has_aux=True))))
        t=time.monotonic()
        compiled=run.lower(x).compile()
        compile_s=time.monotonic()-t
        mem=compiled.memory_analysis()
        assert mem.temp_size_in_bytes<120*1024**2
        samples=[]
        for i in range(33):
            t=time.perf_counter()
            result=compiled(x)
            jax.block_until_ready(result)
            elapsed=time.perf_counter()-t
            if i>=3:samples.append(elapsed)
        (loss,states),grads=jax.device_get(result)
        assert all(np.isfinite(y).all() for y in [loss,states,grads]) and np.max(abs(grads))>0
        assert 'libmujoco.so.3.10.0' in Path('/proc/self/maps').read_text()
        if sid:assert safety.registered()==sid
        np.savez(d/(mode+'.npz'),states=states,grads=grads,loss=loss)
        record=dict(at=now(),mode=mode,private_mps=sid,pid=os.getpid(),fixture=inp,mujoco=mujoco.__version__,mjx=version('mujoco-mjx'),
                    jax=version('jax'),gpu=jax.devices()[0].device_kind,x64=True,four_substeps=True,seed=0,
                    backward='gradient of diagnostic sum of squared next positions and velocities w.r.t. the 23 state/control inputs',
                    states=int(states.size),gradient_elements=int(grads.size),nan=int(np.isnan(grads).sum()),inf=int(np.isinf(grads).sum()),
                    states_sha256=hashlib.sha256(states.tobytes()).hexdigest(),grad_sha256=hashlib.sha256(grads.tobytes()).hexdigest(),
                    temp_bytes=mem.temp_size_in_bytes,compile_or_cache_s=compile_s,median_s=statistics.median(samples),
                    samples_s=samples,diagnostic_only=True,training_updates=0)
        write(d/(mode+'.json'),record)
        print(mode,record['median_s'],record['temp_bytes'],sid,flush=True)
    finally:safety.synchronize()

def controller():
    from mix14_seal import inspect,PIPE
    from w1_lanes import snapshot,fp
    from mix_gate import outstanding,rt
    assert sys.flags.optimize==0 and not any(k.startswith('CUDA_MPS_') for k in os.environ)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    d=Path(tempfile.mkdtemp(prefix='probe14-',dir=BASE))
    print(d.name,flush=True)
    (d/'cache').mkdir()
    guard=(BASE/'probe.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    records={}
    for mode in ['direct','mps']:
        inspect()
        assert set(procs())==GROUP and not outstanding(rt.AREA)
        tasks,hw,used=snapshot();b=fp.budget(tasks,hw,used,False)
        assert b['available_mib']>=fp.RESERVE+1100 and hw['free_mib']>14000
        assert hw['anon_mib']<45000 and hw['disk_free_gib']>50
        assert all(m.get('status')!='preparing' for m in tasks.values())
        env={k:v for k,v in os.environ.items() if not k.startswith('CUDA_MPS_')}
        env.update(CUDA_VISIBLE_DEVICES='0',JAX_PLATFORMS='cuda',JAX_PLATFORM_NAME='gpu',
                   XLA_PYTHON_CLIENT_PREALLOCATE='true',XLA_CLIENT_MEM_FRACTION='0.002',
                   JAX_COMPILATION_CACHE_DIR=str(d/'cache'))
        svc=None
        if mode=='mps':
            assert records['direct']['peak_mib']+156<=b['available_mib']-fp.RESERVE
            svc=Path(tempfile.mkdtemp(prefix='mix14-diagnostic-',dir=ROOT/'wide-services'))
            (svc/'pipe').mkdir();(svc/'logs').mkdir()
            write(svc/'purpose.json',dict(purpose='diagnostics_only'))
            env.update(CUDA_MPS_PIPE_DIRECTORY=str(svc/'pipe'),CUDA_MPS_LOG_DIRECTORY=str(svc/'logs'),WIDE_DIAGNOSTICS_ONLY='1')
            assert svc/'pipe'!=PIPE
            sp.run(['nvidia-cuda-mps-control','-d'],env=env,check=True)
        def private(q):
            assert svc and env['CUDA_MPS_PIPE_DIRECTORY']==str(svc/'pipe') and svc/'pipe'!=PIPE
            return sp.check_output(['nvidia-cuda-mps-control'],env=env,input=q+'\n',text=True).strip()
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'client',str(d),mode]
        p=sp.Popen(cmd,env=env,cwd=d)
        peak=0;low=1e5
        # No process timeout or asynchronous termination. Client synchronizes on exit.
        while p.poll() is None:
            usage=procs()
            peak=max(peak,sum(v or 0 for k,v in usage.items() if k not in GROUP)/2**20)
            low=min(low,check_free()['free_mib'])
            time.sleep(.35)
        rc=p.wait()
        if svc:
            ids=private('get_server_list').split()
            assert all(s.isdigit() and int(s)!=68876 and not private('get_client_list '+s) for s in ids)
            private('quit')
        write(d/(mode+'-exit.json'),dict(at=now(),exit_code=rc,peak_mib=peak,min_free_mib=low))
        print(mode,'rc',rc,'peak',peak,'free',low,flush=True)
        assert rc==0 and 0<peak<=b['available_mib']-fp.RESERVE and low>fp.RESERVE
        assert set(procs())==GROUP
        inspect()
        v=read(d/(mode+'.json'))
        assert v['pid']==p.pid
        records[mode]=dict(v,peak_mib=peak,free_mib_min=low,exit_code=rc)
        write(PUB/('solver-'+mode+'.json'),records[mode])
    da=np.load(d/'direct.npz');db=np.load(d/'mps.npz')
    delta={n:float(np.max(np.abs(da[n]-db[n]))) for n in ('states','grads','loss')}
    ok=all(np.allclose(da[n],db[n],rtol=1e-10,atol=1e-12) for n in delta)
    write(PUB/'solver-pair.json',dict(at=now(),diagnostic_only=True,matched=ok,max_abs_delta=delta,
        unchanged_formal_gpu_pids=sorted(GROUP),private_mps_server=records['mps']['private_mps'],
        formal_mps_server=68876,full_training_qualified=False))
    print(delta,ok,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:client(Path(sys.argv[2]),sys.argv[3])
    else:controller()
