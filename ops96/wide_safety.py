"""Diagnostic lifecycle: verify the private control socket, cooperate at a synchronized boundary.
Never send OS termination signals to GPU clients. A failed synchronization is an incident.
"""
from pathlib import Path
import os,time,sys,ctypes,fcntl,subprocess as sp,json
ROOT=Path(os.environ['NA_ROOT']).resolve()
class CooperativeStop(Exception):pass
def require_diagnostic_service():
    assert os.environ.get('WIDE_DIAGNOSTICS_ONLY')=='1','formal/test MPS mixing is prohibited'
    parent=Path(os.environ['CUDA_MPS_PIPE_DIRECTORY']).resolve().parent
    assert parent.parent==ROOT/'wide-services' and not parent.name.startswith('formal-')
    marker=parent/'purpose.json'
    assert marker.is_file() and json.loads(marker.read_text())['purpose']=='diagnostics_only'
    # Fail before any JAX initialization if an operator accidentally chose the formal endpoint.
    assert (parent/'pipe/control').is_socket()
def control(q):
    pipe=Path(os.environ['CUDA_MPS_PIPE_DIRECTORY']).resolve()
    assert pipe.is_relative_to(ROOT/'wide-services') and not pipe.is_relative_to(ROOT/'mps')
    assert (pipe/'control').is_socket()
    with (pipe.parent/'ui.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        return sp.check_output(['nvidia-cuda-mps-control'],input=q+'\n',text=True,stderr=sp.STDOUT).strip()
def servers():
    reply=control('get_server_list');assert all(x.isdigit() for x in reply.split()),reply
    return set(map(int,reply.split()))
def clients(server):
    reply=control('get_client_list '+str(server));assert all(x.isdigit() for x in reply.split()),reply
    return set(map(int,reply.split()))
def registered():
    require_diagnostic_service()
    s=servers()
    assert len(s)==1 and os.getpid() in clients(next(iter(s))), 'private MPS client registration absent: no training dispatch'
    return next(iter(s))
def synchronize():
    import jax
    jax.effects_barrier()
    # Use the CUDA 12 library that owns the PJRT client. Synchronize the device
    # in the calling process; do not change mode, reset the device or other clients.
    version=Path(sys.prefix)/'lib/python3.10/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12'
    assert version.is_file()
    lib=ctypes.CDLL(str(version))
    assert lib.cudaSetDevice(0)==0
    rc=lib.cudaDeviceSynchronize()
    if rc:raise RuntimeError('CUDA device synchronization returned '+str(rc))
    return rc
def safe_boundary():
    p=os.environ.get('WIDE_STOP_FILE')
    group=os.environ.get('WIDE_BENCH_DIR')
    if (p and Path(p).exists()) or (group and (Path(group)/'abort.json').exists()):
        synchronize()
        raise CooperativeStop('cooperative diagnostic stop')
def selftest():
    """Two tiny diagnostic-only clients. One exits voluntarily after a sync;
    the other validates CUDA arithmetic afterward. No training client is attached."""
    require_diagnostic_service()
    import numpy as np,jax,jax.numpy as jnp
    from signals96 import Changes,MOVED,CLOSE
    from common import write,now
    base=Path(sys.argv[2]);name=sys.argv[3]
    ch=Changes();ch.add(base,MOVED|CLOSE)
    def wait(p):
        import select
        deadline=time.monotonic()+60
        while not p.is_file():
            delay=deadline-time.monotonic()
            if delay<=0 or not select.select([ch.fd],[],[],delay)[0]:raise RuntimeError('diagnostic handshake timed out')
            list(ch.take())
    x=jnp.ones((128,128),dtype=jnp.float32)
    calc=jax.jit(lambda z:(z@z.T).sum())
    try:
        result=calc(x).block_until_ready()
        assert int(result)==128**3 and jax.default_backend()=='gpu'
        sid=registered()
        write(base/(name+'.ready'),dict(at=now(),pid=os.getpid(),server=sid))
        wait(base/('B.ready' if name=='A' else 'A.ready'))
        if name=='A':
            wait(base/'stop-A.json')
            os.environ['WIDE_STOP_FILE']=str(base/'stop-A.json')
            try:safe_boundary()
            except CooperativeStop:pass
            else:raise AssertionError
        else:
            wait(base/'A.process-exited')
            assert registered()==sid
            for _ in range(6):assert int(calc(x).block_until_ready())==128**3
            assert int(json.loads((base/'A.ready').read_text())['pid']) not in clients(sid)
        write(base/(name+'.verified'),dict(at=now(),server=sid,device=jax.devices()[0].device_kind,rc=synchronize()))
    finally:synchronize()
if __name__=='__main__' and sys.argv[1]=='--client':selftest()
