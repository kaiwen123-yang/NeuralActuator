"""Require GPU dispatch, exercise EGL separately and inspect actual runtime libraries."""
from common import *
import importlib.metadata as md, platform
import jax,jaxlib,flax,optax,mujoco,mujoco.mjx,torch,numpy as np
import jax.numpy as jnp
import ctypes
assert Path(sys.prefix).resolve()==ROOT/'py310' and sys.version_info[:2]==(3,10)
assert jax.default_backend()=='gpu'
x=jnp.arange(1024**2,dtype=jnp.float32).reshape((1024,1024))
v=jax.jit(lambda z:z@z.T)(x)
v.block_until_ready()
assert v.device.platform=='gpu' and np.isfinite(np.asarray(v)).all()
deps={p:md.version(p) for p in ['jax','jaxlib','jax-cuda12-plugin','jax-cuda12-pjrt','numpy','optax','flax',
    'mujoco','mujoco-mjx','nvidia-cuda-runtime-cu12','nvidia-cudnn-cu12','nvidia-cublas-cu12','torch','tensorboard','scipy','psutil']}
for item in (ROOT/'assets/environment.txt').read_text().splitlines():
    k,version=item.split('==')
    assert md.version(k)==version,(k,md.version(k),version)
sp.run([sys.executable,'-m','pip','check'],check=True)
lib=sorted({Path(s.split()[-1]).name for s in Path('/proc/self/maps').read_text().splitlines()
      if '/' in s and any(k in s for k in ('/libcuda','/libcudnn','/libcublas','/libnvjitlink','xla_cuda','jaxlib/'))})
from jax.extend import backend
result=dict(at=now(),python=platform.python_version(),os=platform.platform(),dependencies=deps,
    backend=jax.default_backend(),pjrt=backend.get_backend().platform_version,device=v.device.device_kind,
    cuda_capability=str(getattr(v.device,'compute_capability',None)),x64=bool(jax.config.jax_enable_x64),matmul_precision=jax.config.jax_default_matmul_precision,
    operation='jit float32 1024x1024 dot + block_until_ready',resources=lib)
print(result)
write(PUBLIC/'r0/gpu.json',result)
