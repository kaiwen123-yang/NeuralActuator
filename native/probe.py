"""R0. Run synchronized GPU math and one physical step on the author's OMX MJCF."""
import json,os,platform,sys,subprocess,shutil,ctypes
from pathlib import Path
from importlib.metadata import version
import jax, mujoco, numpy as np, psutil, yaml
from mujoco import mjx
from datetime import datetime,timezone,timedelta
root=Path(os.environ['NA_RUNS_DIR'])
assert Path(sys.prefix).resolve()==root/'.na-py310' and sys.version_info[:2]==(3,10)
src=root/'source/NeuralActuator'
cfg=yaml.safe_load((src/'configs/weight_all.yaml').read_text())
assert jax.default_backend()=='gpu' and len(jax.devices())==1
m=mujoco.MjModel.from_xml_path(str(src/cfg['mjcf_path']))
m.opt.timestep=cfg['data_dt']/cfg['sim_step_size']
m.opt.solver=mujoco.mjtSolver.mjSOL_NEWTON
m.opt.iterations=1
m.opt.ls_iterations=m.opt.noslip_iterations=0
m.opt.tolerance=m.opt.ls_tolerance=0
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
mm=mjx.put_model(m)
d=jax.jit(mjx.step)(mm,mjx.make_data(mm))
jax.block_until_ready(d)
assert all(x.platform=='gpu' for x in d.qpos.devices())
assert np.all(np.isfinite(d.qpos)) and np.isclose(float(d.time),m.opt.timestep)
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
osinfo=platform.freedesktop_os_release()
drv=ctypes.CDLL('libcuda.so.1');v=ctypes.c_int()
assert drv.cuDriverGetVersion(ctypes.byref(v))==0
j=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),os=osinfo['PRETTY_NAME'],
 kernel=platform.release(),wsl=False,cgroup_memory_limit=(Path('/sys/fs/cgroup/user.slice')/f'user-{os.getuid()}.slice/memory.max').read_text().strip(),
 cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s),
 physical_cores=psutil.cpu_count(logical=False),logical_cores=len(os.sched_getaffinity(0)),ram_MiB=psutil.virtual_memory().total//2**20,
 available_ram_MiB=psutil.virtual_memory().available//2**20,swap_free_MiB=psutil.swap_memory().free//2**20,
 disk_free_GiB=round(shutil.disk_usage(root).free/2**30,2),device=gpu[0],driver=gpu[1],device_total_MiB=int(gpu[2]),free_during_probe_MiB=int(gpu[3]),
 cuda_driver_api=v.value,python=platform.python_version(),packages={n:version(n) for n in ['jax','jaxlib','jax-cuda12-plugin','mujoco','mujoco-mjx','optax','flax','torch']},
 backend=jax.default_backend(),mjx_time_s=float(d.time),finite_qpos=True,preallocation=os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'])
print(json.dumps(j,indent=2))
(root/'records/probe.json').write_text(json.dumps(j,indent=2)+'\n')
