"""Run all 12 official MJX rollouts using the CPU backend in the private environment."""
from s1_cpu import *
import mujoco,importlib.metadata
from evaluate import evaluate,WEIGHTS
assert mujoco.__version__==importlib.metadata.version('mujoco-mjx')=='3.10.0'
path=ROOT/'assets'/WEIGHTS['force_sensor']
digest=next(r['sha256'] for r in tsv(PUBLIC/'r0/weights.tsv') if r['file']==path.name)
def observe(cmd,cwd,dest):
    with (dest/'console.log').open('xb') as log:
        p=sp.run(cmd,cwd=cwd,stdout=log,stderr=sp.STDOUT)
    return dict(exit_code=p.returncode)
print(evaluate('force_sensor',SRC,path,digest,'release',base/'raw',base/'summary',observer=observe))
