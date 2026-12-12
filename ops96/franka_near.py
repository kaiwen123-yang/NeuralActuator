"""Diagnose the two failing Franka batch selections on the closest intact raw weights. CPU-only."""
from gradient_replay import *
assert code=='P1' and epoch==4400 and identity['seed']==2 and franka
s=init()
assert not hasattr(s['state'].opt_state,'notfinite_count')
near=read(directory/'identity-extra.json')
assert read(directory/'mirrors.json')[0]['epoch']==4464
assert sha(directory/'best_train.pkl')==near['hashes']['best_train']
params=jax.device_put(pickle.loads((directory/'best_train.pkl').read_bytes())['params'])
def objective(p,key,*a):return s['loss_fn'](p,True,keys_for(key,*a[2].shape[:2]),*a)
grad=jax.jit(jax.value_and_grad(objective,has_aux=True))
def count(v,fn):return sum(int(fn(x).sum()) for x in jax.tree.leaves(jax.device_get(v)))
rows=[]
for i,b in stream(s,4471):
    if i not in (4465,4470,4471):continue
    args=prepare(s,b)
    (loss,aux),g=grad(params,*args);jax.block_until_ready((loss,g))
    row=dict(epoch=i,version=tr.mujoco.__version__,device=jax.default_backend(),frozen_epoch=4464,weights_sha256=near['hashes']['best_train'],batch=16,window=b[-1],
       id_sha256=hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in b[:-1])).hexdigest(),
       loss=float(loss) if np.isfinite(loss) else None,aux_nan=count(aux,np.isnan),gradient_nan=count(g,np.isnan),gradient_inf=count(g,np.isinf),
       bad_leaves=sum(not np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(g))),diagnostic_only=True)
    rows.append(row);print(row,flush=True);write(work/'frozen.json',rows)
