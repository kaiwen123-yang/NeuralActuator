"""Extract three D54 S1 first control inputs from the original pre-existing CPU forensics."""
from s1_linesearch import init,batches,build_first,jax,base,np,pickle,tr,item,ckfile,sha,write,now,REV
from importlib.metadata import version
assert jax.default_backend()=='cpu' and version('mujoco-mjx')==tr.mujoco.__version__=='3.10.0'
s=init();b=batches(s)
frames=[0,2445,2446]
arr=np.stack([np.asarray(build_first(s,b,e)) for e in frames])
assert np.isfinite(arr).all() and arr.shape[:2]==(3,32) and s['train_config']['sim_step_size']==4
data=base/'inputs.npy'
np.save(data,arr)
model=base/'model.pkl'
model.write_bytes(pickle.dumps(jax.tree.map(np.asarray,s['mjx_model'])))
proof=dict(at=now(),source=REV,config_sha256=item['config_sha256'],training_model='force_sensor',
    solver='3.10.0',input_sha256=sha(data),model_sha256=sha(model),batch_size=32,seed=0,fixture_epochs=frames,
    source_checkpoint_sha256=sha(ckfile),shapes=list(arr.shape),diagnostic_only=True,
    note='Historical S1 sampler. First controls from seed initialization and frozen old epoch 2400. Not a current training gradient.')
write(base/'input.json',proof)
print(proof)
