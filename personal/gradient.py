"""Table II, paper_reconstruction. Read only. The upstream main loop is never called."""
import ast
import csv
import hashlib
import json
import os
import pickle
import sys
import textwrap
import time
from pathlib import Path
import numpy as np
import yaml
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import mujoco
from mujoco import mjx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'offline'))
from inventory import REV, blob, git, save, tab
HORIZONS = (64, 128, 256, 320, 500)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream_loss(trainer, env, probe):
    """Extract exactly two nested functions in memory, without training/IO initialization."""
    source = trainer.read_text()
    main = next(n for n in ast.parse(source).body if getattr(n, 'name', '') == 'main')
    funcs = {n.name:textwrap.dedent('\n'.join(source.splitlines()[n.lineno-1:n.end_lineno]))
             for n in main.body if isinstance(n, ast.FunctionDef) and n.name in ('normalize_feat','loss_fn')}
    code = funcs['normalize_feat'] + '\n' + funcs['loss_fn']
    if probe:
        # One independent additive tangent per logged step after effort clipping.
        # All MJX substeps see that control. No change to the carried state or loss.
        for old, new in [('def loss_fn(params,', 'def loss_fn(params, du,'),
                         ('mjx_data.replace(ctrl=ctrl)', 'mjx_data.replace(ctrl=ctrl + du[step_idx])')]:
            if code.count(old) != 1:
                raise RuntimeError('Unexpected source ' + old)
            code = code.replace(old, new)
    space = dict(env)
    exec(compile(code, 'pinned_loss_in_memory.py', 'exec'), space)
    return space['loss_fn']


def experiment(run, out):
    src = run/'upstream'/'NeuralActuator'
    trainer = src/'train_actuator_diffsim.py'
    config = src/'configs/weight_all_ft2.yaml'
    weights = run/'extra_weights/omx_weight_all.pkl'
    if git(src,'rev-parse','HEAD')!=REV or git(src,'diff','HEAD','--name-only','--','.'):
        raise RuntimeError('Source revision or content changed')
    if sha(weights) != {n:h for h,n in map(str.split,(ROOT/'weights.sha256').read_text().splitlines())}[weights.name]:
        raise RuntimeError('Checkpoint mismatch')
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(src))
    import train_actuator_diffsim as upstream
    jax.config.update('jax_enable_x64', True)
    cfg = yaml.safe_load(config.read_text())
    checkpoint = pickle.loads(weights.read_bytes())
    params = jax.tree.map(jnp.asarray, checkpoint['params'])
    model = upstream.create_model(**cfg,zero_init_head=cfg['zero_init_torque_head'])
    mj = mujoco.MjModel.from_xml_path(str(src/cfg['mjcf_path']))
    mj.opt.timestep = cfg['data_dt']/cfg['sim_step_size']
    mj.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    mj.opt.iterations = 1
    mj.opt.ls_iterations = mj.opt.noslip_iterations = 0
    mj.opt.tolerance = mj.opt.ls_tolerance = 0.
    mj.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    path = cfg['datasets'][0]
    if blob((src/path).read_bytes()) != {p:h for h,p in map(str.split,(ROOT/'csv_git_blobs.txt').read_text().splitlines())}[path]:
        raise RuntimeError('Data identity')
    x,q,v,y,f,mask,bounds = upstream.load_dataset([str(src/path)],mj,1,True,cfg)
    assert len(x)>max(HORIZONS) and bounds==[(0,len(x))] and mj.nu==5
    env = dict(cfg, model=model, mjx_model=mjx.put_model(mj), jnp=jnp, jax=jax, mjx=mjx,
               vel_loss_weight=0., gate_pos_weight=1., apply_external_force=False,
               data_values_jax=jnp.array(x),q_traj_jax=jnp.array(q),v_traj_jax=jnp.array(v),
               norm_mean_jax=jnp.array(checkpoint['feature_mean']),norm_std_jax=jnp.array(checkpoint['feature_std']))
    loss = upstream_loss(trainer,env,True)
    plain = upstream_loss(trainer,env,False)
    start = jnp.array([0],dtype=jnp.int32)
    seed = cfg['seed']
    keys = jax.vmap(lambda k:jax.random.split(k,max(HORIZONS)))(jax.random.split(jax.random.PRNGKey(seed),1))
    def inputs(h):
        return (keys[:,:h],start,start,jnp.array(y[1:h+1])[None],jnp.array(x[:h])[None],
                jnp.array(f[1:h+1])[None],jnp.array(mask[1:h+1])[None],jnp.ones((1,h,5),jnp.float32))
    def value(theta,du,*seq):
        return loss(theta,du,True,*seq)[0]
    derivative = jax.jit(jax.value_and_grad(value,argnums=(0,1)))
    meta = dict(type='paper_reconstruction',revision=REV,trainer_sha256=sha(trainer),config=config.name,
                config_sha256=sha(config),model=weights.name,variant='params',sha256=sha(weights),csv=path,
                csv_sha256=sha(src/path),start=0,trajectory_length=len(x),batch=1,seed=seed,
                rng_sha256=hashlib.sha256(np.asarray(keys).tobytes()).hexdigest(),jax=jax.__version__,
                device=jax.devices()[0].device_kind,mujoco=mujoco.__version__,x64=True,training=True,
                optimizer_updates=0,noise_std=cfg['init_pos_noise_std'],dropout=cfg['dropout_rate'],
                h=list(HORIZONS),grad_clip_applied=False)
    gradients = {}
    rows = []
    for h in HORIZONS:
        before = time.monotonic()
        seq = inputs(h)
        du = jnp.zeros((h,mj.nu),jnp.float64)
        val, (g,gu) = derivative(params,du,*seq)
        grad = np.asarray(ravel_pytree(g)[0],dtype=np.float64)
        vec = np.asarray(gu,dtype=np.float64)
        if not (np.isfinite(val) and np.isfinite(grad).all() and np.isfinite(vec).all()
                and np.linalg.norm(grad)>0 and np.linalg.norm(vec)>0):
            raise ValueError('Invalid derivatives at H='+str(h))
        if h == HORIZONS[0]:
            # Compare loss to the unchanged function and one directional derivative to central differences.
            orig = float(jax.jit(lambda p,*s:plain(p,True,*s)[0])(params,*seq))
            np.testing.assert_allclose(orig,float(val),rtol=1.e-7,atol=1.e-8)
            direction = jnp.asarray(vec / np.linalg.norm(vec))
            forward = jax.jit(value)
            eps = 1.e-6
            fd = float((forward(params,eps*direction,*seq)-forward(params,-eps*direction,*seq))/(2*eps))
            meta.update(reference_H64_loss=orig,probe_H64_loss=float(val),parameter_count=int(grad.size),
                        H64_fd_eps=eps,H64_fd=fd,H64_fd_relative_error=float(abs(fd/np.linalg.norm(vec)-1)))
        gradients[h] = grad
        row = dict(H=h,loss=float(val),ctrl_l2=float(np.linalg.norm(vec)),theta_l2=float(np.linalg.norm(grad)),
                   ctrl_shape=f'{h}x{mj.nu}',ctrl_gradient_sha256=hashlib.sha256(vec.tobytes()).hexdigest(),
                   theta_gradient_f64_sha256=hashlib.sha256(grad.tobytes()).hexdigest(),
                   wall_incl_compile_s=round(time.monotonic()-before,3))
        rows.append(row)
        print(row,flush=True)
        save(out/'setup.json',meta)
        tab(out/'gradients.tsv',rows)
    ref = gradients[128]
    reference = {64:(.0273,8.77,.96),128:(.0259,17.33,1.),256:(.0172,22.35,.99),
                 320:(.0145,22.91,.99),500:(.00937,20.29,.98)}
    for r in rows:
        grad=gradients[r['H']]
        r['cos128']=float(grad@ref/(np.linalg.norm(grad)*np.linalg.norm(ref)))
        for key,paper in zip(('ctrl_l2','theta_l2','cos128'),reference[r['H']]):
            r['v2_'+key]=paper
            r['delta_'+key]=r[key]-paper
    tab(out/'gradients.tsv',rows)
    print('Complete. No optimizer steps.',flush=True)


if __name__=='__main__':
    experiment(*(Path(a).resolve() for a in sys.argv[1:]))
