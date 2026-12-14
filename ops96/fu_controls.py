"""Diagnostics only: observe pre-clamp control, cross-check the original closed-loop trajectory,
then compare with recorded inputs. Never save an alternative model."""
from fu_replay import *
import jax,jax.numpy as jnp,mujoco
sys.path.insert(0,str(SRC))
import evaluate_actuator as ev
class Tap:
    def __init__(self,m):self.m=m
    def __getattr__(self,k):return getattr(self.m,k)
    def apply(self,*args,**kw):
        raw,force,unscaled,gate,cond,state=self.m.apply(*args,**kw)
        # This discarded auxiliary channel has no effect on the simulator. Prove trajectory identity below.
        return raw,force,unscaled,gate,raw,state
def info(x,limits):
    rows=np.abs(x)>=limits
    return dict(frames=len(x),maxabs=float(np.max(np.abs(x))),frac_any=float(np.mean(rows.any(axis=1))),
        all_arm_saturated=float(np.mean(rows[:,:4].all(axis=1))),finger=float(np.mean(rows[:,4])),
        **{f'J{i+1}_fraction':float(np.mean(rows[:,i])) for i in range(4)},
        **{f'J{i+1}_mean':float(np.mean(x[:,i])) for i in range(5)})
def main(c):
    checkcpu()
    d,v=frozen(c);ver=v['solver'];assert ver==mujoco.__version__ and jax.default_backend()=='cpu'
    cfg=yaml.safe_load((d/'original.yaml').read_text());job=v['job']
    src=ROOT/'runs'/v['run_id']/'code/NeuralActuator';source_ok(src);os.chdir(src)
    assert sha('evaluate_actuator.py')==sha(SRC/'evaluate_actuator.py') and cfg['use_residual_torque']==False
    samples=[(task,ev.load_csv_data(path,float(cfg.get('current_lowpass_alpha',0)))) for task,path in cfg['test_datasets'].items()]
    assert len(samples)==(8 if c=='F1' else 4)
    mj=mujoco.MjModel.from_xml_path(cfg['mjcf_path'])
    mj.opt.timestep=cfg['data_dt']/cfg['sim_step_size'];mj.opt.solver=mujoco.mjtSolver.mjSOL_NEWTON
    mj.opt.iterations=1;mj.opt.ls_iterations=0;mj.opt.tolerance=0;mj.opt.ls_tolerance=0;mj.opt.noslip_iterations=0
    mj.opt.disableflags|=mujoco.mjtDisableBit.mjDSBL_CONTACT
    limits=np.asarray([5.]*4+[cfg['gripper_torque_clip']]);totals=[];details=[]
    for role in ('best_test','last'):
        ck,h=getck(c,role);case=c+'-'+role+'-raw-'+ver
        ref=BASE14/read(BASE14/(case+'.json'))['directory']/(job+'_rollouts')
        assert read(PUB14/case/'check.json')['checkpoint_sha256']==h
        model,params,history,dim,norm=ev.load_model(str(ck),cfg)
        obs=Path(tempfile.mkdtemp(dir=BASE14,prefix='trace-'+c+'-'+role+'-'))
        assert history==8 and dim==36
        ev.evaluate_batch_mjx(Tap(model),params,samples,cfg,mj,verbose=False,dump_dir=str(obs),norm_stats=norm)
        @jax.jit
        def teacher(p,x):
            return model.apply(p,x[:,:-1,:].reshape(len(x),-1),x[:,-1,:],None,ts=cfg['data_dt'],training=False)[0]
        all_t=[];all_p=[];all_err=[];all_stop=[];delta=0.
        for task,data in samples:
            file=task+'_rollout.npz'
            with np.load(ref/file,allow_pickle=False) as orig,np.load(obs/file,allow_pickle=False) as tapped:
                for key in ('sim_q','gt_q','force_pred','gate'):
                    diff=float(np.max(np.abs(orig[key]-tapped[key])))
                    delta=max(delta,diff)
                    assert diff<=1.e-6,(role,key,diff)
                tau=tapped['cond'];q=orig['sim_q'];gt=orig['gt_q']
            n=len(tau)
            feats=np.stack([ev.build_features(data['goal_positions'][i],data['positions'][i],data['aperture'][i]*1000,
                 data['currents'][i],data['velocities'][i],data['volts'][i],data['temps'][i],data['goal_aperture'][i]) for i in range(n)]).astype(np.float32)
            x=np.clip((feats-np.asarray(norm[0]))/np.asarray(norm[1]),-10,10).astype(np.float32)
            hist=np.vstack((np.zeros((8,36),dtype=np.float32),x));bat=hist[np.arange(n)[:,None]+np.arange(9)]
            direct=np.concatenate([np.asarray(teacher(params,jnp.asarray(np.pad(a,((0,128-len(a)),(0,0),(0,0))))))[:len(a)] for a in np.array_split(bat,(n+127)//128)])
            assert np.isfinite(tau).all() and np.isfinite(direct).all()
            err=np.rad2deg(abs(q[:,:4]-gt[:,:4]));bad=np.flatnonzero(err.max(axis=1)>10.)
            near=np.minimum(abs(q[:,0]-mj.jnt_range[0,0]),abs(q[:,0]-mj.jnt_range[0,1]))<np.deg2rad(2)
            all_t.append(tau);all_p.append(direct);all_err.append(err);all_stop.append(near)
            details.append(dict(role=role,task=task,first_above_10_deg=int(bad[0]+1) if len(bad) else None,
                J1_near_limit=float(near.mean()),J1_gt_mean=float(np.mean(gt[:,0])),J1_sim_mean=float(np.mean(q[:,0])),
                J1_at_10steps=float(np.mean(err[:10,0])),J1_at_100steps=float(np.mean(err[:100,0])),
                J1_at_full=float(np.mean(err[:,0])),**info(tau,limits)))
        for tag,x in [('closed_loop',all_t),('recorded_input',all_p)]:
            totals.append(dict(role=role,mode=tag,**info(np.concatenate(x),limits)))
        print(c,role,totals[-2:],delta,flush=True)
        tab(PUB14/(c+'-controls.tsv'),totals);tab(PUB14/(c+'-onset.tsv'),details)
        write(PUB14/(c+'-tap-'+role+'.json'),dict(at=now(),at_most_trajectory_delta=delta,diagnostic_only=True,normalization_sha256=v['hashes'][role]['stats'],
            original_evaluator_sha256=sha(src/'evaluate_actuator.py'),solver=ver,tasks=len(samples),J1_fraction_within_2deg_limit=float(np.mean(np.concatenate(all_stop)))))
if __name__=='__main__':main(sys.argv[1])
