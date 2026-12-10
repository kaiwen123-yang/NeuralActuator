"""Paired diagnostic only. Observe normalized rollout inputs without changing any upstream output.
Keep all channels fixed except for the specified block(s). No training or robot I/O.
"""
import os, sys, json, fcntl, subprocess, hashlib
from pathlib import Path
import numpy as np, pandas as pd, yaml
from force_only_21 import SPEC,REV,sha,plan
S=Path(os.environ['S']);D=Path(os.environ['D']);A=Path(os.environ['A']);X=Path(os.environ['X'])
sys.path.insert(0,str(S))
import jax,jax.numpy as jnp
import mujoco as mj
from mujoco import mjx
import evaluate_actuator as ev
from infer_actuator import _build_force_only
def raw(path,cfg):
    d=ev.load_csv_data(path,float(cfg.get('current_lowpass_alpha',0.0)))
    a=np.stack([ev.build_features(d['goal_positions'][i],d['positions'][i],d['aperture'][i]*1000.,
        d['currents'][i],d['velocities'][i],d['volts'][i],d['temps'][i],d['goal_aperture'][i])
        for i in range(d['n_samples'])]).astype('float32')
    return a,d
def observe(mdl,cfg,norm,L,sink):
    m=mj.MjModel.from_xml_path(str(S/cfg['mjcf_path']))
    m.opt.timestep=cfg['data_dt']/cfg['sim_step_size']
    m.opt.solver=mj.mjtSolver.mjSOL_NEWTON;m.opt.iterations=1;m.opt.ls_iterations=0
    m.opt.tolerance=m.opt.ls_tolerance=0;m.opt.noslip_iterations=0
    m.opt.disableflags|=mj.mjtDisableBit.mjDSBL_CONTACT
    class Observer:
        def apply(self,params,hist,current,*args,**kw):
            jax.debug.callback(lambda v:sink.append(np.array(v,copy=True)),current[0],ordered=True)
            return mdl.apply(params,hist,current,*args,**kw)
    return ev._build_eval_function(Observer(),mjx.put_model(m),mjx.put_data(m,mj.MjData(m)),cfg,L,norm)
def blocks(d):
    g=np.where(d['forces'][:-1]==-999,0,d['forces'][:-1])
    on=np.linalg.norm(g,axis=1)>.01
    t=d['timestamps'][:-1];edges=np.flatnonzero(on[1:]!=on[:-1])+1
    far=np.ones(len(t),bool)
    for i in edges:far&=abs(t-t[i])>.5
    slow=(abs(d['velocities'][:-1,:4]).max(axis=1)<.05)&on
    quiet=np.convolve(slow.astype(int),np.ones(11),mode='same')==11
    return g,dict(full=np.ones(len(t),bool),tagged=on,unmarked=~on,quiet=quiet,tagged_far=on&far,unmarked_far=~on&far,
        other_tagged=on&~quiet,near_edge=~far,tagged_near=on&~far)
def stats(f,g,ref,mask,prior=None):
    a=np.abs(f[mask]-ref[mask]);pr=g[mask]
    line=dict(n=int(mask.sum()),xyz_N=float(a.mean()),Fz_N=float(a[:,2].mean()),prob=float(pr.mean()),opened=int((pr>.5).sum()))
    if prior is not None:
        pf,pg=prior
        line.update(delta_prob_abs=float(abs(g[mask]-pg[mask]).mean()),flip=int(np.count_nonzero((g[mask]>.5)!=(pg[mask]>.5))),
                    delta_fz_abs_N=float(abs(f[mask,2]-pf[mask,2]).mean()),delta_xyz_abs_N=float(abs(f[mask]-pf[mask]).mean()))
    return line
def run():
    assert (D/'paired.json').is_file()
    assert jax.default_backend()=='gpu'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=S,text=True).strip()==REV
    subprocess.run(['git','diff','--exit-code','HEAD','--','.'],cwd=S,check=True)
    jobs=plan(S);checks=[];temps=[];states=[]
    dest=X/'sensitivity_final';dest.mkdir(exist_ok=False)
    matched=[]
    for group in SPEC:
        count,total,name,expected,csha=SPEC[group]
        file=S/'checkpoints'/name;assert sha(file)==expected
        cfg=yaml.safe_load((S/'configs'/f'{group}.yaml').read_text());cfg['use_ema_params']=False
        mdl,params,h,dim,norm=ev.load_model(file,cfg)
        assert (h,dim)==(8,36) and norm is not None
        mu,sd=map(jnp.array,norm)
        norm_fn=jax.jit(lambda x:jnp.clip((x-mu)/sd,-10.,10.))
        init=jnp.zeros((h,dim),dtype=jnp.float32)
        # All replays below consume already normalized network inputs. Test parity before attributing changes.
        forward,_=_build_force_only(mdl,cfg,None,'omx')
        jobs0=[(t,c,n) for g,t,c,n,_ in jobs if g==group]
        L=max(n for _,_,n in jobs0)+1
        sink=[];obs=observe(mdl,cfg,norm,L,sink) if group=='weight_all' else None
        def apply(a):
            z=np.zeros((L-1,dim),dtype='float32');z[:len(a)]=a
            _,f,g,_=forward(params,init,jnp.asarray(z))
            return np.asarray(f)[:len(a)].astype(float),np.asarray(g)[:len(a)].astype(float)
        for task,rel,n in jobs0:
            print(group,task,n,flush=True)
            a,d=raw(S/rel,cfg);ref,masks=blocks(d)
            M=np.asarray(norm_fn(jnp.asarray(a[:-1])))
            mf,mg=apply(M)
            with np.load(D/(task+'.npz'),allow_pickle=False) as old:
                diffm=float(abs(mf-old['force_pred']).max());diffp=float(abs(mg-old['gate']).max())
                assert diffm<2e-4 and diffp<2e-5,(task,'measured parity',diffm,diffp)
            chk=dict(task=task,n=n,direct_force_max_abs=diffm,direct_gate_max_abs=diffp)
            if group=='weight_all':
                sink.clear()
                feats=np.zeros((L,dim),np.float32);feats[:len(a)]=a
                ip=np.r_[d['positions'][0,:4],d['aperture'][0]].astype('float32')
                y=obs(params,jnp.asarray(ip),init,jnp.asarray(feats),jnp.int32(n+1))
                jax.block_until_ready(y);jax.effects_barrier()
                assert len(sink)==L-1
                R=np.stack(sink)[:n];rf,rg=apply(R)
                with np.load(S/'outputs'/f'{group}_rollouts'/(task+'_rollout.npz'),allow_pickle=False) as old:
                    for k,now in [('sim_q',y[0][:n]),('force_pred',y[2][:n]),('gate',y[3][:n]),('cond',y[1][:n]),
                                  ('force_pred_readout',rf),('gate_readout',rg)]:
                        v=float(np.max(np.abs(np.asarray(now)-old[k.replace('_readout','')])))
                        chk['rollout_'+k+'_max_abs']=v
                        assert v<2e-4,(task,k,v)
                pos=list(range(5,10))+list(range(31,36));vel=list(range(15,20))
                shared=[k for k in range(36) if k not in pos+vel]
                chk['shared_max_abs']=float(abs(R[:,shared]-M[:,shared]).max())
                assert chk['shared_max_abs']<2e-5
                # Also separate the gripper's motor angular velocity and finger slide velocity slot.
                P=R.copy();P[:,pos]=M[:,pos];V=R.copy();V[:,vel]=M[:,vel]
                F=R.copy();F[:,19]=M[:,19];Arm=R.copy();Arm[:,15:19]=M[:,15:19]
                pred={'RR':(rf,rg),'MR':apply(P),'RM':apply(V),'MM':(mf,mg),'R_motor5':apply(F),'R_arm_vel':apply(Arm)}
                for lab,indices in [('arm_pos',[5,6,7,8,31,32,33,34]),('finger_pos',[9,35])]:
                    z=R.copy();z[:,indices]=M[:,indices];pred['R_'+lab]=apply(z)
                    z=M.copy();z[:,indices]=R[:,indices];pred['M_restore_'+lab]=apply(z)
                np.savez_compressed(dest/(task+'.npz'),**{label+'_'+k:v[i] for label,v in pred.items() for i,k in enumerate(('force','gate'))})
                for label,v in pred.items():
                    for b,mask in masks.items():
                        if mask.any():states.append(dict(task=task,segment=b,inputs=label,**stats(*v,ref,mask)))
            checks.append(chk)
            # Temperature-only sensitivity. No resampling of the other 31 inputs, no clock-based claims.
            if group=='force_sensor':
                paired=task.removesuffix('_ref') if task.endswith('_ref') else task+'_ref'
                donors=[S/cfg['test_datasets'][paired]]
            else:donors=sorted((S/rel).parents[1].joinpath('train').glob('*.csv'))
            assert len(donors)==(1 if group=='force_sensor' else 8)
            def temperature(p):return pd.read_csv(p,usecols=[f'temp{i}' for i in range(1,6)]).to_numpy(dtype=np.float32)
            pool=np.concatenate([temperature(p) for p in sorted((S/rel).parents[1].joinpath('train').glob('*.csv'))])
            for file1 in donors:
                target=temperature(file1)
                if group=='force_sensor':
                    assert len(target)==n+1
                    idx=np.arange(n)
                else:idx=np.rint(np.arange(n)*(len(target)-1)/n).astype(int)
                T=target[idx]
                aa=a[:-1].copy();aa[:,25:30]=T
                changed=np.asarray(norm_fn(jnp.asarray(aa)))
                np.testing.assert_array_equal(changed[:,np.r_[:25,30:36]],M[:,np.r_[:25,30:36]])
                tf,tg=apply(changed)
                outside=((T<pool.min(0))|(T>pool.max(0))).any(axis=1)
                if group=='force_sensor':
                    # Inclusion uses the recipient task's training envelopes and all nine relevant observations.
                    full9=(np.convolve((~outside).astype(int),np.ones(9,dtype=int),'full')[:n]==9)
                    pair,_=raw(file1,cfg)
                    assert np.max(abs(pair[:-1,:5]-a[:-1,:5]))<1e-5
                    cs={'original':(mf,mg),'temperature':(tf,tg)}
                    for key,inds in [('current',list(range(10,15))),('both',list(range(10,15))+list(range(25,30)))]:
                        temp=a[:-1].copy();temp[:,inds]=pair[:-1,inds]
                        cs[key]=apply(np.asarray(norm_fn(jnp.asarray(temp))))
                    for key,values in cs.items():
                        for kind,idx in [('all',masks['full']),('temp_in_range_9',full9)]:
                            if idx.any():
                                matched.append(dict(task=task,source=paired,subset='reference' if task.endswith('_ref') else 'contact',variant=key,
                                                    segment=kind,**stats(*values,ref,idx,(mf,mg))))
                    np.savez_compressed(dest/(task+'.npz'),inside9=full9,**{k+'_gate':v[1] for k,v in cs.items()})
                for b,mask in masks.items():
                    if not mask.any() or (group=='force_sensor' and b!='full'):continue
                    temps.append(dict(group=group,task=task,donor=str(file1.relative_to(S)),segment=b,
                        abs_temp_C=float(abs(T[mask]-a[:-1,25:30][mask]).mean()),outside_same_task_train=int(outside[mask].sum()),
                        **stats(tf,tg,ref,mask,(mf,mg))))
            print('parity',chk,flush=True)
    for rows,key in [(matched,'matched_inputs'),(temps,'temp_sensitivity'),(states,'state_sensitivity'),(checks,'replay_check')]:
        pd.DataFrame(rows).to_csv(dest/(key+'.tsv'),sep='\t',index=False,na_rep='NA')
    print('Verified',len(checks),'measured replays,',len(states),'state segment rows,',len(temps),'temperature segment rows.')
if __name__=='__main__':
    with (Path(os.environ['R1'])/'.single-gpu-lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
