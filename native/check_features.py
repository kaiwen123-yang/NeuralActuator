"""R0: compare inputs on every CSV with the unmodified load_dataset and build_features routines."""
from pathlib import Path
from contextlib import redirect_stdout
import ast, os, sys, csv, io, json
import numpy as np
import pandas as pd
import yaml, mujoco
kit=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(kit/'offline'))
from inventory import REV, blob, git, save, tab
from test_control import funcs
def run(root,dest):
    assert git(root,'rev-parse','HEAD')==REV and not git(root,'diff','HEAD','--name-only','--','.')
    manifest={f:h for h,f in [line.split('  ') for line in (kit/'csv_git_blobs.txt').read_text().splitlines()]}
    stats=[]; result={}
    for key,suffix,job,dim,joints in [('OMX','','weight_all',36,5),('SO-101','_so101','so101_weight',42,6),('Franka','_franka','franka_lift_hold',52,7)]:
        cfg=yaml.safe_load((root/'configs'/(job+'.yaml')).read_text())
        assert cfg['feature_dim']==dim
        model=mujoco.MjModel.from_xml_path(str(root/cfg['mjcf_path']))
        tr=funcs(root/('train_actuator_diffsim'+suffix+'.py'),['load_dataset'])
        ev=funcs(root/('evaluate_actuator'+suffix+'.py'),['load_csv_data','build_features'])
        for mod in (tr,ev):mod['N_JOINTS']=joints
        for name,h in manifest.items():
            part=Path(name).parts[1]
            if {'so101':'SO-101','franka':'Franka'}.get(part,'OMX')!=key:continue
            path=root/name
            assert blob(path.read_bytes())==h
            log=io.StringIO()
            with redirect_stdout(log):
                a=tr['load_dataset']([str(path)],model,cfg=cfg,return_boundaries=True)
                if a[0] is None:raise ValueError((name,log.getvalue()[-600:]))
                if key=='Franka':
                    data=ev['load_csv_data'](str(path),cfg)
                    fields=('cmd_positions','positions','gripper_width','tau_d','velocities','motor_pos','motor_vel')
                elif key=='SO-101':
                    data=ev['load_csv_data'](str(path),cfg['current_source'])
                    fields=('goal_positions','positions','currents','velocities','volts','temps')
                else:
                    data=ev['load_csv_data'](str(path))
                    data['aperture']=data['aperture']*1000
                    fields=('goal_positions','positions','aperture','currents','velocities','volts','temps','goal_aperture')
            n=len(a[0]);assert n==data['n_samples'] and a[0].shape==(n,dim)
            b=np.stack([ev['build_features'](*(data[k][i] for k in fields)) for i in range(n)])
            assert np.isfinite(a[0]).all() and np.isfinite(b).all()
            err=np.abs(a[0]-b)
            f_err=np.abs(a[4]-data['forces'])
            stats.append(dict(platform=key,source=name,rows=n,features=dim,max_feature_delta=float(err.max()),
               max_force_delta_N=float(f_err.max()),feature_mismatch_rows=int((~np.isclose(a[0],b,rtol=1e-5,atol=1e-6)).any(1).sum()),
               force_mismatch_rows=int((~np.isclose(a[4],data['forces'],rtol=1e-5,atol=1e-6)).any(1).sum())))
        group=[r for r in stats if r['platform']==key]
        result[key]=dict(files=len(group),config=job,dim=dim,rows=sum(v['rows'] for v in group),
            feature_mismatch_rows=sum(v['feature_mismatch_rows'] for v in group),force_mismatch_rows=sum(v['force_mismatch_rows'] for v in group),
            max_feature_delta=max(v['max_feature_delta'] for v in group),max_force_delta_N=max(v['max_force_delta_N'] for v in group))
        print(key,result[key],flush=True)
    assert len(stats)==len(manifest)==485
    dest.mkdir(parents=True,exist_ok=True)
    tab(dest/'feature_check.tsv',stats)
    save(dest/'feature_check.json',result)
if __name__=='__main__':run(*(Path(v).resolve() for v in sys.argv[1:]))
