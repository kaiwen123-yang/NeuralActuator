"""CPU-only integrity checks for the independent preparation. No model, training or test scoring."""
import ast,io,sys,os,yaml,json,contextlib,re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from inventory import git,REV,save,blob
def funcs(file,names):
    nodes=[x for x in ast.parse(file.read_text()).body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert len(nodes)==len(names)
    env=dict(np=np,pd=pd,os=os,N_JOINTS=7,FINGER_TRAVEL=.04)
    exec(compile(ast.Module(nodes,type_ignores=[]),str(file),'exec'),env)
    return env
def main(work,report):
    train=work/'training';score=work/'scoring'
    def hashes(base):
        return {blob(p.read_bytes()) for p in (base/'data').rglob('*.csv')}
    left=hashes(train);right=hashes(score)
    assert not left&right
    assert not list((train/'data').glob('**/test/*.csv'))
    assert all('/test/' in x.as_posix() for x in (score/'data').rglob('*.csv'))
    for f in (train/'configs').glob('*.yaml'):
        c=yaml.safe_load(f.read_text());s=yaml.safe_load((score/'configs'/f.name).read_text())
        assert set(c['val_datasets'])==set(c['test_datasets'].values())
        assert {blob((train/x).read_bytes()) for x in c['datasets']}.isdisjoint(blob((train/x).read_bytes()) for x in c['val_datasets'])
        assert all((score/x).is_file() and not (train/x).exists() for x in s['test_datasets'].values())
        assert '/test/' not in f.read_text()
    checks=[]
    for file in sorted(train.glob('train_actuator*.py')):
        for x in ast.walk(ast.parse(file.read_text())):
            if not isinstance(x,ast.Subscript) or not isinstance(x.value,ast.Name) or not isinstance(x.slice,ast.Slice):continue
            if not re.fullmatch(r'(?:val_)?(?:gt_force_jax|force_valid_jax|gt_force_arr)',x.value.id):continue
            if 'idx' not in ast.unparse(x.slice):continue
            v={x.value.id:np.arange(10),'idx':2,'cur_rollout':4,'rollout_steps':4,'actual':4}
            np.testing.assert_array_equal(eval(compile(ast.Expression(x),str(file),'eval'),v),np.arange(2,6))
            checks.append([file.name,x.lineno])
    assert len(checks)==9
    motor=yaml.safe_load((train/'configs/motor_condition.yaml').read_text())
    bounds=[];offset=0
    for x in motor['val_datasets']:
        end=offset+len(pd.read_csv(train/x));bounds.append((offset,end));offset=end
    text=(train/'train_actuator_diffsim.py').read_text()
    i=text.index('            val_cond_gt = np.ones');j=text.index('            print(f"Val:',i)
    import textwrap
    env=dict(np=np,val_boundaries=bounds,val_csv_paths=motor['val_datasets'],val_data_values=np.empty(offset),condition_loss_weight=100)
    exec(textwrap.dedent(text[i:j]),env)
    gt=env['val_cond_gt']
    assert int((gt[:,2]==0).sum())==2220 and (gt[:,[0,1,3,4]]==1).all()
    cfg=yaml.safe_load((train/'configs/franka_lift_hold.yaml').read_text())
    tr=funcs(train/'train_actuator_diffsim_franka.py',['load_dataset'])
    ev=funcs(score/'evaluate_actuator_franka.py',['load_csv_data','build_features'])
    count=0
    for v in cfg['datasets']+cfg['val_datasets']:
        path=train/v
        with contextlib.redirect_stdout(io.StringIO()):
            a=tr['load_dataset']([str(path)],SimpleNamespace(nq=9,nv=9),cfg=cfg)[0]
        d=ev['load_csv_data'](str(path),cfg)
        raw=pd.read_csv(path);raw.columns=raw.columns.str.strip()
        raw=raw.iloc[int(.3*len(raw)):int(.75*len(raw))]
        commands=raw[[f'cmd_pos{i}' for i in range(1,8)]].to_numpy()
        assert a.shape==(len(raw),52)
        np.testing.assert_allclose(a[:,:7],commands,atol=1e-6)
        np.testing.assert_allclose(d['cmd_positions'],commands,atol=1e-6)
        b=np.stack([ev['build_features'](*(d[k][i] for k in ('cmd_positions','positions','gripper_width','tau_d','velocities','motor_pos','motor_vel'))) for i in range(len(a))])
        np.testing.assert_allclose(b,a,atol=1e-6)
        count+=len(a)
    summary=dict(stage='preparation_only',training_launched=False,unique_train_or_validation=len(left),unique_held_out=len(right),
        cross_role_overlap=len(left&right),force_and_mask_slices=checks,validation_j3_restricted_frames=2220,
        validation_j3_total=offset,franka_train_and_validation_trials=29,franka_rows_compared=count,
        franka_feature_dim=52,franka_command_source='cmd_pos1..7 at current row',feature_consistency='pass')
    save(report/'preflight.json',summary);print(summary)
if __name__=='__main__':main(*(Path(v).resolve() for v in sys.argv[1:]))
