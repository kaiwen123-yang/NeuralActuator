"""Read the sealed W1 best_test in CPU-only diagnostics. Never set a queue or training receipt."""
from common import *
import os,time,importlib.metadata,yaml,shutil
from metrics import analyze,aggregate
from evaluate import supplement
assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
private=ROOT/'w1-finish-20261213'
pub=PUBLIC/'parallel/w1-finish-20261213'
m=read(STATE/'jobs/W1.json')
snapshot=read(pub/'sealed.json')
src=ROOT/m['training_path']
cfg=src/'configs/weight_all.yaml'
def main(tag):
    assert tag in ('raw','ema','stop')
    ck=private/'sealed'/('weight_all_params.pkl' if tag=='stop' else 'weight_all_params_best_test.pkl')
    assert m['status']=='failed' and m['training_exit_code']==143 and not m['training_verified']
    assert m['run_id']==snapshot['run']=='W1-weight_all-znegww3m'
    assert sha(cfg)==snapshot['config_sha256']==m['config_sha256'] and sha(private/'sealed/dependencies.txt')==m['environment_sha256']
    assert read(ROOT/'runs'/m['run_id']/'exit.json')['exit_code']==143
    source_ok(src)
    expected=next(x for x in snapshot['checkpoints'] if x['name']==ck.name)['sha256']
    assert sha(ck)==sha(src/'outputs'/ck.name)==expected
    versions={k:importlib.metadata.version(k) for k in ['jax','jaxlib','mujoco','mujoco-mjx','flax']}
    assert versions['mujoco']==versions['mujoco-mjx']=='3.17.0' and versions['jax']==versions['jaxlib']=='0.6.2'
    work=private/('cpu-'+tag);work.mkdir(exist_ok=False)
    output=pub/('cpu-'+tag);output.mkdir(exist_ok=False)
    copied=work/'evaluation-only.yaml'
    settings=yaml.safe_load(cfg.read_text())
    assert not settings.get('use_ema_params',False)
    if tag=='ema':
        copied.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
        assert yaml.safe_load(copied.read_text())==dict(settings,use_ema_params=True)
    else:shutil.copyfile(cfg,copied)
    cmd=[sys.executable,'-B','evaluate_actuator.py','--config',str(copied),'--model_path',str(ck),
         '--output',str(work/'weight_all_eval.json'),'--dump_rollout',str(work/'weight_all_rollouts')]
    start=time.monotonic()
    with (work/'console.log').open('xb') as log:
        proc=sp.run(cmd,cwd=src,stdout=log,stderr=sp.STDOUT,env=dict(os.environ,JAX_COMPILATION_CACHE_DIR=str(private/'cpu-cache')))
    proof=dict(at=now(),run_id=m['run_id'],stage='independent CPU recheck after author early stop',
               original_training_exit=143,formal_completion=False,parent_authorization=False,versions=versions,
               variant='ema' if tag=='ema' else 'raw',device='cpu',diagnostic_only=True,source=REV,checkpoint_sha256=expected,
               selected='last_early_stop' if tag=='stop' else 'best_test',base_config_sha256=sha(cfg),eval_config_sha256=sha(copied),
               eval_s=time.monotonic()-start,evaluator_exit=proc.returncode,verified=False)
    write(output/'check.json',proof)
    proc.check_returncode()
    assert ('Using EMA parameters' in (work/'console.log').read_text())==(tag=='ema')
    assert sha(ck)==expected and sha(cfg)==snapshot['config_sha256']
    data,gates,load,switches,ids=analyze(src,work,'weight_all',copied,expected=9)
    means=aggregate(data)
    for path,rows in [('tasks',data),('groups',means),('gate',gates),('segments_by_task',load),('switches',switches),('files',ids)]:
        if rows:tab(output/(path+'.tsv'),rows)
    supplement(work,'weight_all',data,output)
    assert len(ids)==9 and sum(x['n'] for x in ids)==7239
    assert all(len([r for r in data if r['window']==w])==9 for w in [100,300,600,'full'])
    a=next(r for r in means if r['window']=='full' and r['subset']=='all')
    proof.update(verified=True,n_tasks=len(ids),steps=sum(x['n'] for x in ids),last_verified_at=now(),
                 all_full_max_deg=max(a['J'+str(i)+'_deg'] for i in range(1,5)),all_full_finger_mm=a['finger_mm'],
                 all_full_xyz_N=a['xyz_N'],tasks_sha256=sha(output/'tasks.tsv'))
    if tag=='stop':
        assert settings.get('condition_loss_weight')==0 and settings.get('target_condition_threshold')==0
        assert sha(ck)==sha(private/'sealed/weight_all_params_last.pkl')
        # Match the full-trajectory code path, including the actual three-axis Force field.
        metrics=read(work/'weight_all_eval.json')
        checks=[]
        for name in settings['test_datasets']:
            v=metrics[name]
            max_joint=max(v['J'+str(i)] for i in range(1,5))
            force=v.get('Force') if v['has_force'] else None
            checks.append(dict(task=name,max_joint_deg=max_joint,finger_mm=v['J5'],force_xyz_N=force,
                joint_pass=max_joint<settings['target_mae_threshold'],finger_pass=v['J5']<settings['target_gripper_threshold'],
                force_pass=force is None or force<settings['target_force_threshold']))
        assert len(checks)==9
        tab(output/'stop-check.tsv',checks)
        proof['tasks_passing_full_criterion']=sum(r['joint_pass'] and r['finger_pass'] and r['force_pass'] for r in checks)
    write(output/'check.json',proof)
    print(json.dumps(proof),flush=True)
if __name__=='__main__':main(sys.argv[1])
