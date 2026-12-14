"""Independent CPU rollouts of the three sealed F2 variants. Preserve the actual exit."""
from common import *
import yaml,shutil,time,importlib.metadata
from metrics import analyze,aggregate
from mix14_seal import PUB14,HERE14,F2,RUN
def replay(tag):
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    m=read(STATE/'jobs/F2.json')
    assert m['run_id']==F2 and m['training_exit_code']==read(RUN/'exit.json')['exit_code']==134
    assert not m['training_verified'] and m['status']=='failed'
    before=sha(STATE/'jobs/F2.json')
    job=m['job'];src=ROOT/m['training_path'];source_ok(src)
    cfg=src/('configs/'+job+'.yaml')
    check=read(HERE14/'reference.json');d=HERE14/check['directory'];proof=read(d/'sealed.json')
    assert sha(d/'sealed.json')==check['sha256']==sha(PUB14/'F2-sealed.json')
    assert sha(cfg)==m['config_sha256']==sha(d/'original.yaml')
    assert sha(d/'dependencies.txt')==sha(STATE/'freeze.txt')==m['environment_sha256']
    assert tag in ('raw','ema','stop')
    name=job+('_params.pkl' if tag=='stop' else '_params_best_test.pkl')
    ck=d/name;expected=proof['mirrors'][name]
    assert sha(ck)==expected==sha(src/'outputs'/name)
    versions={k:importlib.metadata.version(k) for k in ['mujoco','mujoco-mjx','jax','jaxlib']}
    assert versions['mujoco']==versions['mujoco-mjx']=='3.17.0'
    dest=PUB14/('F2-cpu-'+tag);dest.mkdir(exist_ok=False)
    work=HERE14/('F2-cpu-'+tag);work.mkdir(exist_ok=False)
    copy=work/'evaluation-only.yaml'
    s=yaml.safe_load(cfg.read_text())
    if tag=='ema':
        assert not s.get('use_ema_params',False)
        copy.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
        assert yaml.safe_load(copy.read_text())==dict(s,use_ema_params=True)
    else:shutil.copyfile(cfg,copy)
    cmd=[sys.executable,'-B','evaluate_actuator.py','--config',str(copy),'--model_path',str(ck),
          '--output',str(work/(job+'_eval.json')),'--dump_rollout',str(work/(job+'_rollouts'))]
    t=time.monotonic()
    with (work/'console.log').open('xb') as out:
        proc=sp.run(cmd,cwd=src,stdout=out,stderr=sp.STDOUT,env=dict(os.environ,JAX_COMPILATION_CACHE_DIR=str(HERE14/'f2-cache')))
    result=dict(at=now(),elapsed_s=time.monotonic()-t,run_id=F2,training_exit_code=134,evaluator_exit=proc.returncode,
        diagnostic_only=True,formal_completion=False,source=REV,device='cpu',versions=versions,checkpoint_sha256=expected,
        role='best_test' if tag!='stop' else 'last',variant='ema' if tag=='ema' else 'raw',config_sha256=sha(cfg),
        eval_config_sha256=sha(copy),dataset_sha256=m['dataset_sha256'],verified=False)
    write(dest/'check.json',result)
    proc.check_returncode()
    assert ('Using EMA parameters' in (work/'console.log').read_text())==(tag=='ema')
    data,_,_,_,ids=analyze(src,work,job,copy,expected=2);means=aggregate(data)
    tab(dest/'tasks.tsv',data);tab(dest/'means.tsv',means);tab(dest/'files.tsv',ids)
    row,=[v for v in means if v['window']=='full' and v['subset']=='all']
    if tag=='stop':
        actual=read(work/(job+'_eval.json'));checks=[]
        for task in s['test_datasets']:
            r=actual[task];high=max(r['J'+str(i)] for i in range(1,5))
            checks.append(dict(task=task,max_joint_deg=high,grip_mm=r['J5'],has_force=r['has_force'],
                joint_pass=high<s['target_mae_threshold'],grip_pass=r['J5']<s['target_gripper_threshold'],
                force_pass=not r['has_force'] or r['Force']<s['target_force_threshold']))
        tab(dest/'stop-check.tsv',checks)
        result['passing']=sum(v['joint_pass'] and v['grip_pass'] and v['force_pass'] for v in checks)
    assert sha(ck)==expected and sha(STATE/'jobs/F2.json')==before
    result.update(verified=True,tasks=len(ids),steps=sum(v['n'] for v in ids),max_deg=max(row['J'+str(i)+'_deg'] for i in range(1,5)),
                   grip_mm=row['finger_mm'],tasks_sha256=sha(dest/'tasks.tsv'))
    write(dest/'check.json',result)
    print(tag,result['max_deg'],result['grip_mm'],result.get('passing'),flush=True)
if __name__=='__main__':
    for tag in ['stop','raw','ema']:replay(tag)
