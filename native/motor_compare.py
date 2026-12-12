"""Run the frozen motor checkpoints on CPU with the author's original CLI."""
from pathlib import Path
import json, os, sys, subprocess
import yaml
from motor_xi_cpu import CFG, CLI, REF, REV, ROOT, sha, save, stamp

BEST = 'motor_condition_params_best_train.pkl'
EXPECTED = {
    '31165': '70b3a21315b631c29efbddb81f220a21fc38b5dd85aec3714f45f677662cb348',
    '26500': 'd97defbf3c8d50d1693dce64fb0454e67a24cf7b87aba48e9e70d04b2974c4b5',
    'official': REF,
}
RUN = """import jax, runpy, sys, os
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and jax.default_backend()=='cpu'
assert all(d.platform=='cpu' for d in jax.devices()) and not jax.config.x64_enabled
print('JAX_DEVICES',jax.devices(),'JAX_X64',jax.config.x64_enabled,flush=True)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""

def inputs(d,c):
    u=d.parent/'upstream/NeuralActuator'
    assert c.parent==d.parent
    assert subprocess.check_output(['git','-C',u,'rev-parse','HEAD'],text=True).strip()==REV
    subprocess.run(['git','-C',u,'diff','--exit-code','HEAD','--','.'],check=True)
    cfg=u/'configs/motor_condition.yaml'
    assert sha(cfg)==CFG and sha(u/'evaluate_actuator.py')==CLI
    conf=yaml.safe_load(cfg.read_text())
    assert not conf.get('use_ema_params',False) and len(conf['test_datasets'])==4
    manifest={p:h for h,p in (s.split('  ') for s in (ROOT/'csv_git_blobs.txt').read_text().splitlines())}
    for p in conf['test_datasets'].values():
        assert subprocess.check_output(['git','-C',u,'hash-object',p],text=True).strip()==manifest[p]
    assert json.loads((c/'epoch-mapping.json').read_text())['best_train']['inferred_zero_based_epoch']==26500
    weights={'31165':d/'weights'/BEST,'26500':c/'weights'/BEST,'official':u/'checkpoints/omx_motor_condition.pkl'}
    assert {k:sha(f) for k,f in weights.items()}==EXPECTED
    return u, cfg, conf, weights

def main(d,c):
    u,cfg,conf,weights=inputs(d,c)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_PLATFORM_NAME='cpu',
             JAX_SKIP_CUDA_CONSTRAINTS_CHECK='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    for k in ('JAX_ENABLE_X64','PYTHONPATH','PYTHONHOME'):
        env.pop(k,None)
    (d/'eval').mkdir()
    for name,ck in weights.items():
        for v in ('raw','ema'):
            tag=name+'-'+v
            dest=d/'eval'/tag
            dest.mkdir()
            use=cfg
            if v=='ema':
                use=dest/'motor_condition_ema.yaml'
                use.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
                assert yaml.safe_load(use.read_text())==dict(conf,use_ema_params=True)
            out=dest/'motor_condition_eval.json'
            args=['evaluate_actuator.py','--model_path',str(ck),'--config',str(use),
                  '--output',str(out),'--dump_rollout',str(dest/'motor_condition_rollouts')]
            rec=dict(case=tag,started=stamp(),sha256=sha(ck),source=REV,cli_sha256=CLI,
                     base_config=CFG,eval_config=sha(use),script=args[0],device='CPU',backend='MJX')
            print(stamp(),tag,'start',flush=True)
            with (dest/'eval.log').open('x') as f:
                run=subprocess.run([sys.executable,'-B','-c',RUN,*args],cwd=u,env=env,
                                   stdout=f,stderr=subprocess.STDOUT)
            rec.update(exit_code=run.returncode,ended=stamp())
            save(dest/'run.json',rec)
            run.check_returncode()
            log=(dest/'eval.log').read_text()
            assert 'JAX_DEVICES [CpuDevice' in log and 'JAX_X64 False' in log
            assert ('Using EMA parameters from checkpoint' in log)==(v=='ema')
            assert 'feature normalization stats' in log and sha(ck)==EXPECTED[name]
            data=json.loads(out.read_text())
            assert data['CLASSIFICATION_J3']['n_samples']==5062
            assert set(k for k,t in data.items() if 'n_steps' in t and k!='AVERAGE')==set(conf['test_datasets'])
            assert len(list((dest/'motor_condition_rollouts').glob('*_rollout.npz')))==4
            rec.update(json_sha256=sha(out),check='pass')
            save(dest/'run.json',rec)
            print(stamp(),tag,'done',data['CLASSIFICATION_J3'],flush=True)
    inputs(d,c)
    (d/'complete').write_text(stamp()+'\n')

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    main(*(Path(p).resolve() for p in sys.argv[1:]))
