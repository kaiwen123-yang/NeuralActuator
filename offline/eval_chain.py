"""Evaluate completed R2 stages only, using whitelisted author scripts and explicit, verified checkpoints."""
from pathlib import Path
import sys, subprocess, json, shutil, tempfile
import yaml
from inventory import REV,git,save,tab
from metrics import aggregate,analyze,digest

JOBS={'weight':['weight_all','weight_all_ft1','weight_all_ft2','no_load_no_gripper_ft'],
      'sensor':['force_sensor'],'free':['no_load_no_gripper','no_load_with_gripper'],
      'motor':['motor_condition'],'so101':['so101_weight'],
      'franka':['franka_lift_hold','franka_lift_hold_ft1','franka_lift_hold_ft2'],
      'subsets':['lift_hold','pick_place'],'so101_extended':['so101_extended','so101_extended_ft']}
def specs(src,job):
    group=job.split('_ft')[0]
    selector='best_train' if job=='motor_condition' else 'best_test'
    ck=src/'outputs'/f'{job}_params_{selector}.pkl'
    module='evaluate_actuator'+('_so101' if job.startswith('so101') else '_franka' if job.startswith('franka') else '')+'.py'
    cfg=src/'configs'/f'{group}.yaml'
    assert (src/module).exists() and cfg.exists()
    script=(src/f'scripts/eval_{group}.sh').read_text()
    assert module in script and 'configs/'+cfg.name in script
    return group,selector,ck,module,cfg
def main(run,chain):
    src=run/'code/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV
    assert not git(src,'diff','HEAD','--name-only','--','.')
    hashes={k:h for h,k in (s.split(maxsplit=1) for s in (run/'produced.sha256').read_text().splitlines())}
    target=Path(tempfile.mkdtemp(prefix='evaluated-',dir=run))
    entries=[]
    for job in JOBS[chain]:
        group,selection,ck,script,cfg=specs(src,job)
        assert hashes[str(ck.relative_to(src))]==digest(ck)
        train=src/'configs'/f'{job}.yaml'
        conf=yaml.safe_load(train.read_text())
        par=conf.get('resume_from')
        if par: assert hashes[par]==digest(src/par)
        for variant in (['raw','ema'] if conf.get('ema_decay',0)>0 else ['raw']):
            dest=target/job/variant
            dest.mkdir(parents=True)
            use=cfg
            if variant=='ema':
                # Load the stored EMA through the author's own evaluator option.
                base=yaml.safe_load(cfg.read_text())
                assert not base.get('use_ema_params',False)
                use=dest/'eval_ema.yaml'
                use.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
                assert {k:v for k,v in yaml.safe_load(use.read_text()).items() if k!='use_ema_params'}==base
            cmd=[sys.executable,script,'--model_path',str(ck),'--config',str(use),
                 '--output',str(dest/f'{group}_eval.json'),'--dump_rollout',str(dest/f'{group}_rollouts')]
            print(job,selection,variant,ck.name,flush=True)
            with (dest/'eval.log').open('w') as stream:
                subprocess.run(cmd,cwd=src,stdout=stream,stderr=subprocess.STDOUT,check=True)
            if variant=='ema' and 'Using EMA parameters' not in (dest/'eval.log').read_text():
                raise RuntimeError('EMA was not selected')
            rows,gates,loads,changes,ids=analyze(src,dest,group,use)
            for name,data in [('tasks',rows),('means',aggregate(rows)),('gate',gates),('payload',loads),
                              ('transitions',changes),('artifacts',ids)]:
                if data: tab(dest/(name+'.tsv'),data)
            entries.append(dict(job=job,selection=selection,variant=variant,sha256=digest(ck),
                           config_sha256=digest(train),eval_sha256=digest(use),tasks=len(ids),
                           parent=par,parent_sha256=hashes.get(par),result=str(dest.relative_to(target))))
            save(target/'checkpoints.json',entries)
    save(target/'complete.json',dict(chain=chain,count=len(entries)))
    print(target)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),sys.argv[2])
