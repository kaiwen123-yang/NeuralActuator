"""Independent CPU x64 inspection of the failed W1 run. Never a training-chain receipt."""
import sys, subprocess, json, os
from pathlib import Path
import yaml
from release_eval import ROOT, REV, git, digest, tab, save, now, analyze, aggregate
from compare_runs import read, j, F21, OUT


def main(run,work,out):
    incident=j(F21/'evidence/r2_incident.json')
    assert incident['last_periodic_step']==1900 and incident['queue_events'][-1].endswith('exit=1')
    src=run/incident['training']/'code/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','HEAD','--name-only','--','.')
    assert not out.is_relative_to(run) and not work.is_relative_to(run)
    out.mkdir(parents=True,exist_ok=False)
    dest=work/'w1-inspection'
    dest.mkdir(exist_ok=False)
    configs=[src/'configs/weight_all.yaml',OUT/'parameter_tracks/internal_ema.yaml']
    assert yaml.safe_load(configs[1].read_text())==dict(yaml.safe_load(configs[0].read_text()),use_ema_params=True)
    data=read(work/'reports/dev2/review-20261210/weight-final/cpu_replays.tsv')
    tb={int(t['step']):t for t in read(F21/'tables/r2_training.tsv')}
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',JAX_SKIP_CUDA_CONSTRAINTS_CHECK='1')
    def redact(s):
        for x,n in [(run,'$R1'),(work,'$WORK'),(ROOT,'$PROJECT'),(Path(sys.executable).parent.parent,'$ENV'),(Path.home(),'$HOME')]:
            s=s.replace(str(x),n)
        return s
    docs=[]
    for epoch,selector in ((1700,'best_test'),(1900,'last')):
        ck=src/'outputs'/f'weight_all_params_{selector}.pkl'
        assert digest(ck)==incident['checkpoint'][selector]['sha256']
        for variant,cfg in zip(('raw','ema'),configs):
            other,=[r for r in data if int(r['epoch'])==epoch and r['variant']==variant]
            assert other['revision']==REV and other['eval_config_sha256']==digest(cfg)
            assert other['config_sha256']==digest(configs[0]) and other['checkpoint_sha256']!=digest(ck)
            case=f'{epoch}-{variant}'
            save_dir=out/case
            save_dir.mkdir()
            local=dest/case
            local.mkdir()
            result=local/'weight_all_eval.json'
            cmd=[sys.executable,'-B','evaluate_actuator.py','--model_path',str(ck),'--config',str(cfg),
                 '--output',str(result),'--dump_rollout',str(local/'weight_all_rollouts')]
            started=now()
            res=subprocess.run(cmd,env=env,cwd=src,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            log=save_dir/'eval.txt'
            log.write_text(redact(res.stdout))
            res.check_returncode()
            assert ('Using EMA parameters' in res.stdout)==(variant=='ema')
            rows,gates,_,_,ids=analyze(src,local,'weight_all',cfg,9)
            agg=aggregate(rows)
            for name,items in [('windows',rows),('means',agg),('gate',gates),('hashes',ids)]:
                tab(save_dir/(name+'.tsv'),items)
            (save_dir/result.name).write_bytes(result.read_bytes())
            full=next(x for x in agg if x['window']=='full' and x['subset']=='all')
            loaded=next(x for x in agg if x['window']=='full' and x['subset']=='loaded')
            delta=max(abs(float(tb[epoch][f'Test/J{i}_deg'])-full[f'J{i}_deg']) for i in range(1,5))
            doc=dict(case=case,selection=selector,epoch=epoch,variant=variant,kind='failed_W1_diagnostic',
                     run=incident['training'],model_sha256=digest(ck),dev2_model_sha256=other['checkpoint_sha256'],
                     eval_config_sha256=digest(cfg),started=started,end=now(),eval_exit=res.returncode,
                     result_sha256=digest(result),log_sha256=digest(log),full_9_N=full['xyz_N'],
                     full_7_N=loaded['xyz_N'],dev2_7_N=float(other['loaded_xyz_N']),
                     personal_minus_dev2_N=loaded['xyz_N']-float(other['loaded_xyz_N']),
                     max_mean_arm_deg=max(full[f'J{i}_deg'] for i in range(1,5)),
                     finger_mm=full['finger_mm'],raw_max_joint_diff_from_training_deg=delta if variant=='raw' else None,
                     **{f'F{w}_N':next(v['xyz_N'] for v in agg if v['window']==w and v['subset']=='loaded') for w in (100,300,600)})
            docs.append(doc)
            save(save_dir/'diagnostic.json',dict(argv=list(map(redact,cmd)),platform='cpu',x64=True,**doc))
            tab(out/'summary.tsv',docs)
            print(case,doc['full_7_N'],doc['F100_N'],doc['raw_max_joint_diff_from_training_deg'],flush=True)


if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
