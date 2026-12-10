"""Finite dependent stages of the same local experiment. Never start before the complete R2 queue exits."""
from pathlib import Path
import os,sys,json,subprocess,shutil,tempfile
import yaml
from inventory import KIT,REV,git,save,tab,split,blob
from metrics import analyze,aggregate,COUNTS,digest,weights
from eval_chain import JOBS,specs
from journal import issue

# Frozen mappings. Additional release evaluations only. No training entry point.
MAIN={'weight_all':('weight','weight_all_ft2','ema'),'force_sensor':('sensor','force_sensor','raw'),
      'no_load_no_gripper':('weight','no_load_no_gripper_ft','raw'),
      'no_load_with_gripper':('free','no_load_with_gripper','raw'),
      'motor_condition':('motor','motor_condition','raw'),'so101_weight':('so101','so101_weight','raw'),
      'franka_lift_hold':('franka','franka_lift_hold_ft2','raw')}
EXTRA={'weight_all':'omx_weight_all.pkl','pick_place':'omx_pick_place.pkl','so101_extended':'so101_weight_extended.pkl'}
ROUTE=('R3-R','R4')
def env():
    clean={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD')}
    clean.update(PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',
                 CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
    return clean
def finished(q):
    rows=[line.split('\t')[1:] for line in (q/'events.tsv').read_text().splitlines()]
    expected=[[k,step] for k in JOBS for step in ('start','trained','evaluated')]
    return rows==expected+[['R2','complete'],['queue','exit=0']]
def evaluate(src,group,ck,variant,local,pub):
    """Use the official CLI. Caller selects a frozen checkpoint and confines NPZ to local."""
    local.mkdir(parents=True,exist_ok=False);pub.mkdir(parents=True,exist_ok=False)
    _,_,_,script,cfg=specs(src,group)
    if variant=='ema':
        doc=yaml.safe_load(cfg.read_text())
        assert not doc.get('use_ema_params',False)
        use=local/'ema.yaml'
        use.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
        assert yaml.safe_load(use.read_text())==dict(doc,use_ema_params=True)
    else:use=cfg
    result=local/f'{group}_eval.json'
    cmd=[sys.executable,script,'--model_path',str(ck),'--config',str(use),'--output',str(result),
         '--dump_rollout',str(local/f'{group}_rollouts')]
    with (local/'eval.log').open('w') as stream:
        subprocess.run(cmd,cwd=src,env=env(),stdout=stream,stderr=subprocess.STDOUT,check=True)
    if variant=='ema':assert 'Using EMA parameters' in (local/'eval.log').read_text()
    rows,gates,loads,changes,ids=analyze(src,local,group,use,expected=COUNTS.get(group))
    for name,data in [('tasks',rows),('means',aggregate(rows)),('gate',gates),('payload',loads),('transitions',changes),('artifacts',ids)]:
        if data:tab(pub/(name+'.tsv'),data)
    shutil.copyfile(result,pub/result.name)
    save(pub/'model.json',dict(checkpoint=ck.name,sha256=digest(ck),variant=variant,config=digest(use),tasks=len(ids)))
    return len(ids)

def audit_inputs(run):
    src=run/'upstream/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','HEAD','--name-only','--','.')
    assert set(MAIN)==set(COUNTS)
    assert len(JOBS)==8 and sum(map(len,JOBS.values()))==16
    for g,(chain,job,variant) in MAIN.items():
        assert job in JOBS[chain] and specs(src,job)[0]==g
        cfg=yaml.safe_load((src/'configs'/f'{g}.yaml').read_text())
        assert len(split(src,cfg)[2])==COUNTS[g]
    for g in EXTRA:specs(src,g)
    with tempfile.TemporaryDirectory(dir=run) as tmp:weights(run,Path(tmp))
    print('Original sources, mappings and eleven published weights verified.',flush=True)

def verified_roots(run):
    roots={}
    for chain,jobs in JOBS.items():
        ck,=run.glob('NA-R2-'+chain+'-*/evaluated-*/complete.json')
        root=ck.parent;src=root.parent/'code/NeuralActuator'
        assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','HEAD','--name-only','--','.')
        entries=json.loads((root/'checkpoints.json').read_text())
        assert json.loads(ck.read_text())==dict(chain=chain,count=len(entries))
        manifest={s.split(maxsplit=1)[1]:s.split()[0] for s in (root.parent/'produced.sha256').read_text().splitlines()}
        expected=[]
        for job in jobs:
            group,selection,path,script,cfg=specs(src,job)
            train=src/'configs'/f'{job}.yaml';conf=yaml.safe_load(train.read_text())
            source_hash=digest(path)
            assert manifest[str(path.relative_to(src))]==source_hash
            parent=conf.get('resume_from')
            if parent:assert digest(src/parent)==manifest[parent]
            for variant in (['raw','ema'] if conf.get('ema_decay',0)>0 else ['raw']):
                expected.append((job,variant))
                e,=[v for v in entries if (v['job'],v['variant'])==(job,variant)]
                assert e['selection']==selection and e['sha256']==source_hash and e['config_sha256']==digest(train)
                assert e['parent']==parent and e['parent_sha256']==manifest.get(parent)
                dest=root/job/variant;assert e['result']==str(dest.relative_to(root))
                use=cfg if variant=='raw' else dest/'eval_ema.yaml'
                assert digest(use)==e['eval_sha256']
                if variant=='ema':assert yaml.safe_load(use.read_text())==dict(yaml.safe_load(cfg.read_text()),use_ema_params=True)
                assert ('Using EMA parameters' in (dest/'eval.log').read_text())==(variant=='ema')
                assert e['tasks']==len(split(src,yaml.safe_load(cfg.read_text()))[2])
                assert (dest/'tasks.tsv').is_file() and (dest/f'{group}_eval.json').is_file()
        assert [(x['job'],x['variant']) for x in entries]==expected
        roots[chain]=root
    return roots

def stages(q):
    if not finished(q):raise RuntimeError('Original R2 work is incomplete. No dependent evaluation.')
    run=q.parent;src=run/'upstream/NeuralActuator'
    audit_inputs(run)
    roots=verified_roots(run)
    base=run/'after-r2'
    base.mkdir(exist_ok=False)
    subprocess.run([sys.executable,'-B',str(KIT/'gpu_check.py')],env=env(),check=True)
    print('R3-R: additional author checkpoints',flush=True)
    total=0
    for group,filename in EXTRA.items():
        total+=evaluate(src,group,run/'extra_weights'/filename,'raw',base/'extra'/group,base/'extra-public'/group)
    assert total==24
    issue(q,'R3-R','R3-R 复算三个补充发布模型。OMX 原始载荷、抓放子集和十任务 SO-101 共 24 条，已检查原始轨迹与误差。',base/'extra-public')
    from final_tables import report
    report(run,roots,base/'extra-public',base/'r4')
    issue(q,'R4','R4 汇总公开权重和原配置自训的离线结果，补充发布模型单独报告。未公开实验和实机阶段保留各自的验收条件。',base/'r4')
    (base/'complete').write_text('R4\n')
if __name__=='__main__':
    raise SystemExit('Use the single native/follow.py attachment for this run. No standalone follow or training.')
