"""CPU rollouts of unmodified frozen OMX models under two MJX versions. No queue writes."""
from fu_snapshot import *
from metrics import analyze,aggregate
import importlib.metadata as md, yaml,time
def getck(c,role):
    folder,v=frozen(c)
    if role=='public':
        name='omx_no_load_no_gripper.pkl' if c=='F1' else 'omx_weight_all_ema.pkl'
        h,={r['sha256'] for r in tsv(PUBLIC/'r0/weights.tsv') if r['file']==name}
        path=ROOT/'assets'/name
    elif role=='W4':
        assert c=='F1'
        path=BASE14/'W4-best.pkl'
        h=read(BASE14/'W4.json')['sha256']
    else:
        path=folder/(role+'.pkl');h=v['hashes'][role]['sha256']
    assert sha(path)==h
    return path,h
def replay(c,role,ema=False):
    checkcpu()
    folder,v=frozen(c);job=v['job'];src=ROOT/'runs'/v['run_id']/'code/NeuralActuator'
    source_ok(src)
    ver=md.version('mujoco-mjx')
    assert ver in ('3.10.0','3.17.0') and ver==md.version('mujoco')
    ck,h=getck(c,role)
    case=c+'-'+role+'-'+('ema' if ema else 'raw')+'-'+ver
    dst=PUB14/case
    if (dst/'check.json').exists():
        prev=read(dst/'check.json');assert prev['checkpoint_sha256']==h and prev['complete']
        return
    d=Path(tempfile.mkdtemp(prefix=case+'-',dir=BASE14))
    cfg=src/'configs'/(job+'.yaml')
    assert sha(cfg)==v['config_sha256']
    if ema:
        orig=yaml.safe_load(cfg.read_text());other=d/'evaluation-only.yaml'
        other.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
        assert yaml.safe_load(other.read_text())==dict(orig,use_ema_params=True)
        cfg=other
    start=time.monotonic()
    cmd=[sys.executable,'-B','evaluate_actuator.py','--config',str(cfg),'--model_path',str(ck),
         '--output',str(d/(job+'_eval.json')),'--dump_rollout',str(d/(job+'_rollouts'))]
    with (d/'console.log').open('xb') as out:
        proc=sp.run(cmd,cwd=src,env=dict(os.environ,JAX_COMPILATION_CACHE_DIR=str(BASE14/('cache-'+c+'-'+ver))),stdout=out,stderr=sp.STDOUT)
    proc.check_returncode()
    if ema:assert 'Using EMA parameters' in (d/'console.log').read_text()
    rows,gates,loads,changes,ids=analyze(src,d,job,cfg,expected=8 if c=='F1' else 4)
    means=aggregate(rows);full,=[r for r in means if r['window']=='full' and r['subset']=='all']
    score=max(full['J'+str(i)+'_deg'] for i in range(1,5))
    dst.mkdir(exist_ok=True)
    for name,table in [('tasks',rows),('average',means),('files',ids),('gate',gates)]:
        if table:tab(dst/(name+'.tsv'),table)
    result=dict(at=now(),code=c,run_id=v['run_id'],role=role,variant='ema' if ema else 'raw',source=REV,
                exit=proc.returncode,solver=ver,eval_config_sha256=sha(cfg),checkpoint_sha256=h,
                cpu=True,diagnostic_only=True,complete=True,task_count=len(ids),steps=sum(i['n'] for i in ids),
                max_deg=score,grip_mm=full['finger_mm'],elapsed_s=time.monotonic()-start,
                tasks_sha256=sha(dst/'tasks.tsv'),xyz_N=full.get('xyz_N'))
    assert sha(ck)==h
    write(BASE14/(case+'.json'),dict(directory=d.name))
    write(dst/'check.json',result)
    print(case,score,full['finger_mm'],result['elapsed_s'],flush=True)
if __name__=='__main__':
    c=sys.argv[1];mode=sys.argv[2]
    for role in (['last','best_test','last-ema','best_test-ema','public']+(['W4'] if c=='F1' else []) if mode=='normal' else ['last','best_test']):
        replay(c,role.removesuffix('-ema'),role.endswith('-ema'))
