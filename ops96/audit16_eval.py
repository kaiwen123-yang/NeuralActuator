"""Replay full official test trajectories in isolated CPU worker directories. Zero optimizer calls."""
from audit16_capture import *
import importlib,importlib.metadata as md,time,traceback,gc,tempfile
from preflight import link_inputs
from metrics import analyze,aggregate
def cases():
    plan=[
        ['pub-omx_weight_all','W2-best_test','W1-best_test','W1-last'],
        ['pub-omx_weight_all_ema','W2-last','U1-best_test','U1-last'],
        ['pub-omx_force_sensor','S1-best_test','S1-last'],
        ['pub-omx_no_load_no_gripper','W4-best_test','W4-last','F1-best_test','F1-last'],
        ['pub-omx_pick_place','U2-best_test','U2-last','pub-omx_no_load_with_gripper','F2-best_test','F2-last'],
        ['pub-so101_weight','pub-so101_weight_extended','pub-omx_motor_condition'],
        ['pub-franka_lift_hold','P3-best_test','P3-last','P1-best_test','P2-best_test','P1-last','P2-last']
    ]
    return plan
def score(tag,field,ref=None):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and not sys.flags.optimize
    assert md.version('mujoco-mjx')==md.version('mujoco')=='3.10.0'
    if ref is None:ref=read(OUT/'capture.json')['weights'][tag]
    name=tag+'-'+field
    if (OUT/'cases'/name/'verified.json').is_file():
        prev=read(OUT/'cases'/name/'verified.json');assert prev['sha256']==ref['sha256'] and prev['field']==field
        return
    work=Path(tempfile.mkdtemp(prefix=name+'-',dir=WORK))
    link_inputs(work);os.chdir(work)
    sys.path.insert(0,str(SRC))
    import jax
    jax.config.update('jax_enable_x64',True)
    assert jax.default_backend()=='cpu' and jax.config.jax_enable_x64
    job=ref['job'];c=ref['code'];suffix=prefix(c)
    mod=importlib.import_module('evaluate_actuator'+suffix)
    assert Path(mod.__file__).resolve()==SRC/('evaluate_actuator'+suffix+'.py')
    assert sha(mod.__file__)==next(v['sha256'] for v in tsv(WORK/'before/files.tsv') if v['path']=='evaluate_actuator'+suffix+'.py')
    config=SRC/'configs'/(job+'.yaml');cfg=yaml.safe_load(config.read_text());assert sha(config)==ref['config_sha256']
    ck=DATA/(tag+'.pkl');assert sha(ck)==ref['sha256']
    assert not cfg.get('use_ema_params') and field in ['params','ema_params']
    assert not tag.endswith('_residual'),'residual requires a verified independent evaluation mapping'
    active=config
    if field=='ema_params':
        active=work/'ema-evaluation-only.yaml'
        active.write_text(config.read_text().rstrip()+'\nuse_ema_params: true\n')
        assert yaml.safe_load(active.read_text())==dict(cfg,use_ema_params=True)
    model=mod.load_model(str(ck),yaml.safe_load(active.read_text()))
    assert content(model[1])==ref[field]
    if hasattr(mod,'clear_eval_cache'):mod.clear_eval_cache()
    target=work/(job+'_eval.json')
    sys.argv=[mod.__file__,'--config',str(active),'--model_path',str(ck),'--output',str(target),
        '--dump_rollout',str(work/(job+'_rollouts'))]
    print('START',now(),name,flush=True)
    start=time.monotonic()
    mod.main()
    assert target.is_file() and sha(ck)==ref['sha256']
    results=read(target)
    expected=split(SRC,cfg)[2]
    assert all(n in results for n in expected) and all('J1' in results[n] for n in expected)
    relative=work.name
    write(WORK/(name+'.json'),dict(relative=relative,path_hash=sha(target),active_sha256=sha(active)))
    rows,gates,loads,changes,ids=analyze(SRC,work,job,active,expected=len(expected))
    dest=OUT/'cases'/name;dest.mkdir(exist_ok=True,parents=True)
    for fname,arr in [('tasks',rows),('means',aggregate(rows)),('artifacts',ids),('gate',gates)]:
        if arr:tab(dest/(fname+'.tsv'),arr)
    full={k:results[k] for k in expected}
    cond=results.get('CLASSIFICATION_J3',{}).get('accuracy')
    write(dest/'verified.json',dict(**ref,at=now(),diagnostic_only=True,training_updates=0,device='cpu',x64=True,backend='MJX',solver=md.version('mujoco-mjx'),jax=jax.__version__,field=field,
        result_sha256=sha(target),evaluator_sha256=sha(mod.__file__),tasks_sha256=sha(dest/'tasks.tsv'),eval_cfg_sha256=sha(active),
        n_tasks=len(ids),n_steps=sum(x['n'] for x in ids),condition_accuracy=cond,elapsed=round(time.monotonic()-start,4)))
    print('OK',now(),name,len(ids),flush=True)
    os.chdir(WORK);gc.collect()
def launch(names):
    fail=[]
    for tag in names:
        for field in (['params','ema_params'] if tag.startswith('pub-') or tag.split('-')[0] in ('W1','W2','W4','S1','P3','U2','F2') else ['params']):
            try:score(tag,field)
            except Exception as err:
                fail.append([tag,field,type(err).__name__]);print('FAIL',now(),fail[-1],flush=True);traceback.print_exc()
    print('FINISH',now(),fail,flush=True)
    if fail:sys.exit(2)
if __name__=='__main__':
    if sys.argv[1]=='group':launch(cases()[int(sys.argv[2])])
    else:launch(sys.argv[1:])
