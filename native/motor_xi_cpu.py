"""Original motor CLI in a CPU-only JAX environment. Inputs are immutable snapshots, never live trainer files."""
from pathlib import Path
import os,sys,json,hashlib,subprocess,time,yaml,shutil,fcntl
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[1]
REV='3926da3d8631fbe7d7f42ac6f6d116608a001d03'
CFG='0cdcff7f78b5d2867431378768245de0534813c3da31ce6c42681babc482954b'
CLI='120b1f771751788e4174fa9225fe34117d56263a9fae8fbd9a877e32de9c54de'
REF='1a4886b324fc51d0867dd5156599c03a373d6df03f02e2f089c285c64d67a291'
def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def main(snap):
    meta=json.loads((snap/'capture.json').read_text())
    assert meta['snapshot']==snap.name and set(meta['files'])=={'best_train','best_test','last'}
    r=snap.parent;src=r/'upstream/NeuralActuator'
    lock=(snap/'assess.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()==REV
    subprocess.run(['git','-C',src,'diff','--exit-code','HEAD','--','.'],check=True)
    cfg=src/'configs/motor_condition.yaml';script=src/'evaluate_actuator.py'
    assert sha(cfg)==CFG and sha(script)==CLI
    ref=src/'checkpoints/omx_motor_condition.pkl'
    assert sha(ref)==REF and (REF+'  '+ref.name) in (ROOT/'weights.sha256').read_text().splitlines()
    inputs=yaml.safe_load(cfg.read_text());assert not inputs.get('use_ema_params',False)
    assert len(inputs['test_datasets'])==4
    manifest={p:h for h,p in (l.split('  ')for l in (ROOT/'csv_git_blobs.txt').read_text().splitlines())}
    for p in inputs['test_datasets'].values():
        raw=(src/p).read_bytes()
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==manifest[p]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_PLATFORM_NAME='cpu',JAX_SKIP_CUDA_CONSTRAINTS_CHECK='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    for k in ('JAX_ENABLE_X64','PYTHONPATH','PYTHONHOME'):env.pop(k,None)
    runner="""import json,jax,runpy,sys,os
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and jax.default_backend()=='cpu' and all(d.platform=='cpu' for d in jax.devices())
print('JAX_DEVICES',jax.devices(),'JAX_X64',jax.config.x64_enabled,flush=True)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
    selected=[(k,v)for k in ['best_train','best_test','last'] for v in ['raw','ema']]
    selected.insert(2,('official','raw'))
    for sel,variant in selected:
        ck=ref if sel=='official' else snap/'weights'/meta['files'][sel]['file']
        expected=REF if sel=='official' else meta['files'][sel]['sha256']
        assert sha(ck)==expected
        tag=sel+'-'+variant
        dest=snap/'eval'/tag;dest.mkdir(exist_ok=False,parents=True)
        use=cfg
        if variant=='ema':
            use=dest/'motor_condition_ema.yaml'
            use.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
            assert yaml.safe_load(use.read_text())==dict(inputs,use_ema_params=True)
        out=dest/'motor_condition_eval.json';log=dest/'eval.log'
        args=['evaluate_actuator.py','--model_path',str(ck),'--config',str(use),'--output',str(out),'--dump_rollout',str(dest/'motor_condition_rollouts')]
        rec=dict(selection=sel,variant=variant,started=stamp(),sha256=expected,source=REV,cli_sha256=CLI,base_config=CFG,eval_config=sha(use),script='evaluate_actuator.py',device='CPU',backend='MJX')
        print(stamp(),tag,'start',flush=True)
        with log.open('x')as f:
            result=subprocess.run([sys.executable,'-B','-c',runner,*args],cwd=src,env=env,stdout=f,stderr=subprocess.STDOUT)
        rec['exit_code']=result.returncode;rec['ended']=stamp()
        save(dest/'run.json',rec)
        result.check_returncode()
        t=log.read_text()
        assert 'JAX_DEVICES [CpuDevice' in t and 'JAX_X64 False' in t
        assert ('Using EMA parameters from checkpoint' in t)==(variant=='ema')
        assert 'feature normalization stats' in t and sha(ck)==expected and sha(cfg)==CFG
        j=json.loads(out.read_text());assert j['CLASSIFICATION_J3']['n_samples']==5062
        assert set(k for k,v in j.items() if 'n_steps' in v and k!='AVERAGE')==set(inputs['test_datasets'])
        assert len(list((dest/'motor_condition_rollouts').glob('*_rollout.npz')))==4
        rec['json_sha256']=sha(out);rec['check']='pass';save(dest/'run.json',rec)
        print(stamp(),tag,'done',j['CLASSIFICATION_J3'],flush=True)
    subprocess.run(['git','-C',src,'diff','--exit-code','HEAD','--','.'],check=True)
    (snap/'complete').write_text(stamp()+'\n')
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
