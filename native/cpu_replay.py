"""Secondary MJX replay on CPU only, using frozen checkpoints and unchanged author evaluation code."""
from pathlib import Path
import hashlib,json,os,sys,subprocess,pickle,shutil
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import jax, numpy as np, yaml
kit=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(kit/'offline'))
from inventory import REV,git,save,tab
from metrics import analyze,aggregate,digest
def tree_sha(a):
    h=hashlib.sha256()
    for path,leaf in jax.tree_util.tree_flatten_with_path(a)[0]:
        v=np.asarray(leaf)
        assert np.isfinite(v).all()
        h.update(repr((jax.tree_util.keystr(path),v.shape,str(v.dtype))).encode())
        h.update(v.tobytes())
    return h.hexdigest()
def run(r,epoch,variant):
    assert jax.default_backend()=='cpu' and all(d.platform=='cpu' for d in jax.devices())
    assert variant in ['raw','ema']
    src=r/'NA-R2-weight-YQEk7PpK/code/NeuralActuator';review=r/'review'
    assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','--name-only','HEAD','--','.')
    if epoch==1500:
        root=review/'initial-km1otmcs'
        ck=root/'weight_all_params_best_test.pkl'
        sha=next(x['sha256'] for x in json.loads((root/'index.json').read_text()) if x['file']==ck.name)
        assert sha=='8bb8565f6bc476e22fedeb8ba83c091d13def149323f40ec7d40170725af3da3'
    else:
        ck=review/f'epoch-{epoch}'/'weight_all_params_last.pkl'
        sha,={x['sha256'] for x in map(json.loads,(review/'events.jsonl').read_text().splitlines()) if x.get('kind')=='checkpoint' and x.get('epoch')==epoch}
    assert digest(ck)==sha
    out=review/f'cpu-{epoch}-{variant}';out.mkdir(exist_ok=False)
    with ck.open('rb') as f:obj=pickle.load(f)
    assert set(['params','ema_params','feature_mean','feature_std'])<=set(obj)
    cfg=src/'configs/weight_all.yaml';c=yaml.safe_load(cfg.read_text());assert not c.get('use_ema_params',False)
    assert digest(cfg)=='661dcce5c756e32e6eca565d11f26ac1c4b3333655b793183659bd7784cfad69'
    doc=dict(epoch=epoch,variant=variant,stage='R2-W CPU diagnostic',device='cpu',jax=jax.__version__,jax_x64=bool(jax.config.x64_enabled),
        revision=REV,checkpoint_sha256=sha,config_sha256=digest(cfg),raw_tree_sha256=tree_sha(obj['params']),ema_tree_sha256=tree_sha(obj['ema_params']),
        normalization_sha256=tree_sha((obj['feature_mean'],obj['feature_std'])),parent=None)
    if variant=='ema':
        c['use_ema_params']=True
        dest=out/'eval-ema.yaml';dest.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
        assert yaml.safe_load(dest.read_text())==c
        cfg=dest
    doc['eval_config_sha256']=digest(cfg)
    save(out/'metadata.json',doc)
    with (out/'evaluate.log').open('x') as f:
        subprocess.run([sys.executable,'-B','evaluate_actuator.py','--model_path',str(ck),'--config',str(cfg),
                        '--output',str(out/'weight_all_eval.json'),'--dump_rollout',str(out/'weight_all_rollouts')],
                        cwd=src,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert ('Using EMA parameters' in (out/'evaluate.log').read_text())==(variant=='ema')
    rows,gates,payload,trans,ids=analyze(src,out,'weight_all',cfg,9)
    agg=aggregate(rows)
    for name,data in [('tasks',rows),('means',agg),('gate',gates),('payload',payload),('transitions',trans),('artifacts',ids)]:tab(out/(name+'.tsv'),data)
    full=next(x for x in agg if x['window']=='full' and x['subset']=='all')
    loaded=next(x for x in agg if x['window']=='full' and x['subset']=='loaded')
    gate=next(x for x in gates if x['task']=='POOL' and x['subset']=='loaded')
    empty=next(x for x in gates if x['task']=='POOL' and x['subset']=='empty')
    doc.update(all_xyz_N=full['xyz_N'],all_Fz_N=full['Fz_N'],loaded_xyz_N=loaded['xyz_N'],loaded_Fz_N=loaded['Fz_N'],
       tagged_fz_N=float(np.mean([p['tagged_z_mae_N'] for p in payload if p['tagged']])),gate_recall=gate['recall'],gate_precision=gate['precision'],
       gate_tp=gate['tp'],gate_tn=gate['tn'],gate_fn=gate['fn'],gate_fp=gate['fp'],empty_fp=empty['fp'],empty_n=empty['n'],finger_mm=full['finger_mm'],
       **{f'J{i}_deg':full[f'J{i}_deg'] for i in range(1,5)})
    assert digest(ck)==sha and not git(src,'diff','--name-only','HEAD','--','.')
    save(out/'done.json',doc);print(doc,flush=True)
if __name__=='__main__':
    r=Path(sys.argv[1]).resolve()
    for arg in sys.argv[2:]:
        n,v=arg.split('-');run(r,int(n),v)
