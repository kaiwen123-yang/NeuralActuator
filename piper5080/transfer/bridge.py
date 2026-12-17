"""Transfer in standardized coordinates. No robot connection or simulator changes."""
import io, json, hashlib, pickle, subprocess, sys
from pathlib import Path
import numpy as np
from recordings import ROOT, HERE, UP, Split, CONFIG, config, require, sha, dump, MANIFEST, REV
from train import save_file, save_pred, snapshot_hash
from engine import Engine, jax, jnp
from evaluate import raw_predictions, score, score_all, archive
from models.transformer import TransformerActuator
from flax.traverse_util import flatten_dict, unflatten_dict

HERE_B=Path(__file__).resolve().parent
REPORT=HERE.parent/'reports/piper5080-b'
R2=HERE.parent/'reports/piper5080-r2'
OLD=ROOT.parent/'private02/primary02'
OUT=ROOT.parent/'deliverablesB'
RUN=ROOT/'routeB01'
SOURCE={'fixed':'omx_no_load_no_gripper.pkl','moving':'omx_no_load_with_gripper.pkl'}
TRUSTED={'fixed':'4c5426ea22c1d46c1aad12cd094e0614540934f2d6445940118519372e6c8848',
         'moving':'ad5a99e6373b1b341b649425134dde1f1dbb3e8d754a98054805842b021f2d62'}
# Zero-based source -> target indices. Same pitch axis at the wrist is H J5.
AX=(0,1,2,4)
Y=(*AX,6)
X={s+j:t+h for s,t in [(0,0),(5,6),(10,13),(15,19),(20,25),(25,31),(31,38)]
                  for j,h in enumerate(AX)}
X.update({9:12,30:37,35:44})
assert len(X)==len(set(X.values()))==31 and set(range(36))-X.keys()=={4,14,19,24,29}

def read(p):return json.loads(p.read_text())
def versions():
    return {**snapshot_hash(),**{f:sha(HERE_B/f) for f in ['bridge.py','prepare.py','fit.py'] if (HERE_B/f).exists()}}
def gpu_check():
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
    require('RTX 5080 Laptop' in gpu and len(jax.devices())==1 and jax.default_backend()=='gpu','personal GPU required')
    for g in CONFIG:config(g)
    return gpu

class ArrayReader(pickle.Unpickler):
    def find_class(self,module,name):
        module=module.replace('numpy._core.','numpy.core.')
        if (module,name) in {('numpy.core.multiarray','_reconstruct'),('numpy','ndarray'),
                             ('numpy','dtype'),('numpy.core.numeric','_frombuffer'),('numpy.core.multiarray','scalar')}:
            return super().find_class(module,name)
        raise ValueError((module,name))

def official(name):
    path=UP/'checkpoints'/SOURCE[name]
    b=path.read_bytes()
    require(hashlib.sha256(b).hexdigest()==TRUSTED[name],'wrong pretrained file')
    obj=ArrayReader(io.BytesIO(b)).load()
    require(obj['feature_mean'].shape==obj['feature_std'].shape==(36,)
            and np.all(obj['feature_std']>0),'source normalization')
    return obj['params'] # RAW coefficients, independent fresh optimizer and EMA

def adapt(src,tmpl):
    a,b=flatten_dict(src),flatten_dict(tmpl)
    require(a.keys()==b.keys() and len(a)==85,'unexpected model tree')
    copied=0;adjusted=[];encoder=0
    moved={}
    for key,w in a.items():
        layer,leaf=key[1],key[-1]
        arr=np.asarray(w)
        z=np.zeros_like(b[key])
        require(z.dtype==arr.dtype and np.isfinite(arr).all(),'source dtype or value')
        if z.shape==arr.shape:
            z=arr.copy()
            copied+=z.size
            if layer.startswith('TransformerEncoderLayer_'):encoder+=z.size
        elif key==('params','Dense_0','kernel'):
            for u,v in X.items():z[v]=arr[u]
            adjusted.append(layer+'.'+leaf)
        elif layer in ('Dense_3','Dense_8') and leaf in ('kernel','bias'):
            z[...,list(Y)]=arr
            adjusted.append(layer+'.'+leaf)
        else:raise ValueError(key)
        moved[key]=z
    t=unflatten_dict(moved)
    require((copied,encoder,len(adjusted))==(1433476,1336320,5),'unexpected transfer ratio')
    return t,dict(whole_tensors=80,copied_whole_elements=copied,encoder_elements=encoder,
                  remapped=adjusted,all_elements=sum(int(x.size) for x in b.values()),
                  preserved_elements=copied+31*192+5*(192+1+96+1))

def equivalence(e,src,dst,ds,stats):
    # Compare mapping on real training histories and a known probe including extra joints.
    feat=ds.sample(np.random.default_rng(421),128,12)[0][:,:9]
    z=np.clip((feat-stats[0])/stats[1],-10,10)
    z=np.concatenate([z,np.random.default_rng(76).normal(size=(4,9,45))])
    x=np.zeros((len(z),9,36))
    for a,b in X.items():x[:,:,a]=z[:,:,b]
    def apply(net,p,x):
        return net.apply(p,jnp.asarray(x[:,:8].reshape(len(x),-1)),jnp.asarray(x[:,8]),None,ts=.017,training=False)
    old=apply(e.net.clone(n_joints=5),src,x)
    new=apply(e.net,dst,z)
    maxdiff=0.
    for i in range(5):
        y=np.asarray(new[i])
        if i in (0,4):y=y[:,Y]
        maxdiff=max(maxdiff,float(np.max(np.abs(y-np.asarray(old[i])))))
    require(maxdiff<1e-6 and np.all(np.asarray(new[0])[:,[3,5]]==0),'transfer behavior check')
    return maxdiff

def compatible(name,groups):
    rec=read(OLD/name/'identity.json')
    require(rec['dataset']==MANIFEST and rec['source']==REV and rec['code']==snapshot_hash(),'baseline identity')
    for tag,ds in groups.items():
        require(rec[tag]==ds.audit(),'split mismatch')
    info=read(R2/'pause.json')['groups'][name]
    for f in ('at_000500.npz','at_000500.pkl','resume.pkl'):
        require(sha(OLD/name/f)==info['hash_sha256'][f],'changed A '+f)
    mean,std=groups['train'].normalize()
    require(hashlib.sha256(mean.tobytes()+std.tobytes()).hexdigest()==read(R2/'inputs.json')[name]['stats_sha256'],'target statistics')
    return (mean,std)

def evaluate(e,name,step,p,stats,data,path):
    pred=raw_predictions(e,p,stats,data)
    table=score_all(data,pred)
    table.update({str(h):score(data,pred,h) for h in (1,10,30,200,400,500)})
    r=table['segmented']
    require(r['files']==len(data.items) and np.isfinite(r['mae']).all(),'test coverage')
    if step in (0,100,500):
        save_pred(path/f'at_{step:06d}.npz',archive(data,pred))
    saved=dict(step=step,scores=table,pass_all=bool(r['worst_arm_deg']<.8 and r['worst_slide_mm']<.15))
    dump(path/f'test_{step:06d}.json',saved)
    print('EVAL',name,step,'MAE',r['mean_arm_deg'],r['mae'][6],flush=True)
    return saved
