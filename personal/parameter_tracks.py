"""Only the two previously unevaluated internal EMA trees. Separate from R1 and R3-R."""
import os, sys, subprocess, pickle, itertools, hashlib
from pathlib import Path
import numpy as np
import yaml
from release_eval import ROOT, REV, git, weights, analyze, aggregate, digest, save, tab, now


def flatten(tree, prefix=()):
    if isinstance(tree,dict):
        for name in sorted(tree):
            yield from flatten(tree[name],prefix+(name,))
    else:
        yield '/'.join(prefix), np.asarray(tree)


def tree_signature(tree):
    h=hashlib.sha256()
    for name,a in flatten(tree):
        h.update(repr((name,a.shape,a.dtype.str)).encode()+b'\0')
        h.update(a.tobytes())
    return h.hexdigest()


def run_checks(run,work,out):
    src=run/'upstream/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','HEAD','--name-only','--','.')
    assert not work.is_relative_to(run) and not out.is_relative_to(run)
    work.mkdir(parents=True,exist_ok=False)
    out.mkdir(parents=True,exist_ok=False)
    weights(run,work)
    paths={'raw_file':run/'extra_weights/omx_weight_all.pkl',
           'ema_file':src/'checkpoints/omx_weight_all_ema.pkl'}
    arrays={}
    trees=[]
    for label,f in paths.items():
        ck=pickle.loads(f.read_bytes())
        for k in ('params','ema_params'):
            arr=np.concatenate([a.ravel() for _,a in flatten(ck[k])])
            key=label+'.'+k
            arrays[key]=arr
            trees.append(dict(track=key,filename=f.name,file_sha256=digest(f),tree_sha256=tree_signature(ck[k]),
                              n=arr.size,mean_sha256=tree_signature(ck['feature_mean']),std_sha256=tree_signature(ck['feature_std'])))
    diffs=[]
    for (k,x),(l,y) in itertools.combinations(arrays.items(),2):
        diffs.append(dict(a=k,b=l,different=int(np.count_nonzero(x!=y)),max_abs=float(abs(x-y).max()),
                          L2=float(np.linalg.norm(x-y)),same_f32=bool(np.array_equal(x.astype('f'),y.astype('f')))))
    tab(out/'trees.tsv',trees)
    tab(out/'distances.tsv',diffs)
    assert all(not r['same_f32'] for r in diffs)
    cfg=src/'configs/weight_all.yaml'
    use=out/'internal_ema.yaml'
    use.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
    assert yaml.safe_load(use.read_text())==dict(yaml.safe_load(cfg.read_text()),use_ema_params=True)
    jobs=[]
    scores=[]
    for label,ck in paths.items():
        dest=work/label
        dest.mkdir()
        res=dest/'weight_all_eval.json'
        cmd=[sys.executable,'evaluate_actuator.py','--model_path',str(ck),'--config',str(use),
             '--output',str(res),'--dump_rollout',str(dest/'weight_all_rollouts')]
        def scrub(s):
            for key,p in [('$PROJECT',ROOT),('$R1',run),('$WORK',work),('$ENV',Path(sys.executable).parent.parent),('$HOME',Path.home())]:
                s=s.replace(str(p),key)
            return s
        start=now()
        result=subprocess.run(cmd,cwd=src,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        log=out/(label+'.txt')
        log.write_text(scrub(result.stdout))
        result.check_returncode()
        assert 'Using EMA parameters' in result.stdout
        rows,_,_,_,ids=analyze(src,dest,'weight_all',use,expected=9)
        (out/(label+'.json')).write_bytes(res.read_bytes())
        tab(out/(label+'_ids.tsv'),ids)
        scores.extend(dict(track=label+'.ema_params',**r) for r in aggregate(rows))
        jobs.append(dict(start=start,end=now(),exit=result.returncode,argv=list(map(scrub,cmd)),track=label+'.ema_params',
                         model_sha256=digest(ck),eval_sha256=digest(use),log_sha256=digest(log),result_sha256=digest(res)))
        print(jobs[-1],flush=True)
    tab(out/'diagnostic.tsv',scores)
    save(out/'run.json',jobs)


if __name__=='__main__':
    run_checks(*(Path(p).resolve() for p in sys.argv[1:]))
