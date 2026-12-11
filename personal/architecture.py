"""Structural verification only, no fitting. Keep official model classes and config defaults."""
import csv, pickle, sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from release_eval import ROOT, REV, EXTRA, git, digest, save, tab
from parameter_tracks import tree_signature, flatten
from metrics import WEIGHTS


def main(run,dev,out):
    assert jax.default_backend()=='cpu'
    src=run/'upstream/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','HEAD','--name-only','--','.')
    sys.path.insert(0,str(src))
    from models import create_model
    import evaluate_actuator as ev
    import evaluate_actuator_so101 as so
    import evaluate_actuator_franka as fr
    out.mkdir(exist_ok=True,parents=True)
    hashes={n:h for h,n in map(str.split,(ROOT/'weights.sha256').read_text().splitlines())}
    assets=[]
    for name,h in sorted(hashes.items()):
        path=src/'checkpoints'/name if name in WEIGHTS.values() else run/'extra_weights'/name
        assert digest(path)==h
        ck=pickle.loads(path.read_bytes())
        group=next((k for k,v in WEIGHTS.items() if v==name),None) or next((k for k,v in EXTRA.items() if v[0]==name),None)
        info=dict(checkpoint=name,sha256=h,source='https://huggingface.co/frankzydou/NeuralActuator/blob/cd58d48d465450ffb734ed8ba22e48266ccdb2f2/'+name,
                  params_sha256=tree_signature(ck['params']),ema_params_sha256=tree_signature(ck['ema_params']),
                  normalized=('feature_mean' in ck),parameters=sum(v.size for _,v in flatten(ck['params'])),
                  config=group,status='loaded' if group else 'no unique config')
        assets.append(info)
        if not group: continue
        path_cfg=src/'configs'/f'{group}.yaml'
        cfg=yaml.safe_load(path_cfg.read_text())
        evaluator=so if name.startswith('so101') else fr if name.startswith('franka') else ev
        model,params,hist,dim,*stats=evaluator.load_model(str(path),cfg)
        assert tree_signature(params)==info['params_sha256'] and hist==8
        args=(jax.ShapeDtypeStruct((1,hist*dim),jnp.float32),jax.ShapeDtypeStruct((1,dim),jnp.float32))
        def predict(p,hist,current):
            return model.apply(p,hist,current,None,ts=cfg['data_dt'],training=False)
        result=jax.eval_shape(predict,params,*args)
        assert result[5] is None
        n={'franka':7,'so101':6,'omx':5}[name.split('_')[0]]
        assert [x.shape[-1] for x in result[:5]]==[n,3,3,1,n]
        info.update(tokens=hist+1,dim=dim,effort=n,gated_force=3,raw_force=3,contact=1,condition=n,
                    eval_path=Path(evaluator.__file__).name,config_sha256=digest(path_cfg))
        if group=='weight_all' and name==WEIGHTS[group]:
            analysis=jax.jit(predict).lower(params,*args).cost_analysis()
            if isinstance(analysis,list): analysis=analysis[0]
            save(out/'cost.json',dict(backend=jax.default_backend(),jax=jax.__version__,batch=1,
                 checkpoint=name,lowered_flops=analysis.get('flops'),transcendentals=analysis.get('transcendentals'),
                 forward_only=True,source='JAX lower().cost_analysis(), CPU graph, no compilation timing'))
    tab(out/'models.tsv',assets)
    results=[]
    for arch,hidden,latent,lr,shown in [('mlp',416,208,3e-5,1.14),('gru',325,162,1e-4,1.43),
                                      ('lstm',275,137,1e-4,1.44),('transformer',192,96,1e-4,1.44)]:
        # The GRU and LSTM class default and the train.py fallback differ. Document both, never fit or select.
        for mode in (['class_default','trainer_fallback'] if arch in ('gru','lstm') else ['paper']):
            cfg=dict(model_type=arch,hidden_dim=hidden,latent_dim=latent,dropout_rate=.1)
            if arch=='transformer': cfg.update(num_layers=4,num_heads=4,d_ff=384,pool_type='mean',use_gated_attention=True)
            if mode=='trainer_fallback': cfg.update(num_layers=2)
            model=create_model(**cfg)
            def check(hist,current):
                return model.init_with_output(jax.random.PRNGKey(0),hist,current,None,ts=.017,training=False)
            outputs,params=jax.eval_shape(check,jax.ShapeDtypeStruct((1,288),jnp.float32),jax.ShapeDtypeStruct((1,36),jnp.float32))
            count=sum(v.size for v in jax.tree.leaves(params))
            results.append(dict(arch=arch,constructor=mode,layers=getattr(model,'num_layers',None),hidden=hidden,latent=latent,
                 paper_lr=lr,paper_params_M=shown,count=count,diff_vs_display=count-round(shown*1e6),
                 delta_vs_transformer_pct=100*(count/1441838-1),shapes=str([a.shape for a in outputs[:5]])))
    assert results[-1]['count']==1441838
    tab(out/'appendix_D.tsv',results)
    times=[]
    for label,d in [('personal',ROOT/'reports/phase1/r1'),('dev2',dev/'reports/dev2/r1')]:
        import json
        meta=json.loads((d/'latency.json').read_text())
        with (d/'timings.tsv').open() as f:
            data=list(csv.DictReader(f,delimiter='\t'))
        for row in meta['results']:
            a=[float(t['ms']) for t in data if t['scope']==row['scope'] and int(t['batch'])==row['batch']]
            assert len(a)==meta['repeats']==1000
            np.testing.assert_allclose([np.mean(a),np.percentile(a,95)],[row['mean_ms'],row['p95_ms']])
            times.append(dict(platform=label,device=meta['device'],warmup=meta['warmup'],samples=len(a),**row))
    tab(out/'latencies.tsv',times)
    print(results)


if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
