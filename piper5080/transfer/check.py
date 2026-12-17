"""Independent audit. Reads locally written states; never imports a hardware driver."""
import argparse
import fcntl
import math
from bridge import *
from fit import open_ours, N, LOCKED
from plant import make
from range_check import report as limits

def identical(a,b):
    return jax.tree.structure(a)==jax.tree.structure(b) and all(
        np.array_equal(x,y) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))

def replay(mode,groups,latest,depth):
    # Reconstruct every sampled interval from the recorded seed, including validation.
    a=read(R2/'pause.json')['groups'][mode]
    require(sha(OLD/mode/'resume.pkl')==a['hash_sha256']['resume.pkl'],'A state changed')
    scratch=open_ours(OLD/mode/'resume.pkl')
    require(scratch['next']==501,'A step index')
    rand=np.random.default_rng(0)
    key,_=jax.random.split(jax.random.PRNGKey(0))
    train_count=val_count=0
    bounds={k:{lo:hi for chunks in s.paths for lo,hi in chunks} for k,s in groups.items()}
    digest=hashlib.sha256()
    for i in range(501):
        for k,h in [('train',128)]+([('validation',256)] if i%10==0 else []):
            ids,starts=groups[k].draw(rand,h,16)
            key,_=jax.random.split(key)
            if i<depth:
                require(all(start<=idx and idx+h<bounds[k][start] for idx,start in zip(ids,starts)),'crossed a break')
                digest.update(ids.tobytes()+starts.tobytes())
                if k=='train':train_count+=len(ids)
                else:val_count+=len(ids)
        if i+1==latest['updates']:
            require(latest['random']==rand.bit_generator.state and np.array_equal(latest['key'],key),'B random state mismatch')
    require(scratch['random']==rand.bit_generator.state and np.array_equal(scratch['key'],key),'A random state mismatch')
    return dict(train_windows=train_count,validation_windows=val_count,indices_sha256=digest.hexdigest(),
                matched_initial_draws=depth,reference_updates=501,verified_B_at=latest['updates'])

def check_data(group):
    tr,va,te=[group[k] for k in ('train','validation','test')]
    require(len(set(tr.names+va.names+te.names))==sum(len(t.items) for t in group.values()),'split leak')
    for ds in group.values():
        for item in ds.items:
            for a,b in item['segs']:
                require(item['ok'][a:b].all() and np.all(np.diff(item['t'][a:b])==17000000),'bad interval')
    c=limits(np.vstack([tr.Q[:,:6],va.Q[:,:6]]),make().jnt_range[:6])
    require(c['passed'],'boundaries')

def rollout(maskdata,ds,scores):
    # Recompute the seven errors directly from the array archive; exclude anchors.
    number=segments=0;errors=[];matched={}
    with np.load(maskdata,allow_pickle=False) as data:
        for r in ds.items:
            name=r['id'];start=data[name+'_start'];pred=data[name+'_q'];u=data[name+'_u']
            q=r['state']
            valid=np.zeros(len(q),bool);origin=valid.copy();act=valid.copy()
            for a,b in r['segs']:
                if b-a<=1:continue
                valid[a+1:b]=True;act[a:b-1]=True;origin[a]=True;segments+=1
            require(np.array_equal(origin,start) and np.array_equal(q[origin],pred[origin]),'bad reset')
            require(np.array_equal(np.isfinite(pred).all(1),valid|origin),'bad rollout extent')
            require(np.array_equal(np.isfinite(u).all(1),act),'command coverage')
            d=np.abs(pred[valid]-q[valid])
            err=np.r_[np.rad2deg(d[:,:6]).mean(0),1000*d[:,6].mean()]
            item=scores['tasks'][name]
            require(len(d)==item['n'] and np.allclose(err,item['mae'],rtol=1e-9,atol=1e-9),'per-file mismatch')
            errors.append(err);number+=len(d)
            matched[name]=hashlib.sha256(start.tobytes()+valid.tobytes()+q[start].tobytes()).hexdigest()
    require(number==scores['steps'] and np.allclose(np.mean(errors,0),scores['mae'],rtol=1e-9,atol=1e-9),'group mismatch')
    return dict(segments=segments,files=len(errors),scored_steps=number,score_reproduced=True,
                start_mask_sha256=hashlib.sha256(json.dumps(matched,sort_keys=True).encode()).hexdigest())

def check(mode,step,init):
    folder=RUN/mode
    ds={k:Split(mode,k) for k in ('train','validation','test')}
    st=compatible(mode,ds)
    check_data(ds)
    meta=read(folder/'identity.json')
    require(meta['code']==versions(),'code drift')
    src=official(mode)['params']
    ck=open_ours(folder/'at_000000.pkl')
    require(sha(folder/'at_000000.pkl')==init['converted_sha256']==meta['initial'],'converted weights')
    z=ck['params']['params']
    inds=[0,1,2,4,None,6,7,8,10,12,13,14,15,17,None,19,20,21,23,None,25,26,27,29,None,
          31,32,33,35,None,37,38,39,40,42,44]
    inp=np.zeros((45,192),np.float32)
    for i,j in enumerate(inds):
        if j is not None:inp[j]=src['Dense_0']['kernel'][i]
    require(np.array_equal(z['Dense_0']['kernel'],inp),'feature permutation')
    for layer in ('Dense_3','Dense_8'):
        for name,w in src[layer].items():
            require(np.array_equal(z[layer][name][...,[0,1,2,4,6]],w),'output remap')
            require(np.all(z[layer][name][...,[3,5]]==0),'new roll axis not zero')
    for k,v in flatten_dict(z).items():
        if v.shape==flatten_dict(src)[k].shape:require(np.array_equal(v,flatten_dict(src)[k]),'copied tensor')
    baseline=OLD/mode/'at_000500.npz'
    origin=rollout(baseline,ds['test'],read(OLD/mode/'test_000500.json')['scores']['segmented'])
    require(origin==rollout(folder/'at_000000.npz',ds['test'],read(folder/'test_000000.json')['scores']['segmented']),'B0 starts')
    result=dict(source_verified=True,permutation_verified=True,all_finite=True,coverage=origin,
                reference_sha256=sha(baseline),records=[len(ds[k].items) for k in ds])
    local=open_ours(folder/'resume.pkl')
    require(local['updates']>=step and local['meta']['code']==meta['code'],'resume position')
    result['sampling']=replay(mode,ds,local,step)
    if step==0:return result
    raw=[json.loads(t) for t in (folder/'steps.jsonl').read_text().splitlines()[:step]]
    require([t['step'] for t in raw]==list(range(1,step+1)),'missed or duplicate update')
    require(all(x['frozen']==(x['step']<=100) and x['lr']==(5e-5 if x['step']<=100 else 1e-5)
                and x['fallbacks']==0 and x['delta_norm']>0 and math.isfinite(x['grad_norm']) for x in raw),'stage, loss or gradient')
    for e in range(100,step+1,100):
        obj=open_ours(folder/f'at_{e:06d}.pkl')
        require(obj['step']==e and obj['identity']['initial']==meta['initial'] and identical(obj['normalization'],st),'wrong checkpoint')
        new=obj['params']['params']
        require(all(np.isfinite(v).all() for v in jax.tree.leaves(obj['params'])),'nonfinite')
        changed=[k for k in new if not identical(new[k],z[k])]
        if e==100:
            require(set(changed)=={'Dense_0','Dense_3'},'freeze violation')
            result['changed_at_100']=changed
        if e>100:
            require(all('TransformerEncoderLayer_'+str(j) in changed for j in range(4)),'backbone still frozen')
            require(not any('Dense_'+str(j) in changed for j in range(4,9)),'unsupervised heads changed')
        if e in (100,500):
            pred=folder/f'at_{e:06d}.npz'
            require(origin==rollout(pred,ds['test'],read(folder/f'test_{e:06d}.json')['scores']['segmented']),'mask mismatch with scratch')
    result.update(changed_layers=changed,last_step=step,weight_sha256=sha(folder/f'at_{step:06d}.pkl'),
                  nonfinite_fallbacks=sum(r['fallbacks'] for r in raw),grad_clip_hits=sum(r['grad_norm']>1 for r in raw))
    if step==N:
        require(len((folder/'steps.jsonl').read_text().splitlines())==500,'extra rounds')
        fin=read(folder/'finish.json')
        require(fin['updates']==N==local['updates'] and fin['weight']==result['weight_sha256'] and fin['resume']==sha(folder/'resume.pkl'),'stop condition')
        require(identical(local['params'],obj['params']) and identical(local['ema_params'],obj['ema_params']),'restore mismatch')
        require(all(np.isfinite(v).all() for v in jax.tree.leaves(local['opt'])),'optimizer NaN')
        require(int(local['opt'][1][0].count)==N-LOCKED,'optimizer count')
        result.update(resume_sha256=fin['resume'],ema_verified=True,second_stage_updates=N-LOCKED,
                      prediction_sha256=sha(folder/'at_000500.npz'))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('step',type=int,choices=(0,100,200,300,400,500))
    step=ap.parse_args().step
    require(jax.default_backend()=='cpu' and (OLD/'PAUSE').exists(),'CPU verification only')
    mapping=read(REPORT/'mapping.json')
    if step==N:
        with (ROOT/'gpu.lock').open('rb') as f:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
    out={m:check(m,step,mapping['groups'][m])for m in CONFIG}
    dump(REPORT/f'checks_{step:03d}.json',out)
    for g,v in out.items(): print('verified',g,step,v.get('changed_layers'),v['coverage'])
