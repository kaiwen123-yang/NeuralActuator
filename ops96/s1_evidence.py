"""Audit the original S1 inputs, event times and AdamW-only unused position coordinates."""
import s1_cpu as f
from s1_cpu import *
import pandas as pd,collections,optax,math
def signature(v):
    return hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
def main():
    s=init();streams=batches(s)
    cfg=s['train_config']
    assert cfg['model_type']=='transformer' and cfg['history_length']==8
    pos=lambda p:np.asarray(p['params']['LearnablePositionalEncoding_0']['pos_embedding'])[9:,:]
    seed=pos(s['state'].params)
    assert seed.dtype==np.float64 and seed.shape==(7,192)
    value=s['lr_or_schedule']
    lrs=np.asarray(jax.vmap(value)(jnp.arange(100000,dtype=jnp.int32)),dtype='float64')
    assert lrs.shape==(100000,)
    factors=np.r_[1.,np.cumprod(1.-float(cfg['weight_decay'])*lrs)]
    refs=collections.OrderedDict()
    for name,h in want.items():
        ff=ckfile.parent/name;assert sha(ff)==h
        q=pickle.loads(ff.read_bytes())
        refs[name]=q
    assert sha(ROOT/'assets/omx_force_sensor.pkl')==next(h for h,n in (x.split() for x in (kit/'weights.sha256').read_text().splitlines()) if n=='omx_force_sensor.pkl')
    published=pickle.loads((ROOT/'assets/omx_force_sensor.pkl').read_bytes())
    refs['author_release']=published
    print('DATA',len(data),flush=True)
    result=[]
    tr=sorted(k for k,r in data.items() if 'Loss/Train_Total' in r)
    tests=sorted(k for k,r in data.items() if 'Test/Max_deg' in r)
    val=sorted(k for k,r in data.items() if 'Loss/Val_Total' in r)
    ep=dict(best_test=min(tests,key=lambda k:data[k]['Test/Max_deg']),best_train=min(tr,key=lambda k:data[k]['Loss/Train_Total']),
            best_val=min(val,key=lambda k:data[k]['Loss/Val_Total']),last=tests[-1])
    for name,q in refs.items():
        key=name.removeprefix('force_sensor_params_').removesuffix('.pkl')
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(q))
        p=pos(q['params'])
        x=float((seed*p).sum()/(seed*seed).sum())
        i=int(np.argmin(abs(factors-x)))
        residual=abs(x-factors[i])
        nearest=min(abs(factors[j]-factors[i]) for j in [i-1,i+1] if j>=0 and j<len(factors))
        dev=float(np.max(np.abs(p-seed*x)))
        a=dict(key=key,epoch=ep.get(key),approx_count=i,ratio=x,abs_residual=float(residual),neighbor_spacing=float(nearest),
               linf_residual=dev,accepted_estimate_reliable=bool(0<i<100000 and dev<1e-11 and residual<.01*nearest),
               feature_mean_same=bool(np.array_equal(q['feature_mean'],ck['feature_mean'])),
               feature_std_same=bool(np.array_equal(q['feature_std'],ck['feature_std'])),
               Dense7_init_kernel_equal=bool(np.array_equal(q['params']['params']['Dense_7']['kernel'],s['state'].params['params']['Dense_7']['kernel'])),
               unused_pos_hash=signature(p))
        print('TRACE',a,flush=True);result.append(a)
    write(base/'decay-coordinate.json',dict(at=now(),device='CPU',ema_excluded=True,entries=result,init_sha256=signature(seed),
          method='Least-squares scale of 1344 unused float64 position coordinates. Match against cumulative AdamW decay indexed by successful updates. Estimate only.'))
    rows=[]
    for tag,v in [('train',cfg['datasets']),('validation',cfg['val_datasets']),('test',list(cfg['test_datasets'].values()))]:
        for path in v:
            z=pd.read_csv(SRC/path)
            z.columns=z.columns.str.strip()
            nums=z.to_numpy(dtype=float)
            rows.append(dict(split=tag,path=path,rows=len(z),fields=z.shape[1],nonfinite=int((~np.isfinite(nums)).sum()),sha256=sha(SRC/path),
                below_min=int((z.aperture< -11).sum()),min_mm=float(z.aperture.min()),max_mm=float(z.aperture.max())))
    assert len(rows)==120 and sum(i['nonfinite'] for i in rows)==0
    tab(base/'datasets.tsv',rows)
    tags=[]
    for e in range(2200,2496):
        key,ix,starts,h=streams[e]; inds=ix[:,None]+np.arange(h)[None,:]
        assert np.isfinite(np.asarray(s['data_values_jax'])[inds]).all()
        task={x:i for i,(x,_) in enumerate(s['train_boundaries'])}
        row=dict(epoch=e,window=h,first_index=int(ix[0]),unique_files=len(set(starts)),padded_history=int((ix-starts<8).sum()),
            gt_force_nonsentinel_channels=int((np.asarray(s['force_valid_jax'])[inds+1]).sum()),
            subset_sha256=signature(np.column_stack((ix,starts))),key_sha256=signature(key),sampled_files=','.join(map(str,[task[i] for i in starts])),
            loss=data.get(e,{}).get('Loss/Train_Total'))
        tags.append(row)
    tab(base/'batches.tsv',tags)
    for lo,hi in [(2245,2445),(2446,2495)]:
        selected=[i for i in tags if lo<=i['epoch']<=hi]
        print('DISTINCT FILES',lo,hi,len({s for i in selected for s in i['sampled_files'].split(',')}))
    print('all inputs verified',sum(r['rows'] for r in rows))
if __name__=='__main__':main()
