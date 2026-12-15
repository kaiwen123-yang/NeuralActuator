"""One process, all six synchronized resource exercises. Published O1 parameters ONLY in this diagnostic."""
from common import *
import importlib.metadata as md,inspect,numpy as np,pickle,time,math,resource
sys.path.append(str(ROOT/'o15'))
from o15_guard import observe,validate
from o15_cpu import Capture,capture,PUB
H='3389cf2f41bf2e97e3ebb59cf7439a7da87308006696d922d700cc2b46d3f1f6'
def exercise():
    assert not sys.flags.optimize and os.environ['JAX_PLATFORMS']=='cuda' and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert not any(k.startswith('CUDA_MPS') for k in os.environ)
    assert md.version('mujoco')==md.version('mujoco-mjx')=='3.10.0'
    source_ok()
    path=Path.cwd()
    assert path.parent.name=='O1-resource-20261215' and path.name=='shape' and path.parent.parent==ROOT/'backfill-mjx310/probes'
    sys.path.insert(0,str(path))
    import train_actuator_diffsim_so101 as tr
    import jax,jax.numpy as jnp
    dev,=jax.devices()
    assert jax.default_backend()==dev.platform=='gpu' and 'RTX PRO 6000' in dev.device_kind
    item=read(PUBLIC/'r0/jobs.json')['O1']
    ck=ROOT/'assets/so101_weight.pkl'
    assert H==sha(ck) and item['source_sha256']==sha(tr.__file__) and item['config_sha256']==sha('configs/so101_weight.yaml')
    assert Path(tr.__file__).resolve()==SRC/'train_actuator_diffsim_so101.py'
    assert not item['parent'] and not item['settings'].get('resume_from')
    tr.tqdm=capture
    sys.argv=[tr.__file__,'--train_config','configs/so101_weight.yaml','--pretrained_path',str(ck),
        '--log_dir','diagnostic-logs','--model_out','diagnostic-outputs/params.pkl']
    (path/'diagnostic-outputs').mkdir()
    prev=sys.stdout
    try:tr.main()
    except Capture as stop:z=stop.args[0]
    finally:sys.stdout=prev
    cfg=z['train_config'];state=z['state']
    assert z['seed']==cfg['seed']==1 and z['batch_size']==16 and z['sim_step_size']==5 and z['history_length']==8
    assert cfg['skip_nonfinite_updates'] and cfg['curriculum_epochs']==[6000,12000] and cfg['val_interval']==10
    assert jax.config.jax_enable_x64 and int(state.step)==0
    published=pickle.loads(ck.read_bytes())
    for a,k in zip(tr._NORM_STATS,['feature_mean','feature_std'],strict=True):np.testing.assert_array_equal(a,published[k])
    leaves=jax.tree.leaves
    assert jax.tree.structure(state.params)==jax.tree.structure(published['params'])
    for a,b in zip(leaves(state.params),leaves(published['params']),strict=True):
        np.testing.assert_array_equal(np.asarray(a),b)
    def finite(tree):return all(np.isfinite(x).all() for x in leaves(jax.device_get(tree)))
    def batch(starts,st,h,prefix=''):
        ix=np.asarray(starts)[:,None]+np.arange(h)[None,:]
        d=[jnp.asarray(np.asarray(z[prefix+key])[ix+offset]) for key,offset in [('gt_pos_jax',1),('data_values_jax',0),('gt_force_jax',1),('force_valid_jax',1),('cond_gt_jax',1)]]
        d.append((d[0]-jnp.asarray(np.asarray(z[prefix+'gt_pos_jax'])[ix]))/z['data_dt'])
        return (jnp.asarray(starts),jnp.asarray(st),*d)
    rows=[];vals=[];compiled={};key=z['rng'];rng=z['np_rng']
    for ei in read(PUB/'draws.json')['expected']:
        e=ei['epoch'];h=ei['window']
        (path/'phase').write_text(str(h))
        if e in (6000,12000):
            splits=0
            for i in range(e-5998,e):
                tr.sample_valid_indices(z['train_boundaries'],8,128 if i<6000 else 256,16,rng=rng);splits+=1
                if i%10==0:
                    tr.sample_valid_indices(z['val_boundaries'],8,320,16,rng=rng);splits+=1
            assert splits==6597
            key=jax.lax.fori_loop(0,splits,lambda _,x:jax.random.split(x)[0],key)
        ib,st=tr.sample_valid_indices(z['train_boundaries'],8,h,16,rng=rng)
        key,sub=jax.random.split(key)
        signature=hashlib.sha256(ib.tobytes()+st.tobytes()+np.asarray(sub).tobytes()).hexdigest()
        assert signature==ei['batch_sha256']
        inputs=(state,sub,*batch(ib,st,h))
        assert finite(inputs[1:])
        row=dict(window=h,draw_epoch=e,batch=16,batch_sha256=signature,backend=dev.platform,x64=True,
                 repeat=1+len([r for r in rows if r['window']==h]),step_before=int(state.step))
        jax.block_until_ready(inputs)
        if h not in compiled:
            t=time.monotonic();lower=z['train_step'].lower(*inputs);t1=time.monotonic()
            compiled[h]=lower.compile();t2=time.monotonic();stats=compiled[h].memory_analysis()
            assert stats.temp_size_in_bytes>0
            row.update(lower_s=t1-t,xla_compile_s=t2-t1,xla_temp_bytes=stats.temp_size_in_bytes)
        t=time.monotonic()
        new,obj,aux=compiled[h](*inputs)
        tr._EMA_PARAMS=z['_ema_update'](tr._EMA_PARAMS,new.params)
        jax.block_until_ready((new,obj,aux,tr._EMA_PARAMS))
        elapsed=time.monotonic()-t
        assert all(a.device==dev for a in leaves((new.params,tr._EMA_PARAMS,obj)))
        old,p=jax.device_get((state.params,new.params))
        delta=max(float(np.max(np.abs(a-b))) for a,b in zip(leaves(old),leaves(p),strict=True))
        ok=finite((new.params,new.opt_state,obj,aux,tr._EMA_PARAMS))
        row.update(step_after=int(new.step),finite=ok,nan_in_outputs=not ok,grad_finite=bool(new.opt_state.last_finite),
            accepted=bool(ok and delta>0 and new.opt_state.last_finite),loss=float(obj) if np.isfinite(obj) else None,
            max_param_delta=delta,notfinite_count=int(new.opt_state.notfinite_count),total_notfinite=int(new.opt_state.total_notfinite),
            peak_allocator_bytes=int(dev.memory_stats()['peak_bytes_in_use']),rss_high_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            update_s=elapsed,ema_finite=finite(tr._EMA_PARAMS),at=now())
        observe(row,state.opt_state,jax.device_get(new.opt_state),jax)
        rows.append(row);write(path/'updates.json',rows);print(row,flush=True)
        assert row['effective'] and row['total_notfinite']==0 and row['notfinite_count']==0
        state=new
        if e%10==0:
            vi,vs=tr.sample_valid_indices(z['val_boundaries'],8,320,16,rng=rng)
            key,vkey=jax.random.split(key)
            loss,aux=z['validate_step'](state,vkey,*batch(vi,vs,320,'val_'));jax.block_until_ready((loss,aux))
            assert loss.device==dev and finite((loss,aux))
            vals.append(dict(draw=e,validation_horizon=320,loss=float(loss)))
    assert len(rows)==6 and len(vals)==3 and validate(rows)
    assert [v['draw_epoch'] for v in rows]==[0,1,6000,6001,12000,12001]
    assert sha(ck)==H and sha('configs/so101_weight.yaml')==item['config_sha256']
    jax.effects_barrier()
    write(path/'resource.json',dict(at=now(),code='O1',job='so101_weight',seed=1,upstream_commit=REV,mjx=md.version('mujoco-mjx'),
        mujoco=md.version('mujoco'),windows=[128,256,320],updates=rows,validation=vals,config_sha256=item['config_sha256'],
        diagnostic_only=True,formal_updates=0,public_diagnostic_sha256=H,formal_parent=None,parameter_source='official so101_weight.pkl params'))
if __name__=='__main__':exercise()
