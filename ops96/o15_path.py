"""CPU diagnostic for one frozen O1 batch. No optimizer steps, no edits to the trainer.

Zero-valued additive probes expose cotangents entering every MJX substep.
The scaled VJP and optional stop-gradient boundaries are diagnostic only.
"""
from common import *
from preflight import link_inputs
import inspect, tempfile, pickle, time, math, importlib.metadata as md
import numpy as np
BASE=ROOT/'o15'
HERE=BASE/'path'
OUT=PUBLIC/'parallel/o1-20261215'
class Capture(Exception): pass
def capture(*a,**kw):
    assert kw['desc']=='Training'
    raise Capture(inspect.currentframe().f_back.f_locals.copy())
def setup():
    assert not sys.flags.optimize
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert os.sched_getaffinity(0) == set(range(90,94)) and os.nice(0)==18
    assert all(os.environ[k]=='1' for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'])
    assert md.version('mujoco-mjx')==md.version('mujoco')=='3.10.0'
    ptr=read(BASE/'cpu-input.json')
    src=BASE/ptr['path']/'inputs.pkl'
    assert src.resolve().is_relative_to(BASE) and sha(src)==ptr['sha256']
    work=Path(tempfile.mkdtemp(prefix='obs-',dir=HERE))
    link_inputs(work);os.chdir(work);sys.path.insert(0,str(work))
    import train_actuator_diffsim_so101 as tr
    import jax
    assert jax.default_backend()=='cpu' and all(d.platform=='cpu' for d in jax.devices())
    assert tr.mujoco.__version__=='3.10.0'
    spec=read(PUBLIC/'r0/jobs.json')['O1']
    assert sha(tr.__file__)==spec['source_sha256'] and sha('configs/so101_weight.yaml')==spec['config_sha256']
    assert sha('robot_so101/so101_torque_scene.xml')==spec['dynamics_sha256']
    tr.tqdm=capture
    sys.argv=[tr.__file__,'--train_config','configs/so101_weight.yaml','--log_dir','diagnostic-logs','--model_out','diagnostic-outputs/params.pkl']
    (work/'diagnostic-outputs').mkdir()
    prev=sys.stdout
    try:tr.main()
    except Capture as stop:z=stop.args[0]
    finally:sys.stdout=prev
    assert z['seed']==1 and z['batch_size']==16 and z['sim_step_size']==5 and jax.config.jax_enable_x64
    params,sub,args=pickle.loads(src.read_bytes())
    assert hashlib.sha256(args[0].tobytes()+args[1].tobytes()).hexdigest()=='1794c074233ddc2b9dd822709fa6af8c2534ce30871c2ba82f30571fc9b43136'
    return tr,z,params,sub,args,ptr['sha256']
def run(rows,wide=False):
    tr,z,params,sub,args,inp=setup()
    import jax,jax.numpy as jnp
    keys=jax.vmap(lambda k:jax.random.split(k,256))(jax.random.split(sub,16))
    # These overrides apply to the isolated module instance only, not to JAX itself.
    class Proxy:
        def __getattr__(self,name):return getattr(jax,name)
    class Lax:
        def __getattr__(self,name):return getattr(jax.lax,name)
        def scan(self,fn,init,xs,*a,**kw):
            assert fn.__name__=='step_fn'
            def body(carry,items):
                orig,p=items
                self.step=p
                try:
                    return fn(carry,orig)
                finally:self.step=None
            return jax.lax.scan(body,init,(xs,self.points),*a,**kw)
        def fori_loop(self,lo,hi,fn,data,*a,**kw):
            assert (lo,hi)==(0,5) and fn.__name__=='sim_loop_body'
            p=self.step
            # A finite-valued identity, with an optional derivative cut only at
            # the controller-to-simulator boundary, or on the state inputs.
            def cut(x,which):
                return jax.lax.select(self.mode==which,jax.lax.stop_gradient(x),x)
            data=data.replace(ctrl=cut(data.ctrl,1),qpos=cut(data.qpos,2),
                              qvel=cut(data.qvel,2),qacc_warmstart=cut(data.qacc_warmstart,2))
            def body(i,d):
                return fn(i,d.replace(qpos=d.qpos+p[i,0],qvel=d.qvel+p[i,1],
                                     qacc_warmstart=d.qacc_warmstart+p[i,2],ctrl=d.ctrl+p[i,3]))
            return jax.lax.fori_loop(lo,hi,body,data,*a,**kw)
    proxy=Proxy();proxy.lax=Lax()
    tr.jax=proxy
    @jax.jit
    def replay(p,points,k,scale,mode,*a):
        def f(theta,probe):
            proxy.lax.points=probe;proxy.lax.mode=mode
            try:
                return z['loss_fn'](theta,True,k[None],*[v[None] for v in a])[0]/16
            finally:
                proxy.lax.points=proxy.lax.mode=None
        value,pb=jax.vjp(f,p,points)
        grads,sens=pb(scale)
        return value,grads,sens
    zero=jnp.zeros((256,5,4,6),dtype=jnp.float64)
    summary=dict(input_sha256=inp,source=REV,seed=1,live_batch=16,horizon=256,
                 backend='cpu',solver='3.10.0',jax=jax.__version__,training_updates=0,diagnostic_only=True,
                 variables=['qpos','qvel','qacc_warmstart','ctrl'],
                 probe='Each row contributes 1/16 of its individual loss. All perturbations are zero.',
                 modes=['uncut','control input cotangent blocked','dynamics state input cotangent blocked'],rows=[])
    def evaluate(idx,mode,scale):
        t=time.monotonic()
        value,g,probe=jax.device_get(replay(params,zero,keys[idx],np.float64(scale),np.int32(mode),*(v[idx] for v in args)))
        v=float(value);assert math.isfinite(v)
        leaves=[];finite_peaks=[];bad=[]
        for path,leaf in jax.tree_util.tree_leaves_with_path(g):
            ok=np.isfinite(leaf);tag='/'.join(str(t.key) for t in path)
            if not bool(ok.all()):bad.append(tag)
            peak=float(np.max(np.abs(leaf[ok]),initial=0))
            finite_peaks.append(peak)
            if 'Dense_' in tag and len(path)==3 and tag.endswith('kernel'):
                leaves.append(dict(name=tag,dtype=str(leaf.dtype),nonfinite=int((~ok).sum()),max_finite=peak))
        valid=np.isfinite(probe)
        by_step=np.where(valid,np.abs(probe),0).max(axis=(1,3))
        step_ok=valid.all(axis=(1,2,3))
        bad_steps=np.flatnonzero(~step_ok)
        above=np.flatnonzero(by_step.max(axis=1)>np.finfo(np.float32).max)
        r=dict(row=idx,mode=mode,seed_scale=scale,loss_contribution=v,elapsed_s=round(time.monotonic()-t,4),
               bad_leaves=len(bad),bad_leaf_examples=bad[:4],output_kernels=leaves,max_finite_grad=max(finite_peaks),
               adjoint_nonfinite=int((~valid).sum()),step_nonfinite_count=int(len(bad_steps)),
               first_nonfinite_in_reverse=int(bad_steps[-1]) if len(bad_steps) else None,
               first_over_fp32_in_reverse=int(above[-1]) if len(above) else None,
               max_finite_adjoint=by_step.max(axis=0).tolist(),
               selected_offsets={str(i):by_step[i].tolist() for i in (0,16,32,64,96,128,160,192,224,240,255)})
        print('tap',idx,mode,scale,v,len(bad),max(finite_peaks),r['adjoint_nonfinite'],r['max_finite_adjoint'],flush=True)
        return r
    for i in rows:
        res=evaluate(i,0,1.0)
        summary['rows'].append(res)
        if res['bad_leaves'] or res['max_finite_grad']>1e18:
            for mode,scale in ([(0,2.0**-170)] if wide else [(0,2.0**-90),(1,1.0),(2,1.0)]):
                entry=evaluate(i,mode,scale)
                assert entry['loss_contribution']==res['loss_contribution']
                summary['rows'].append(entry)
        summary['at']=now()
        write(OUT/(('path-scale-%02d.json' if wide else 'path-row-%02d.json')%i),dict(summary,rows=[v for v in summary['rows'] if v['row']==i]))
def compare():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert os.sched_getaffinity(0) == set(range(90,94)) and os.nice(0)==18
    data=read(OUT/'row-replay.json')['samples']
    assert [r['row'] for r in data]==list(range(16))
    ref=read(OUT/'cpu-replay.json')['rows'][2]
    assert ref['index']==2 and ref['horizon']==256 and not ref['finite']
    summary=[];input_sha=read(BASE/'cpu-input.json')['sha256']
    for r in data:
        i=r['row'];p=OUT/('path-row-%02d.json'%i)
        evidence=read(p)
        assert evidence['input_sha256']==input_sha and evidence['diagnostic_only'] and evidence['training_updates']==0
        v=evidence['rows'][0]
        assert v['row']==i and v['mode']==0 and v['seed_scale']==1
        record=dict(row=i,sha256=sha(p),loss=v['loss_contribution'],native_loss=r['loss_contribution'],
                    absolute_loss_delta=abs(r['loss_contribution']-v['loss_contribution']),
                    native_bad_leaves=r['bad_leaves'],probed_bad_leaves=v['bad_leaves'],
                    probed_adjoint_nonfinite=v['adjoint_nonfinite'],
                    max_param_component=v['max_finite_grad'],max_adjoint_component=max(v['max_finite_adjoint']))
        if len(evidence['rows'])>1:
            _,weak,hold_ctrl,hold_dyn=evidence['rows']
            scaled=OUT/('path-scale-%02d.json'%i)
            if scaled.exists():
                variant=read(scaled);assert variant['input_sha256']==input_sha
                tiny=variant['rows'][1];assert tiny['mode']==0 and tiny['loss_contribution']==v['loss_contribution']
                record['wide_seed_sha256']=sha(scaled)
            else:tiny=weak
            assert all(entry['loss_contribution']==v['loss_contribution'] for entry in evidence['rows'])
            record.update(adjoint_exceeds_f32=v['first_over_fp32_in_reverse'],
                scaled_nonfinite=tiny['bad_leaves'],scale=tiny['seed_scale'],recovered_magnitude=tiny['max_finite_grad']/tiny['seed_scale'],
                control_cut_nonfinite=hold_ctrl['bad_leaves'],control_cut_max=hold_ctrl['max_finite_grad'],
                dynamics_cut_nonfinite=hold_dyn['bad_leaves'],dynamics_cut_max=hold_dyn['max_finite_grad'])
        summary.append(record)
    note=dict(at=now(),input_sha256=input_sha,diagnostic_only=True,training_updates=0,backend='cpu',
              solver='3.10.0',rows=summary,max_abs_loss_delta=max(v['absolute_loss_delta'] for v in summary),
              native_nonfinite_rows=[v['row'] for v in summary if v['native_bad_leaves']],
              observed_nonfinite_rows=[v['row'] for v in summary if v['probed_bad_leaves']],
              independent_row_sum=sum(v['loss'] for v in summary),batch_loss=ref['loss'],
              note='The seed scale changes the cotangent only. The two cuts block backward flow only. Per-row calculations can differ numerically from a batched compiled graph.')
    write(OUT/'path-comparison.json',note)
    print(note)
def native():
    # Keep the original loss function and scan unchanged; only vary the scalar
    # fed to the VJP after the forward pass. No attempt at applying this gradient.
    tr,z,p,sub,args,inp=setup()
    import jax,jax.numpy as jnp
    keys=jax.vmap(lambda k:jax.random.split(k,256))(jax.random.split(sub,16))
    @jax.jit
    def direct(p,k,weight,*a):
        def f(theta):
            return z['loss_fn'](theta,True,k[None],*[t[None] for t in a])[0]/16
        value,back=jax.vjp(f,p)
        grad,=back(weight)
        return value,grad
    reread=read(OUT/'row-replay.json')['samples'][13]
    assert reread['row']==13 and reread['bad_leaves']==74
    report=dict(at=now(),backend='cpu',solver='3.10.0',seed=1,source=REV,input_sha256=inp,
                diagnostic_only=True,training_updates=0,row=13,original_reference=reread,results=[])
    for power in [0,-150,-170]:
        scale=np.float64(2.0**power);value,g=jax.device_get(direct(p,keys[13],scale,*(v[13] for v in args)))
        info=[]
        for path,leaf in jax.tree_util.tree_leaves_with_path(g):
            ok=np.isfinite(leaf)
            arr=np.abs(leaf[ok])
            info.append(dict(label='/'.join(str(t.key) for t in path),dtype=str(leaf.dtype),nonfinite=int((~ok).sum()),
                             max_finite=float(np.max(arr,initial=0)),recovered=float(np.max(arr,initial=0))/float(scale)))
        bad=[t for t in info if t['nonfinite']]
        m=max(info,key=lambda t:t['max_finite'])
        r=dict(power=power,loss_contribution=float(value),abs_delta=abs(float(value)-reread['loss_contribution']),
               bad_leaves=len(bad),bad_dtypes=sorted(set(t['dtype'] for t in bad)),peak=m,
               heads=[t for t in info if t['label'].startswith('params/Dense_') and t['label'].endswith('/kernel')])
        if power:assert r['loss_contribution']==report['results'][0]['loss_contribution']
        report['results'].append(r);report['at']=now()
        print(power,r['loss_contribution'],r['abs_delta'],r['bad_leaves'],r['bad_dtypes'],m,flush=True)
        write(OUT/'path-native.json',report)
if __name__=='__main__':
    argv=sys.argv[1:]
    if argv==['--native']:native()
    elif argv==['--compare']:compare()
    else:
        wide=argv[0]=='--wide'
        rows=list(map(int,argv[1:] if wide else argv));assert rows and all(i in range(16) for i in rows)
        run(rows,wide)
