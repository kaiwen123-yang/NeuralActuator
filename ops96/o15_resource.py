"""One-shot GPU hardware qualification using the approved official weight. Never enters formal training."""
from o15_qualify import *
from o15_guard import validate
import json
KEY='O1-resource-20261215'
PUBHASH='3389cf2f41bf2e97e3ebb59cf7439a7da87308006696d922d700cc2b46d3f1f6'
def prior():
    control=read(OUT/'public-control.json')
    assert control['published_sha256']==PUBHASH==sha(ROOT/'assets/so101_weight.pkl')
    assert control['normalization_identical'] and control['optimizer_updates']==0
    assert [r['bad_leaves'] for r in control['checks']]==[74,0,74,0]
    assert read(OUT/'boundary.json')['status']=='failed'
    first=read(OUT/'guard.json')
    assert first['status']=='failed' and first['training_credit']==0
    assert first['input_sha256']==first['post_sha256'] and first['steps'][-1]['window']==320
    assert all(s['grad_finite'] and s['effective'] and s['accepted'] and s['total_notfinite']==0 for s in first['steps'][:2])
    assert [s['draw_epoch'] for s in first['steps'][:2]]==[0,1]
    assert first['steps'][2]['inner_unchanged'] and first['steps'][2]['skip_delta']==1
    assert all(s['finite'] and (s['grad_finite'] or (s['inner_unchanged'] and s['max_param_delta']==0)) for s in first['steps'])
    assert read(OUT/'verdict.json')['formal_updates']==0 and not read(OUT/'verdict.json')['protected_recovery']
    return {f:sha(OUT/f) for f in ('verdict.json','public-control.json','boundary.json','guard.json','draws.json')}
def validate_resource(x,rc):
    assert x['diagnostic_only'] and x['formal_updates']==0 and x['formal_parent'] is None
    assert x['public_diagnostic_sha256']==PUBHASH and x['seed']==1 and x['upstream_commit']==REV
    assert x['config_sha256']==read(PUBLIC/'r0/jobs.json')['O1']['config_sha256']
    assert x['mjx']==x['mujoco']=='3.10.0' and x['windows']==[128,256,320]
    assert [r['window'] for r in x['updates']]==[128,128,256,256,320,320]
    assert [v['draw'] for v in x['validation']]==[0,6000,12000]
    assert validate(x['updates'])
    for v,u in zip(x['updates'],read(OUT/'draws.json')['expected'],strict=True):
        assert v['effective'] and v['accepted'] and v['grad_finite'] and v['ema_finite'] and v['total_notfinite']==0
        assert v['draw_epoch']==u['epoch'] and v['batch_sha256']==u['batch_sha256']
    assert rc['exit_code']==0 and rc['solver_library']=='libmujoco.so.3.10.0'
    for h in ('128','256','320','all'):
        p=rc['peaks'][h]
        assert p['min_free_mib']>=12000 and 0<p['process_mib']<=12771 and p['rss_mib']>0 and p['cpu_pct']>0 and not p['other_mib']
def main():
    with (BASE/'diagnostic.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checks=prior();t=cohort()
        future.check_install('O1')
        if sys.argv[1:]==['check']:print(checks,t);return
        assert sys.argv[1:]==['diagnostic']
        d=Driver(dict(t,key=KEY));shape=d.private/'shape'
        verify(d.items,d.private/'before')
        shape.mkdir();link_inputs(shape);d.cache.mkdir()
        program=BASE/'resource/slot_probe.py';program.parent.mkdir(exist_ok=True)
        assert not program.exists()
        shutil.copyfile(BASE/'o15_public.py',program)
        py=os.pathsep.join(map(str,[ROOT/'accel14',ROOT/'mix14',ROOT/'kits/fill-6a199fed86d0/ops96',HERE]))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_PLATFORM_NAME='cpu',PYTHONPATH=py)
        sp.run([sys.executable,'-B',str(BASE/'o15_cache.py'),KEY],env=env,check=True)
        assert {sha(f) for f in d.cache.glob('jit_train_step-*-cache')}==HASHES
        cohort()
        base=dict(start=now(),diagnostic_only=True,formal_updates=0,public_weight=PUBHASH,previous=checks,
                  script=sha(program),provenance='published weight for memory and compute only',
                  formal_seed=1,formal_parent=None,formal_initialization='fresh_original_seed')
        receipt=OUT/'resource-status.json'
        write(receipt,dict(base,status='running'))
        write(d.private/'previous_diagnostic.json',read(STATE/'jobs/diagnostics/O1.json'))
        rt.register('O1',d.private)
        try:
            result=d.run([sys.executable,'-B',str(program)],shape,shape,'diagnostic')
            write(d.public/'resources.json',result)
            verify(d.items,d.private/'post');future.check_install('O1')
            base.update(exit_code=result['exit_code'],resources_sha256=sha(d.public/'resources.json'),
                        manifest_sha256=sha(d.private/'post/files.tsv'),ended=now(),console_sha256=sha(shape/'console.log'))
            assert base['manifest_sha256']==sha(d.private/'before/files.tsv')
            assert prior()==checks
            if result['exit_code']!=0:
                write(receipt,dict(base,status='failed'));return 1
            x=read(shape/'resource.json');validate_resource(x,result)
            write(d.public/'public-resource.json',x)
            write(receipt,dict(base,status='dual_verified',resource_sha256=sha(shape/'resource.json'),
                 public_record_sha256=sha(d.public/'public-resource.json'),environment_sha256=future.DIGEST))
        except Exception as err:
            write(receipt,dict(base,status='error',failure=type(err).__name__));raise
if __name__=='__main__':sys.exit(main())
