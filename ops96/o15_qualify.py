"""New, one-shot standalone O1 qualification. No formal ticket, no training launches."""
from common import *
from fill_worker import Driver,verify,rt,fp,future
from preflight import link_inputs
import fcntl,psutil,shutil
from o15_boundary import render
BASE=ROOT/'o15'
OUT=PUBLIC/'parallel/o1-20261215'
OLD=rt.AREA/'probes/O1-4defcc0977b4'
HASHES={'f1a71a2359c717f51894ef2ca2e3e264f5ebb41864b54072539588ff4f8819f4',
        'a8031ed3065ec136be2f9b85c806168857139a3e3ba19f2eebe127287d56d6da',
        'abced7e42add158f6848d6a69ce188c0da05334d2ae8f2187bef00767bb9983b'}
def cohort():
    assert not sys.flags.optimize and os.sched_getaffinity(0)==set(range(58,64))
    assert rt.REVISION.startswith('889d6cda102b') and git(future.EXTENSION,'rev-parse','HEAD').startswith('2e96da14a0a1')
    assert future.WITH_U1 and future.validate_context('O1',os.environ) is None
    future.require_pending('O1');future.require_pending('X1');future.require_pending('W3')
    fb=read(PUBLIC/'parallel/mixing-20261212/feedback.json')
    assert fb['mode']=='watch' and fb['armed'] and fb['pid']==340246
    pending=[p.stem for p in (rt.AREA/'tickets').glob('*.json') if not any((rt.AREA/'events'/(p.stem+x)).is_file() for x in ('.allocated','.exit'))]
    inode=(STATE/'successor-registration.lock').stat().st_ino
    owners=[r.split() for r in Path('/proc/locks').read_text().splitlines() if f':{inode} ' in r]
    assert owners and owners[0][-4]==str(fb['pid'])
    if pending:
        assert pending==[fb['ticket']] and fb['reason']=='extended_deferred_for_core' and fb['candidate']=='X1'
        assert not (rt.AREA/'probes'/fb['ticket']).exists() and len(owners)==2 and '->' in owners[1]
        waiting=psutil.Process(int(owners[1][-4]))
        assert waiting.ppid()==165546 and waiting.cmdline()[-1]==fb['ticket'] and not waiting.children()
    else:
        assert len(owners)==1 and fb['candidate'] is None and fb['reason'] in ('steady','building_baseline')
        assert psutil.Process(165546).cmdline()[-1]=='wait' and 'select' in Path('/proc/165546/wchan').read_text()
    roster={'W2':422913,'S1':336007,'U2':70067,'W4':383014}
    t=rt.observe_plan({'U1','P1','P2','P3'})
    assert set(t['owners'])==set(roster) and t['action']=='O1' and t['cost_mib']==12771 and t['fraction']==.12
    assert t['available_mib']-t['cost_mib']>=t['reserve_mib']==12000 and t['anon_mib']<49000
    assert set(rt.procs())==set(roster.values())|{68876}
    for c,p in roster.items():
        m=rt.manifest(c)
        assert m['status']=='training' and Path(psutil.Process(p).cwd())==ROOT/m['training_path']
    assert fb['tracks']['W2']['epoch']<4900
    return t
def qualify(recovery=False):
    t=cohort()
    future.check_install('O1')
    probe=BASE/'bounds/slot_probe.py'
    assert probe.read_text()==render()
    if recovery:
        from o15_guard import generate,validate
        probe=BASE/'recovery/slot_probe.py'
        assert probe.read_text()==generate() and read(OUT/'boundary.json')['status']=='failed'
    key='O1-guard-20261215' if recovery else 'O1-boundaries-20261215'
    assert not (rt.AREA/'probes'/key).exists()
    if sys.argv[1:]==['check']:print(t);return
    assert sys.argv[1:]==['diagnostic']
    lock=(BASE/'diagnostic.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    driver=Driver(dict(t,key=key));d=driver.private/'shape'
    verify(driver.items,driver.private/'before')
    d.mkdir();link_inputs(d);driver.cache.mkdir()
    files=list((OLD/'cache').glob('jit_train_step-*-cache'))
    assert len(files)==3 and {sha(p) for p in files}==HASHES
    if recovery:
        py= os.pathsep.join(map(str,[ROOT/'accel14',ROOT/'mix14',ROOT/'kits/fill-6a199fed86d0/ops96',HERE]))
        cpu=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_PLATFORM_NAME='cpu',PYTHONPATH=py)
        sp.run([sys.executable,'-B',str(BASE/'o15_cache.py'),key],cwd=ROOT,env=cpu,check=True)
        assert {sha(f) for f in driver.cache.glob('jit_train_step-*-cache')}==HASHES
    else:
        for f in files:
            dest=driver.cache/f.name
            assert not f.is_symlink() and not dest.exists()
            shutil.copyfile(f,dest);assert sha(dest)==sha(f)
    before=cohort()
    receipt=OUT/('guard.json' if recovery else 'boundary.json')
    cert=dict(at=now(),code='O1',diagnostic_only=True,training_credit=0,prior_gpu_sha256=sha(OLD/'shape/updates.json'),
        tool_sha256=sha(probe),env=future.DIGEST,old_gpu_cache_sha256=sorted(HASHES),
        input_sha256=sha(driver.private/'before/files.tsv'),resources=before,
        intended_draws=[0,1,6000,6001,12000,12001],parameter_updates_required=6,actual_formal_epochs=0)
    if recovery:
        cert.update(max_attempts=[2,8,8],criterion='two consecutive finite gradients with verified clipping signal and nonzero parameter update per window',strict_first_six_passed=False)
    write(receipt,dict(cert,status='running'))
    # Register the separate diagnostic cwd for the existing activity guards. No formal allocations.
    old=read(STATE/'jobs/diagnostics/O1.json')
    write(driver.private/'previous_diagnostic.json',old)
    rt.register('O1',driver.private)
    try:
        rc=driver.run([sys.executable,'-B',str(probe),'O1'],d,d,'diagnostic')
        write(driver.public/'resources.json',rc)
        cert.update(exit_code=rc['exit_code'],finished=now(),peaks=rc['peaks'],seconds=rc['elapsed_s'])
        if (d/'updates.json').exists():cert['steps']=read(d/'updates.json')
        cert['console_sha256']=sha(d/'console.log')
        verify(driver.items,driver.private/'post')
        cert['post_sha256']=sha(driver.private/'post/files.tsv')
        assert cert['post_sha256']==cert['input_sha256']
        future.check_install('O1')
        if rc['exit_code']!=0:
            line=(d/'console.log').read_text(errors='replace').strip().splitlines()[-1]
            print(line)
            if line=='AssertionError: Non-finite probe gradient':cert['failure']=line
            write(receipt,dict(cert,status='failed'));return 1
        if recovery:
            x=read(d/'recovery.json')
            assert x['windows']==[128,256,320] and x['seed']==1 and x['code']=='O1' and x['diagnostic_only']
            assert x['config_sha256']==driver.items['O1']['config_sha256'] and x['mujoco']==x['mjx']=='3.10.0'
            assert x['updates']==cert['steps'] and validate(x['updates'])
            assert all(rc['peaks'][str(h)]['process_mib']>0 for h in x['windows'])
            write(driver.public/'recovery.json',x)
            write(receipt,dict(cert,status='measured',recovery_sha256=sha(d/'recovery.json'),metrics=x['metrics']))
            return 0
        x=read(d/'passed.json')
        assert x['windows']==[128,256,320] and x['code']=='O1' and x['diagnostic_only'] and x['seed']==1
        assert x['mujoco']==x['mjx']=='3.10.0' and x['config_sha256']==driver.items['O1']['config_sha256']
        assert [r['draw_epoch'] for r in x['updates']]==cert['intended_draws']
        assert [r['window'] for r in x['updates']]==[128,128,256,256,320,320]
        assert all(r['accepted'] and r['finite'] and r['grad_finite'] and not r['total_notfinite'] and not r['notfinite_count']
                   and r['max_param_delta']>0 and not r['nan_in_outputs'] and r['backend']=='gpu' and r['x64'] and r['batch']==16 for r in x['updates'])
        assert all(rc['peaks'][str(h)]['process_mib']>0 for h in x['windows'])
        write(driver.public/'diagnostic.json',x)
        write(receipt,dict(cert,status='verified_updates',passed_sha256=sha(d/'passed.json')))
        return 0
    except Exception as err:
        write(receipt,dict(cert,status='error',error=type(err).__name__));raise
if __name__=='__main__':
    accepted=sys.argv[-1:] == ['--recovery']
    if accepted:sys.argv.pop()
    sys.exit(qualify(accepted))
