"""O1 only. Read original failures and actual published-weight GPU test. Register a fresh seed-1 job."""
from o15_resource import prior,validate_resource,KEY,PUBHASH,OUT,BASE
from fill_worker import Driver,verify,rt,fp,future,schedule
from common import *
from o15_resource import BASE
import fcntl,psutil,re,signal,subprocess,math,uuid
GATE=STATE/'successor-registration.lock'
REG=OUT/'approval.json'
TOKEN='O1-20261215a15d'
PEERS={'W2':422913,'W4':383014,'S1':336007,'U2':70067}
COST=12771
CODE=BASE/'o15_admit.py'
def clean():
    assert not sys.flags.optimize and future.WITH_U1 and rt.REVISION.startswith('889d6cda102b')
    assert Path(schedule.__code__.co_filename)==KIT/'server96/queue96.py'
    assert git(future.EXTENSION,'rev-parse','HEAD').startswith('2e96da14a0a1')
    assert not git(future.EXTENSION,'status','--porcelain') and not git(KIT,'status','--porcelain')
    assert not (STATE/'backfill310.finished').exists()
    future.require_pending('O1')
    assert not list((ROOT/'runs').glob('O1-*')) and not (PUBLIC/'r2/O1/manifest.json').exists()
    spec=read(PUBLIC/'r0/jobs.json')['O1']
    assert not spec['parent'] and not spec['settings'].get('resume_from') and spec['seed']==1
    assert all(sha(SRC/p)==spec[k] for p,k in [('train_actuator_diffsim_so101.py','source_sha256'),('configs/so101_weight.yaml','config_sha256'),('scripts/train_so101_weight.sh','script_sha256'),(spec['settings']['mjcf_path'],'dynamics_sha256')])
    source_ok()
def dual():
    clean()
    status=OUT/'resource-status.json';rec=read(status)
    assert rec['status']=='dual_verified' and rec['diagnostic_only'] and rec['formal_updates']==0
    assert rec['public_weight']==PUBHASH and rec['previous']==prior() and rec['formal_seed']==1
    assert rec['environment_sha256']==future.DIGEST==sha(future.FREEZE) and rec['formal_parent'] is None
    q=rt.AREA/'probes'/KEY;shape=q/'shape';p=rt.PUB/'workers'/KEY
    assert sha(p/'resources.json')==rec['resources_sha256'] and sha(shape/'console.log')==rec['console_sha256']
    assert sha(q/'before/files.tsv')==sha(q/'post/files.tsv')==rec['manifest_sha256']==read(STATE/'gate.json')['source']
    assert sha(shape/'resource.json')==rec['resource_sha256'] and sha(p/'public-resource.json')==rec['public_record_sha256']
    assert read(shape/'resource.json')==read(p/'public-resource.json')
    assert read(shape/'exit.json')['exit_code']==0
    assert rec['script']==sha(BASE/'o15_public.py')==sha(BASE/'resource/slot_probe.py')
    resource=read(shape/'resource.json')
    validate_resource(resource,read(p/'resources.json'))
    gpu=read(OUT/'guard.json')
    cold=gpu['steps'][:2]
    assert [(r['window'],r['draw_epoch']) for r in cold]==[(128,0),(128,1)]
    assert all(v['backend']=='gpu' and v['grad_finite'] and v['total_notfinite']==0 and v['max_param_delta']>0 for v in cold)
    assert [r['batch_sha256'] for r in cold]==[r['batch_sha256'] for r in resource['updates'][:2]]
    assert all(abs(r['loss']-x['loss'])<.01 for r,x in zip(cold,read(OUT/'boundary.json')['steps'][:2]))
    return dict(code='O1',key=TOKEN,upstream_commit=REV,regime='seed-1 short window and separate published-weight resource check',
        strict_random_shortcut_passed=False,seed1_first_two_updates_confirmed=True,resource_windows=[128,256,320],
        resource_status_sha256=sha(status),gpu_resource_sha256=rec['resource_sha256'],previous=rec['previous'],
        formal_parent=None,formal_seed=1,formal_initialization='fresh_original_seed',environment_sha256=future.DIGEST,
        config_sha256=resource['config_sha256'],authorization='User approved independent qualification and fresh start at a vacancy, payload first')
def allowed_status(tasks):
    active={k for k,v in tasks.items() if v['status'] in fp.ACTIVE}
    if not active<=set(PEERS)|{'W3'}:return 'other_active'
    if any(tasks[k]['status']!='training' for k in active):return 'transition'
    if 'W2' in tasks and tasks['W2']['status']=='complete' and 'W3' not in tasks:return 'W3_first'
    if len(active)>=4:return 'four_active'
    if 'W2' in active and 'W3' in tasks:return 'parent_identity'
    return 'eligible'
def capacity():
    jobs=rt.current()
    reason=allowed_status(jobs)
    if reason!='eligible':return None,reason
    t=rt.observe_plan({'P1','P2','P3','U1'})
    if t.get('action')!='O1' or t.get('cost_mib')!=COST or t.get('fraction')!=.12:return None,'resources_or_other_priority'
    assert t['slots']>=3 and t['reserve_mib']==12000 and t['available_mib']>=12000+COST
    if not set(t['owners'])=={k for k,v in jobs.items() if v.get('status')=='training'}:return None,'changing_roster'
    for c in t['owners']:
        if c in PEERS:
            if PEERS[c] not in rt.procs() or Path(psutil.Process(PEERS[c]).cwd())!=ROOT/jobs[c]['training_path']:return None,'different_run'
    if 'W2' in t['owners']:
        p=PUBLIC/'r2/W2/progress.json'
        if not p.exists():return None,'missing_W2_progress'
        if 4900<=read(p)['epoch']<5001:return None,'W2_window_first'
    return t,'eligible'
def setup(stage):
    proof=dual()
    private=rt.AREA/'probes'/TOKEN
    public=rt.PUB/'workers'/TOKEN
    if stage=='prepare':
        assert not REG.exists() and not (rt.AREA/'tickets'/(TOKEN+'.json')).exists()
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
        from accel_deliver import mapping,compare,copy_absent
        assert not private.exists() and not public.exists()
        (private/'shape').mkdir(parents=True,mode=0o700);public.mkdir(mode=0o700)
        cache=private/'cache';cache.mkdir(mode=0o700)
        keys=[]
        for src,dst,row in mapping('O1',cache,compare('O1')):
            assert copy_absent(src,dst,row['sha256']) and sha(dst)==row['sha256']
            keys.append(dict(file=dst.name,sha256=sha(dst),window=row['window']))
        assert [v['window'] for v in keys]==[128,256,320]
        # This certificate attests to the explicitly approved dual gate only.
        write(private/'shape/passed.json',proof)
        write(public/'dual.json',proof)
        auth=dict(passed=True,at=now(),mode='dual',fraction=.12,windows=[128,256,320],environment_sha256=future.DIGEST,
             diag_sha256=sha(private/'shape/passed.json'),native_cache=keys,formal_weights_copied=False,script=sha(CODE))
        write(public/'qualified.json',auth)
        write(REG,dict(at=now(),**proof,qualification_sha256=sha(public/'qualified.json'),supervisor_sha256=sha(BASE/'o15_lane.py')))
    record=read(REG);auth=read(public/'qualified.json')
    assert auth['mode']=='dual' and auth['script']==sha(CODE) and record['supervisor_sha256']==sha(BASE/'o15_lane.py')
    assert sha(public/'qualified.json')==record['qualification_sha256'] and auth['diag_sha256']==sha(private/'shape/passed.json')
    assert read(private/'shape/passed.json')==proof==read(public/'dual.json')
    assert all(record[k]==v for k,v in proof.items()) and not list(private.rglob('*.pkl'))
    assert all(sha(private/'cache'/r['file'])==r['sha256'] for r in auth['native_cache'])
    return auth
class DualDriver(Driver):
    def __init__(self,ticket,lock):
        self.ticket=ticket;self.code=ticket['action'];self.key=ticket['key']
        assert self.code=='O1' and self.key==TOKEN
        self.private=rt.AREA/'probes'/TOKEN
        self.public=rt.PUB/'workers'/TOKEN
        self.items=read(PUBLIC/'r0/jobs.json');self.q=ticket['fraction']
        self.cache=self.private/'cache';self.ck=None;self.lock=lock
    def metadata(self):
        return dict(super().metadata(),dual_check=sha(REG),strict_random_shortcut_passed=False,
                    resource_control_only=PUBHASH,original_data_unchanged=True)
    def observe(self,cmd,cwd,dest):
        m=rt.manifest('O1')
        if m['status']=='training':
            assert m['seed']==1 and m['parent'] is None and m.get('parent_checkpoint_sha256') is None
            assert m['initialization']=='fresh_original_seed' and m['dual_check']==sha(REG)
            assert cmd==['bash','scripts/train_so101_weight.sh','0']
            assert not list((cwd/'outputs').rglob('*.pkl')) and sha(cwd/cmd[1])==self.items['O1']['script_sha256']
            assert '--pretrained_path' not in (cwd/cmd[1]).read_text()
            assert Path(cwd).resolve()==ROOT/m['training_path']
        return super().observe(cmd,cwd,dest)
def worker():
    assert not sys.flags.optimize and os.sched_getaffinity(0)==set(range(58,64))
    assert not list((rt.AREA/'events').glob(TOKEN+'.*'))
    path=rt.AREA/'tickets'/(TOKEN+'.json')
    t=read(path)
    assert t['parent_pid']==os.getppid() and t['git']==rt.REVISION and t['approval']==sha(REG)
    assert t['key']==TOKEN and t['action']=='O1' and t['fraction']==.12
    assert psutil.Process(os.getppid()).cmdline()[-2:]==[str(BASE/'o15_lane.py'),'arm']
    with GATE.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        setup('verify')
        future.check_install('O1')
        d=DualDriver(t,lock)
        verify(d.items,d.private/'admission')
        new,why=capacity()
        if not new or set(new['owners'])!=set(t['owners']):return 75
        d.check()
        rt.register('O1')
        return schedule(only='O1',future_worker=d)
if __name__=='__main__':sys.exit(worker())
