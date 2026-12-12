"""One clean, exclusive S1 re-run, after the initial six and their evaluations.
No signals, no clock trigger and no edits to a running worker or NVML/MPS settings.
"""
from s1_checks import *
from s1_policy import SIX,reasons,check_updates
from signals96 import Changes,CLOSE,MOVED
from measure import check_free,procs
from parallel_measure import observe_new
from preflight import link_inputs
from audit import audit
from evaluate import evaluate,WEIGHTS
from queue96 import schedule
import fcntl,traceback
LOCAL=BASE_DIR/'retry-01'
STATUS=PUB/'restart.json'
GROUP=STATE/'expanded-def9b7ff6652.json'
COMMIT=git(KIT,'rev-parse','HEAD')
def state(stage,**values):
    m=dict(at=now(),stage=stage,supervisor_pid=os.getpid(),attempt_limit=1,old_run_id=OLD,commit=COMMIT,**values)
    write(STATUS,m)
    with (PUB/'transitions.jsonl').open('a') as f:print(json.dumps(m,ensure_ascii=False),file=f)
    print(m,flush=True)
def jobs():
    return {f.stem:read(f) for f in (STATE/'jobs').glob('*.json')}
def availability(exclude=()):
    g=read(GROUP)
    assert g['name']=='def9b7ff6652' and set(g['codes'])>=set(SIX)-{'W1'}
    closed=(STATE/'expanded-formal-01.exit').exists() and not (Path(g['pipe'])/'nvidia-cuda-mps-control.pid').exists()
    hw=check_free()
    tasks=jobs()
    block=reasons(tasks,closed,set(procs())-set(exclude),hw)
    return dict(blocked_by=block,free_mib=round(hw['free_mib'],2),total_mib=hw['total_mib'],
        active=sorted(c for c,v in tasks.items() if v.get('status') in ('training','preparing','evaluating')))
def recheck(folder):
    old=previous()
    freeze,wheels=environment()
    assert sha(STATE/'freeze.txt')==old['environment_sha256']
    ref=read(STATE/'gate.json')
    assert read(STATE/'force_sensor.diagnostic.json')['status']=='passed'
    items=audit(folder)
    assert items==read(PUBLIC/'r0/jobs.json') and sha(PUBLIC/'r0/jobs.json')==ref['jobs']
    assert sha(folder/'files.tsv')==ref['source']==sha(PUBLIC/'r0/files.tsv')
    m=items['S1']
    assert m['dataset_sha256']==DATA and m['config_sha256']==CFG and m['seed']==0 and m['parent'] is None
    assert m['settings']['batch_size']==32 and m['settings']['epochs']==100000 and not m['settings'].get('resume_from')
    assert not (STATE/'attempt-history/S1'/OLD).exists()
    hashes=cpu_checks()
    return freeze,dict(wheels=wheels,config_sha256=CFG,dataset_sha256=DATA,source_sha256=ref['source'],
                upstream_commit=REV,cpu_files=hashes,environment_sha256=hashlib.sha256(freeze.encode()).hexdigest())
def exclusive():
    gpu=procs()
    assert set(gpu)=={os.getpid()} and 0<gpu[os.getpid()]<3500*2**20,'unexpected CUDA user'
    h=check_free()
    assert h['free_mib']>.94*h['total_mib'] and h['anon_mib']<60000 and h['disk_free_gib']>50
def execute(cmd,cwd,dest,mode):
    exclusive()
    assert os.environ['JAX_PLATFORMS']=='cuda'
    assert Path(os.environ['JAX_COMPILATION_CACHE_DIR'])==LOCAL/'cache'
    env=dict(os.environ,XLA_PYTHON_CLIENT_PREALLOCATE='true',XLA_CLIENT_MEM_FRACTION='.60')
    if mode=='diagnostic':
        env['NA96_S1_DIAG']='1'
        env['NA96_VALIDATION_PROBE']='1'
        env['JAX_COMPILATION_CACHE_DIR']=str(LOCAL/'diag-cache')
    result=observe_new(cmd,cwd,dest,env,[],mode)
    if result['exit_code']==0:
        peaks=result['peaks']['all']
        assert peaks['process_mib']>0 and peaks['min_free_mib']>12000
    return result
def gpu_checks():
    state('gpu_release_check',backend='cuda')
    ck=ROOT/'assets'/WEIGHTS['force_sensor']
    target=PUB/'gpu-release'
    evaluate('force_sensor',SRC,ck,read(STATE/'force_sensor.release.json')['ck'],'release',LOCAL/'gpu-release',target,
             observer=lambda a,b,c:execute(a,b,c,'release'))
    release_check(read(target/'result.json'))
    state('gpu_preflight',backend='cuda')
    d=LOCAL/'diagnostic';d.mkdir()
    link_inputs(d)
    rc=execute([sys.executable,str(HERE/'diag.py'),'force_sensor'],d,d,'diagnostic')
    write(PUB/'gpu-resources.json',rc)
    if (d/'updates.json').exists():shutil.copyfile(d/'updates.json',PUB/'gpu-updates.json')
    assert rc['exit_code']==0
    passed=read(d/'passed.json')
    assert passed['job']=='force_sensor'
    check_updates(passed['updates'])
    assert all(rc['peaks'][str(h)]['process_mib']>0 for h in (128,256,320))
    assert not (d/'sampler-errors.log').exists()
    validate_locked('post-gpu')
    state('gpu_passed',accepted=len(passed['updates']),gpu_peak_mib=rc['peaks']['all']['process_mib'])
def validate_locked(tag):
    freeze,meta=recheck(LOCAL/tag)
    assert meta==read(PUB/'environment.json') and freeze==(LOCAL/'freeze.txt').read_text()
    exclusive()
class Retry:
    code='S1'
    freeze=LOCAL/'freeze.txt'
    def check(self):
        exclusive();previous()
        assert COMMIT==git(KIT,'rev-parse','HEAD') and not git(KIT,'status','--porcelain')
        check_updates(read(LOCAL/'diagnostic/passed.json')['updates'])
        assert read(PUB/'gpu-resources.json')['exit_code']==0
        assert sha(self.freeze)==read(PUB/'environment.json')['environment_sha256']
        assert (LOCAL/'claimed').is_file() and read(STATUS)['stage']=='gpu_passed'
    def metadata(self):
        return dict(execution='CUDA',restart_of=OLD,initialization='fresh_original_seed',
            allocation_fraction=.60,environment_sha256=sha(self.freeze),mujoco='3.10.0',mjx='3.10.0',
            cpu_affinity=sorted(os.sched_getaffinity(0)),gpu_update_receipt=sha(PUB/'gpu-updates.json'))
    def available(self):
        exclusive()
    def execute(self,cmd,cwd,dest,mode):
        return execute(cmd,cwd,dest,mode)
    def archive_previous(self):
        self.available()
        out=PUBLIC/'r2/S1'
        saved=STATE/'attempt-history/S1'/OLD
        target=PUBLIC/'parallel/expansion-20261212/old-attempts/S1'/OLD
        assert not target.exists() and sha(out/'manifest.json')==sha(STATE/'jobs/S1.json')==PRIOR
        saved.mkdir(parents=True,exist_ok=False)
        shutil.copy2(STATE/'jobs/S1.json',saved/'manifest.json')
        assert sha(saved/'manifest.json')==PRIOR
        write(saved/'reason.json',dict(at=now(),reason='single fresh seed-0 retry with isolated matching official MuJoCo/MJX 3.10.0',commit=COMMIT))
        target.parent.mkdir(parents=True,exist_ok=True)
        # Keep the old state entry in place right up to atomic replacement.
        # The legacy queue must never see a vacant S1 name.
        out.rename(target)
    def observe(self,cmd,cwd,dest):
        m=read(STATE/'jobs/S1.json')
        assert m['restart_of']==OLD and m['run_id']!=OLD and cwd==ROOT/m['training_path']
        assert sha(cwd/'configs/force_sensor.yaml')==CFG and sha(self.freeze)==m['environment_sha256']
        if m['status']=='training':
            assert cmd==['bash','scripts/train_force_sensor.sh','0'] and not m['parent_checkpoint_sha256']
            assert not list((cwd/'outputs').glob('*.pkl'))
        else:
            assert m['status']=='evaluating' and m['training_verified'] and m['training_exit_code']==0 and cmd[1]=='evaluate_actuator.py'
        state(m['status'],run_id=m['run_id'],job=m['job'],dest=dest.name)
        return self.execute(cmd,cwd,dest,m['status'])
    def check_loaded(self,run,m):
        text=(run/'console.log').read_text(errors='replace')
        assert 'Loading config from configs/force_sensor.yaml' in text and 'Loading pretrained params' not in text
        assert 'Successfully loaded checkpoint' not in text and 'Resume path not found' not in text
        assert sha(run/'dependencies.txt')==m['environment_sha256']
def claim():
    """One CUDA health check. Keep this same context visible to the original
    queue's wait_idle through all S1 subprocess boundaries. No other context
    is changed. Release our context if a legacy dispatch won the race."""
    if availability()['blocked_by']:return None
    import ctypes as ct
    lib=ct.CDLL('libcuda.so.1')
    ctx=ct.c_void_p()
    assert lib.cuInit(0)==0
    assert lib.cuDevicePrimaryCtxRetain(ct.byref(ctx),0)==0 and ctx.value
    assert lib.cuCtxSetCurrent(ctx)==0
    free=ct.c_size_t();total=ct.c_size_t()
    assert lib.cuMemGetInfo_v2(ct.byref(free),ct.byref(total))==0 and total.value>90000*2**20
    if availability([os.getpid()])['blocked_by']:
        assert lib.cuCtxSetCurrent(None)==0
        assert lib.cuDevicePrimaryCtxRelease_v2(0)==0
        return None
    exclusive()
    return lib,ctx
def wait():
    assert sys.flags.optimize==0 and sys.platform=='linux'
    with (STATE/'s1-retry-01.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not LOCAL.exists() and not STATUS.exists()
        ch=Changes()
        wd=ch.add(STATE,CLOSE|MOVED)
        jd=ch.add(STATE/'jobs',CLOSE|MOVED)
        pipe=Path(read(GROUP)['pipe'])
        if pipe.exists():ch.add(pipe,0x200|0x400)
        freeze,meta=recheck(BASE_DIR/'retry-audit')
        LOCAL.mkdir()
        (LOCAL/'freeze.txt').write_text(freeze)
        write(PUB/'environment.json',meta)
        current=None
        while True:
            snap=availability()
            if not snap['blocked_by']:
                lease=claim()
                if lease:break
                snap=availability()
                if not snap['blocked_by']:continue
            token=(snap['active'],snap['blocked_by'])
            if token!=current:
                state('waiting_for_release',trigger='inotify',**snap)
                current=token
            # React only to state transitions, never to clock ticks.
            for key,mask,name in ch.take():
                if key==wd and name not in ('expanded-formal-01.exit','queue.exit','events.jsonl'):continue
                if key==jd and not name.endswith('.json'):continue
                break
            else:continue
        with (LOCAL/'claimed').open('x') as f:print(now(),COMMIT,file=f)
        state('verifying_environment')
        validate_locked('before-gpu')
        gpu_checks()
        rc=schedule(only='S1',s1_retry=Retry())
        done=read(STATE/'jobs/S1.json')
        assert done['run_id']!=OLD
        state('worker_exited',run_id=done['run_id'],worker_exit=rc,reported=done['status'],
              training_exit_code=done['training_exit_code'],evaluation_exit_code=done['evaluation_exit_code'])
        if (STATE/'queue.exit').exists():
            from watch import refresh
            refresh(True)
        return rc
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        freeze,meta=recheck(BASE_DIR/'retry-check')
        print('preflight evidence verified',meta['environment_sha256'],availability())
    elif sys.argv[1:]==['wait']:
        try:rc=wait()
        except BaseException as exc:
            traceback.print_exc()
            if STATUS.exists() and read(STATUS).get('supervisor_pid')==os.getpid():
                state('error',failed_phase=read(STATUS)['stage'],exception=type(exc).__name__)
                print('inspect recovery log, no automatic retrial',flush=True)
            raise
        sys.exit(rc)
    else:raise SystemExit(2)
