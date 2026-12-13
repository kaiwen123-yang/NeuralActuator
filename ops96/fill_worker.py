"""One admitted job. Launch through the existing training, checkpoint and rollout verifier."""
from common import *
import shutil,traceback
import fill_runtime as rt
import fill_policy as fp
import future_env as future
import p1_retry as p1
from relay_policy import check_parent,check_shapes,check_load_text,require
from parallel_measure import observe_new
from preflight import link_inputs
from queue96 import schedule
from evaluate import evaluate,WEIGHTS
from audit import audit
import s1_retry as s1
from s1_checks import OLD,CFG
from s1_policy import check_updates

def verify(items,loc):
    source_ok()
    require(not git(KIT,'status','--porcelain') and sys.flags.optimize==0,'execution kit')
    require(os.environ.get('JAX_PLATFORMS')=='cuda' and os.environ.get('JAX_PLATFORM_NAME')=='gpu','backend')
    require(not any(k.startswith('CUDA_MPS_') for k in os.environ),'must not join MPS')
    require(sha(STATE/'freeze.txt')==rt.manifest('W1')['environment_sha256'],'base environment changed')
    gate=read(STATE/'gate.json')
    require(audit(loc)==items and sha(loc/'files.tsv')==gate['source'] and sha(PUBLIC/'r0/jobs.json')==gate['jobs'],'inputs')

def parent(code,items):
    prev=fp.PARENTS.get(code)
    if not prev:
        require(not items[code]['settings'].get('resume_from') and not items[code]['parent'],'unexpected parent')
        return None
    if code in ('W2','W4') and rt.manifest('W1').get('training_exit_code')==143:
        from w1_parent import released,CK
        released(code,items)
        return CK
    if code in ('W2','W4') and rt.waiting_w1(rt.current()):
        receipt=read(rt.PUB/'W1-replay.json')
        require(receipt['checkpoint_sha256']==rt.manifest('W1')['checkpoint_sha256'],'W1 changed')
        for tag in ('raw','ema'):
            path=rt.PUB/'W1'/tag/'result.json'
            require(sha(path)==receipt[tag] and read(path)['evaluation_exit_code']==0,'missing W1 evaluation')
    return check_parent(ROOT,PUBLIC,items,code,rt.manifest(prev),fp.PARENTS)

def manifest_ready(code):
    m=rt.manifest(code)
    return m.get('status')=='evaluating' and m['training_exit_code']==0 and m['git']==rt.REVISION and m['training_verified']
class Driver:
    def __init__(self,ticket):
        self.ticket=ticket;self.code=ticket['action'];self.key=ticket['key']
        self.q=ticket['fraction']
        self.items=read(PUBLIC/'r0/jobs.json')
        self.private=rt.AREA/'probes'/self.key
        self.public=rt.PUB/'workers'/self.key
        self.private.mkdir(parents=True,exist_ok=False)
        self.public.mkdir(parents=True,exist_ok=False)
        self.cache=self.private/'cache'
        self.ck=None
    def allowed(self,q=None):
        return rt.before_launch(self.code,q or self.q)
    def run(self,cmd,cwd,dest,mode):
        q=min(self.q,.06) if mode=='evaluating' else self.q
        if mode=='evaluating' and self.code=='S1':q=self.q
        if mode=='evaluating':
            # Retain the live reservation across both evaluators. The main queue
            # can only use this gap if every other CUDA process has disappeared.
            rt.identify(rt.current(),checking_evaluation=True)
            require(q<=self.q and manifest_ready(self.code),'unexpected eval transition')
            baseline=sorted(rt.procs())
        else:baseline=self.allowed(q)
        env=dict(os.environ,XLA_PYTHON_CLIENT_PREALLOCATE='true',XLA_CLIENT_MEM_FRACTION=str(q),
                 JAX_COMPILATION_CACHE_DIR=str(self.cache))
        if mode=='diagnostic' and self.code=='S1':
            env.update(NA96_VALIDATION_PROBE='1',NA96_S1_DIAG='1',
                       JAX_COMPILATION_CACHE_DIR=str(self.private/'diag-cache'))
        future.validate_context(self.code,env,cwd)
        if mode in ('training','evaluating'):
            m=rt.manifest(self.code)
            require(cwd==ROOT/m['training_path'] and m['git']==rt.REVISION,'run identity')
            require(m['mujoco']==m['mjx']==future.VERSION and m['environment_sha256']==future.DIGEST,'wrong training environment')
            require(sha(ROOT/'runs'/m['run_id']/'dependencies.txt')==future.DIGEST,'wrong run freeze')
            if mode=='training':
                require(cmd==['bash','scripts/train_'+m['job']+'.sh','0'],'entrypoint')
            else:
                require(m['training_verified'] and m['training_exit_code']==0 and cmd[1].startswith('evaluate_actuator'),'evaluation')
        def allocated(pids):
            if pids:
                if not self.lock.closed:self.lock.close()
                write(rt.AREA/'events'/(self.key+'.allocated'),dict(at=now(),code=self.code,run_id=rt.manifest(self.code)['run_id']))
        result=observe_new(cmd,cwd,dest,env,baseline,mode,admission=allocated if mode=='training' else None)
        if not result['exit_code']:
            peak=result['peaks']['all']
            if self.code in future.FUTURE:
                require(result.get('solver_library')=='libmujoco.so.3.10.0','runtime solver library not confirmed')
            require(peak['process_mib']>0,'no CUDA process')
            if mode in ('diagnostic','release'):
                require(peak['min_free_mib']>=fp.RESERVE and peak['process_mib']<=fp.cost(self.code,q,self.ticket['total_mib']),'measured GPU headroom')
                require(not (dest/'sampler-errors.log').exists(),'telemetry failure')
        return result
    freeze=future.FREEZE
    def archive_previous(self):
        require(self.code=='P1' and not self.ck,'wrong retry')
        self.allowed()
        p1.archive(self.key)
    def check(self):
        self.allowed()
        if self.code=='P1':p1.previous()
        else:
            require(not rt.manifest(self.code) and not list((ROOT/'runs').glob(self.code+'-*')),'duplicate')
            require(not (PUBLIC/'r2'/self.code/'manifest.json').exists(),'public record')
            future.require_pending(self.code)
        require(parent(self.code,self.items)==self.ck,'parent recheck')
        proof=read(self.public/'qualified.json')
        require(proof['passed'] and proof['environment_sha256']==future.DIGEST and proof['fraction']==self.q
                and proof['diag_sha256']==sha(self.private/'shape/passed.json'),'shape gate')
    def metadata(self):
        pm=rt.manifest(fp.PARENTS[self.code]) if self.ck else {}
        return dict(execution='CUDA',allocation_fraction=self.q,launch_generation=future.SCOPE,
                    restart_of=p1.OLD if self.code=='P1' else None,
                    controller_commit=git(future.EXTENSION,'rev-parse','HEAD'),
                    environment_sha256=future.DIGEST,mujoco=future.VERSION,mjx=future.VERSION,
                    parent_environment_sha256=pm.get('environment_sha256'),
                    qualification_sha256=sha(self.public/'qualified.json'),
                    admission=self.key,cpu_affinity=sorted(os.sched_getaffinity(0)),
                    initialization='author_resume_from' if self.ck else 'fresh_original_seed')
    def observe(self,cmd,cwd,dest):
        m=rt.manifest(self.code)
        if self.ck:
            ref=self.items[self.code]['settings']['resume_from']
            require(sha(cwd/ref)==m['parent_checkpoint_sha256']==sha(self.ck),'input checkpoint')
        if self.code=='P1' and m['status']=='training':
            require(m['restart_of']==p1.OLD and m['seed']==2 and m['parent'] is None and not list((cwd/'outputs').glob('*.pkl')),'P1 must initialize from seed')
        return self.run(cmd,cwd,dest,m['status'])
    def check_loaded(self,run,m):
        text=(run/'console.log').read_text(errors='replace')
        if self.ck:check_load_text(text,self.code,self.items[self.code]['settings'])
        else:require('Loading pretrained params from' not in text and 'Successfully loaded checkpoint' not in text,'unexpected resume')
    def replay(self):
        m=rt.manifest('W1')
        ck=check_parent(ROOT,PUBLIC,self.items,'W2',m)
        source=ROOT/m['training_path']
        receipt=dict(at=now(),parent=m['run_id'],checkpoint_sha256=sha(ck),mode='parallel rollouts only, original owner retains status')
        for tag in ('raw','ema'):
            require(rt.waiting_w1(rt.current()),'primary owner took GPU')
            target=rt.PUB/'W1'/tag
            evaluate(m['job'],source,ck,sha(ck),tag,self.private/tag,target,
                     observer=lambda a,b,c:self.run(a,b,c,'replay'))
            result=read(target/'result.json')
            require(result['variant']==tag and result['n_tasks']==9 and result['checkpoint_sha256']==sha(ck)
                    and result['evaluation_exit_code']==0,'W1 rollout')
            receipt[tag]=sha(target/'result.json')
        write(rt.PUB/'W1-replay.json',receipt)
        return 0
    def qualify(self):
        c=self.code
        d=self.private/'shape'
        d.mkdir();link_inputs(d)
        if self.ck:
            p=d/self.items[c]['settings']['resume_from']
            p.parent.mkdir(exist_ok=True);shutil.copyfile(self.ck,p)
            require(sha(p)==sha(self.ck),'diagnostic parent')
        rt.register(c,self.private)
        probe_kit=future.EXTENSION if getattr(self,'w1_review',False) else KIT
        rc=self.run([sys.executable,'-B',str(probe_kit/'ops96/slot_probe.py'),c],d,d,'diagnostic')
        write(self.public/'resources.json',rc)
        require(rc['exit_code']==0,'resource qualification failed')
        x=read(d/'passed.json')
        require(x['code']==c and x['job']==JOBS[c][0] and x['diagnostic_only'],'wrong probe')
        cfg=self.items[c]['settings']
        expected=list(dict.fromkeys(cfg.get('curriculum_steps',[])+[cfg['rollout_steps']]))
        require(x['mujoco']==x['mjx']==future.VERSION and x['seed']==self.items[c]['seed'],'preflight version or seed')
        require(x['parent_checkpoint_sha256']==(sha(self.ck) if self.ck else None),'probe parent')
        require(all(r['accepted'] and r['finite'] and r['grad_finite'] and not r['total_notfinite'] and not r['notfinite_count']
                    and r['max_param_delta']>0 and not r['nan_in_outputs'] for r in x['updates']),'rejected diagnostic update')
        require(x['windows']==expected and [r['window'] for r in x['updates'] if r['accepted']]==[h for h in expected for _ in range(2)],'missing update')
        require(all(r['backend']=='gpu' and r['x64'] and r['batch']==cfg['batch_size'] for r in x['updates']),'backend/precision')
        require(all(rc['peaks'][str(w)]['process_mib']>0 for w in expected),'per-window data missing')
        write(self.public/'diagnostic.json',x)
        verify(self.items,self.private/'post')
        future.check_install(c)
        write(self.public/'qualified.json',dict(passed=True,at=now(),windows=expected,fraction=self.q,environment_sha256=future.DIGEST,diag_sha256=sha(d/'passed.json')))
    def dispatch(self):
        c=self.code
        future.check_install(c)
        verify(self.items,self.private/'before')
        if c=='S1':return self.s1()
        if c=='replay':return self.replay()
        self.ck=parent(c,self.items)
        if c=='P1':p1.previous()
        else:future.require_pending(c)
        if c in ('P2','P3','W2','W3'):check_shapes(self.items,c)
        self.qualify()
        self.check()
        rt.register(c)
        if c=='P1':return schedule(only=c,p1_retry=self)
        return schedule(only=c,future_worker=self)
    def s1(self):
        self.allowed()
        freeze,meta=s1.recheck(self.private/'check-before')
        require(meta==read(s1.PUB/'environment.json') and freeze==(s1.LOCAL/'freeze.txt').read_text(),'S1 environment')
        require(not (s1.LOCAL/'claimed').exists(),'already retried')
        d=self.private/'shape';d.mkdir();link_inputs(d)
        rt.register('S1',self.private)
        # Run from the same registered private input directory. The upstream
        # evaluator, config and model are verified before and after execution.
        s1.state('gpu_release_check',backend='cuda',fraction=self.q,key=self.key)
        ck=ROOT/'assets'/WEIGHTS['force_sensor']
        def release(cmd,cwd,dest):
            require(cwd==SRC and cmd[1]=='evaluate_actuator.py' and (d/cmd[1]).resolve()==SRC/cmd[1],'release source')
            return self.run(cmd,d,dest,'release')
        target=self.public/'release'
        evaluate('force_sensor',SRC,ck,read(STATE/'force_sensor.release.json')['ck'],'release',self.private/'official',target,observer=release)
        s1.release_check(read(target/'result.json'))
        s1.state('gpu_preflight',backend='cuda',fraction=self.q,key=self.key)
        rc=self.run([sys.executable,'-B',str(HERE/'diag.py'),'force_sensor'],d,d,'diagnostic')
        write(self.public/'resources.json',rc)
        if (d/'updates.json').is_file():shutil.copyfile(d/'updates.json',self.public/'updates.json')
        if rc['exit_code']:
            log=(d/'console.log').read_text(errors='replace')
            if 'RESOURCE_EXHAUSTED' in log or 'out of memory' in log.lower():
                return 76
            raise RuntimeError('S1 diagnostic failed')
        updates=read(d/'passed.json')['updates']
        check_updates(updates)
        from history import events
        import math
        scores=events(d/'diagnostic-logs')[5000]
        require(all(math.isfinite(scores[k]) for k in ('Loss/Val_Total','Test/Max_deg')),'S1 320-step validation or test')
        write(self.public/'test-5000.json',dict(epoch=5000,diagnostic=True,validation=scores['Loss/Val_Total'],test=scores['Test/Max_deg']))
        require(all(rc['peaks'][str(h)]['process_mib']>0 for h in (128,256,320)),'S1 shape measurement')
        require(all(r['peak_allocator_bytes']>0 for r in updates),'allocator telemetry')
        freeze2,meta2=s1.recheck(self.private/'check-after')
        require(freeze2==freeze and meta2==meta,'post-diagnostic change')
        self.allowed()
        write(s1.PUB/'gpu-resources.json',rc);write(s1.PUB/'gpu-updates.json',updates)
        with (s1.LOCAL/'claimed').open('x') as f:print(now(),rt.REVISION,self.key,file=f)
        s1.state('gpu_passed',accepted=len(updates),gpu_peak_mib=rc['peaks']['all']['process_mib'],fraction=self.q,key=self.key)
        rt.register('S1')
        rc=schedule(only='S1',s1_retry=Retry(self))
        done=rt.manifest('S1')
        require(done['run_id']!=OLD,'original receipt still present')
        s1.state('worker_exited',run_id=done['run_id'],worker_exit=rc,reported=done['status'],
              training_exit_code=done['training_exit_code'],evaluation_exit_code=done['evaluation_exit_code'])
        return rc
class Retry(s1.Retry):
    def __init__(self,driver):self.d=driver
    def available(self):self.d.allowed()
    def check(self):
        self.available();s1.previous()
        require(not git(KIT,'status','--porcelain') and git(KIT,'rev-parse','HEAD')==rt.REVISION,'kit')
        require(sha(self.freeze)==read(s1.PUB/'environment.json')['environment_sha256'],'freeze')
        require((s1.LOCAL/'claimed').read_text().split()[-1]==self.d.key and read(s1.STATUS)['stage']=='gpu_passed','ticket')
        require(read(self.d.public/'resources.json')['exit_code']==0,'preflight')
        updates=read(self.d.private/'shape/passed.json')['updates']
        check_updates(updates)
        require(updates==read(s1.PUB/'gpu-updates.json'),'diagnostic receipt changed')
    def metadata(self):
        return dict(super().metadata(),controller_commit=git(future.EXTENSION,'rev-parse','HEAD'),allocation_fraction=self.d.q,admission=self.d.key,launch_generation='event-backfill')
    def execute(self,cmd,cwd,dest,mode):return self.d.run(cmd,cwd,dest,mode)
def entry(key):
    t=read(rt.AREA/'tickets'/(key+'.json'))
    require(t['key']==key and t['git']==rt.REVISION and t['parent_pid']==os.getppid(),'dispatcher identity')
    code=t['action']
    require(code in fp.AFFINITY and not (rt.AREA/'events'/(key+'.exit')).exists(),'ticket')
    with (STATE/'successor-registration.lock').open('a') as lock:
        # Parent admits no further job until this child reports a measured
        # allocation or exits. Only one controller holds the dispatch locks.
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX)
        require(not t.get('solo'),'no legacy exclusive dispatch')
        try:snap=rt.observe_plan(t['skip'],t['floor'])
        except (rt.psutil.Error,FileNotFoundError,ProcessLookupError,ValueError) as e:
            print('deferred before any GPU work',type(e).__name__)
            return 75
        if snap['action']!=code or snap.get('fraction')!=t['fraction']:return 75
        driver=Driver(t)
        driver.lock=lock
        return driver.dispatch()
if __name__=='__main__':
    try:result=entry(sys.argv[1])
    except Exception:
        traceback.print_exc()
        result=2
    sys.exit(result)
