"""D54 event-driven handover to verified dependencies. Never manipulates live trainer processes."""
from pathlib import Path
import sys,os,fcntl,shutil,subprocess as sp
KIT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(KIT_ROOT/'server96'))
from common import *
from relay_policy import PRED,CHAINS,PROFILES,ready,require,check_shapes,check_parent,admit,check_load_text
from signals96 import Changes,MOVED,CLOSE
from audit import audit
from measure import check_free,procs
from parallel_measure import observe_new
from wide_safety import servers,clients,control
import psutil
GID='def9b7ff6652'
COHORT=STATE/('expanded-'+GID+'.json')
LOCAL=STATE/'relay-20261212'
PUB=PUBLIC/'parallel/relay-20261212'
ORIGINAL={'F1','F2','P1','U1','U2'}
ANCHORS={'F1','F2','U1','U2'}
def get(c):
    p=STATE/'jobs'/(c+'.json')
    return read(p) if p.is_file() else {}
def resolved(g):
    require(g['name']==GID and set(g['codes'])>=ORIGINAL and set(g['codes'])<=ORIGINAL|set(PRED),'unexpected cohort')
    require(g['slots']==5 and g['primary_pid']==41479 and g['commit']=='449defc5668102744b28b0f00d049f325488ec95','unexpected owner')
    require(g['pipe']==str(ROOT/'wide-services/formal-1797012173/pipe') and os.environ.get('CUDA_MPS_PIPE_DIRECTORY')==g['pipe'],'service endpoint')
    service=Path(g['pipe']).parent
    require(read(service/'purpose.json')==dict(purpose='formal_only',disposable_clients_permitted=False),'service purpose')
    require(os.environ['CUDA_MPS_LOG_DIRECTORY']==str(service/'logs'),'service log directory')
    require(int((service/'pipe/nvidia-cuda-mps-control.pid').read_text())==g['daemon'],'daemon changed')
    require(psutil.Process(g['daemon']).environ().get('CUDA_MPS_PIPE_DIRECTORY')==g['pipe'],'foreign daemon')
    return service
def ids():
    g=read(COHORT);resolved(g)
    s=servers();require(len(s)==1,'inactive or multiple MPS servers')
    sid,=s
    members=clients(sid)
    apps=procs()
    registered={}
    for c in {'W1'}|set(g['codes']):
        m=get(c)
        if m.get('training_path') and m.get('run_id'):
            path=ROOT/'runs'/m['run_id']/'code/NeuralActuator'
            require(path==ROOT/m['training_path'] and path.resolve()==path,'unknown training path')
            registered[str(path)]=c
    running={}
    for pid in set(apps)-s:
        p=psutil.Process(pid);name=registered.get(str(Path(p.cwd()).resolve()))
        require(name is not None and name not in running,'unregistered GPU workload')
        require(any('actuator' in term for term in p.cmdline()),'wrong program')
        require((pid in members)==(name[0]!='W'),'GPU owner did not match expected service')
        running[name]=pid
    require(set(members)=={p for k,p in running.items() if k[0]!='W'},'unregistered MPS client')
    return running
def conditions(child,probe=False):
    # The primary owner cannot have reached any downstream assignment while
    # W1 is in train or waiting to enter its standalone post-training evaluation.
    require(not (STATE/'queue.exit').exists() and not (PUBLIC/'server_queue_exit.json').exists(),'master finished')
    require(get('W1').get('status') in ('training','evaluating'),'primary queue has advanced')
    owner=psutil.Process(read(COHORT)['coordinator'])
    require(any(t.endswith('/wide_formal.py') or t=='project/ops96/wide_formal.py' for t in owner.cmdline()),'former coordinator is gone')
    require('queue96.py' in ' '.join(psutil.Process(41411).cmdline()),'master queue is gone')
    require(not get(child) and not (PUBLIC/'r2'/child/'manifest.json').exists() and not list((ROOT/'runs').glob(child+'-*')),'child already assigned')
    require(not (ROOT/'runs'/get('W1')['run_id']/'evaluation/raw/launch.json').exists(),'standard W1 evaluator took GPU')
    require(not (STATE/'expanded-formal-01.exit').exists(),'prior formal group closed')
    running=ids()
    require(len([k for k in ANCHORS if k in running and get(k)['status']=='training'])>=2,'leave to original queue when the group is draining')
    require(len(running)<=6,'too many workloads')
    if not probe:
        require(not any(k.startswith(child[0]) for k in running),'family slot not free')
        admit(check_free(),child[0],len(running),True)
    return running
def validate_kit():
    require(sys.flags.optimize==0 and os.environ.get('JAX_PLATFORMS')=='cuda','unsafe interpreter or backend')
    source_ok()
    require(not git(KIT,'status','--porcelain'),'kit changed')
    gate=read(STATE/'gate.json')
    require(gate['jobs']==sha(PUBLIC/'r0/jobs.json') and gate['source']==sha(PUBLIC/'r0/files.tsv'),'inputs differ from preflight')
    items=read(PUBLIC/'r0/jobs.json')
    shapes={c:check_shapes(items,c) for c in PRED}
    for c in PRED:
        name=items[c]['job']
        require(sha(SRC/'configs'/(name+'.yaml'))==items[c]['config_sha256'],'config altered')
        require(sha(SRC/'scripts'/('train_'+name+'.sh'))==items[c]['script_sha256'],'command altered')
    shapes_tsv=tsv(PUBLIC/'parallel/expansion-20261212/shapes.tsv')
    p=[v for v in shapes_tsv if v['code']=='P1' and v['window']=='128' and float(v['fraction'])==.06]
    require(len(p)==1 and int(p[0]['accepted'])==2 and float(p[0]['peak_process_mib'])<=PROFILES['P']['mib'],'Franka envelope')
    w=read(STATE/'weight_all.diagnostic.json')
    require(w['status']=='passed' and [r['window'] for r in w['windows']]==[128,256,320],'W1 diagnostic')
    wprof=[r for r in tsv(PUBLIC/'parallel/saturation-6p_9ej6r/windows.tsv') if r['code']=='W1']
    require([int(r['window']) for r in wprof]==[128,256,320] and max(float(r['process_mib']) for r in wprof)<PROFILES['W']['mib'],'OMX measured envelope')
    require(sha(STATE/'freeze.txt')==get('P1')['environment_sha256']==get('W1')['environment_sha256'],'environment changed')
    return items,shapes
def receipt(tag,**kw):
    write(PUB/(tag+'.json'),dict(at=now(),**kw))
    print(now(),tag,kw.get('action',''),flush=True)
def register(child):
    # Add only the qualified name to the runtime process whitelist. No group worker,
    # GPU quota, launch receipt, input, or existing run path is replaced.
    g=read(COHORT);resolved(g)
    if child in g['codes']:return
    prior=sha(COHORT);record=LOCAL/(child+'-roster-before.json')
    if not record.exists():shutil.copy2(COHORT,record)
    require(sha(COHORT)==prior,'membership changed')
    g['codes'].append(child)
    write(COHORT,g)
    receipt(child+'-registry',action='allow own formal run path on existing admission checks',before_sha256=prior,after_sha256=sha(COHORT))
def cache_for(child,prev):
    cache=ROOT/'cache'/('successor-'+child+'-'+git(KIT,'rev-parse','--short','HEAD'))
    if not cache.exists():cache.mkdir()
    require(cache.resolve().parent==ROOT/'cache','cache path')
    launch=read(ROOT/'runs'/prev['run_id']/'launch.json')
    old=Path(launch['env']['JAX_COMPILATION_CACHE_DIR']).resolve()
    require(old.is_relative_to(ROOT/'cache') and old!=cache,'cache lineage')
    found=[]
    for p in old.glob('*-cache'):
        if p.is_symlink() or not p.is_file() or p.stat().st_size==0:continue
        target=cache/p.name
        if not target.exists():shutil.copy2(p,target)
        require(not target.is_symlink() and sha(target)==sha(p),'cache mismatch')
        found.append(p.name)
    write(LOCAL/(child+'-compilation.json'),dict(parent=prev['run_id'],binaries=found,at=now()))
    return cache
class Slot:
    def __init__(self,code,items):
        self.handle=None
        self.code=code;self.items=items;self.kind=code[0];self.profile=PROFILES[self.kind]
        self.prev=get(PRED[code]);self.ck=check_parent(ROOT,PUBLIC,items,code,self.prev)
        self.commit=git(KIT,'rev-parse','HEAD')
    def check(self):
        require(check_parent(ROOT,PUBLIC,self.items,self.code,get(PRED[self.code]))==self.ck and sha(self.ck)==self.prev['checkpoint_sha256'],'parent changed')
        require(git(KIT,'rev-parse','HEAD')==self.commit,'execution revision changed')
        conditions(self.code)
    def metadata(self):
        return dict(execution=self.profile['method'],allocation_fraction=self.profile['fraction'],
                    cpu_affinity=sorted(os.sched_getaffinity(0)),cohort=GID if self.kind=='P' else None,
                    predecessor_verified_at=now(),launch_generation='natural-successor',initialization='author_resume_from')
    def observe(self,cmd,cwd,dest):
        m=get(self.code)
        require(cwd==ROOT/m['training_path'],'wrong worktree')
        if m['status']=='training':
            require(cmd==['bash','scripts/train_'+m['job']+'.sh','0'],'wrong training command')
            require(sha(cwd/self.items[self.code]['settings']['resume_from'])==self.prev['checkpoint_sha256'],'wrong local parent')
            fraction=self.profile['fraction']
        else:
            expected='evaluate_actuator_franka.py' if self.kind=='P' else 'evaluate_actuator.py'
            require(m['status']=='evaluating' and m['training_verified'] and m['training_exit_code']==0 and cmd[1]==expected,'evaluation path')
            fraction=.06
        env=dict(os.environ,XLA_CLIENT_MEM_FRACTION=str(fraction),XLA_PYTHON_CLIENT_PREALLOCATE='true')
        if self.kind=='W':
            for key in list(env):
                if key.startswith('CUDA_MPS_'):del env[key]
        else:resolved(read(COHORT))
        def allocated(pids):
            if not pids:return
            if self.handle and not self.handle.closed:
                self.handle.close()
                receipt(self.code+'-allocated',action='observed preallocation',run_id=m['run_id'])
        return observe_new(cmd,cwd,dest,env,[41479],m['status'],admission=allocated if m['status']=='training' else None)
    def check_loaded(self,run,m):
        check_load_text((run/'console.log').read_text(errors='replace'),self.code,self.items[self.code]['settings'])
def run_child(child):
    from queue96 import schedule
    items,_=validate_kit()
    with (STATE/'successor-registration.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        slot=Slot(child,items);slot.check()
        register(child)
        cache=cache_for(child,slot.prev)
        os.environ['JAX_COMPILATION_CACHE_DIR']=str(cache)
        receipt(child+'-ready',action='parent and resource checks passed',parent_run_id=slot.prev['run_id'],checkpoint_sha256=sha(slot.ck),commit=slot.commit)
        # Release only after observing this specific process's memory pool.
        slot.handle=f
        return schedule(only=child,successor=slot)

def evaluate_waiting_w1(items):
    """The legacy driver waits for an empty GPU for W1 evaluation. Verify both
    original variants before dispatching W2. Never signal completion for the driver."""
    from evaluate import evaluate
    s=Slot('W2',items);s.check()
    m=s.prev
    require(m['status']=='evaluating','not blocked on W1 evaluation')
    src=ROOT/m['training_path']
    def run_eval(cmd,cwd,dest):
        require(cwd==src and cmd[1]=='evaluate_actuator.py','unexpected evaluation')
        env={k:v for k,v in os.environ.items() if not k.startswith('CUDA_MPS_')}
        env.update(XLA_CLIENT_MEM_FRACTION='.06',XLA_PYTHON_CLIENT_PREALLOCATE='true')
        return observe_new(cmd,cwd,dest,env,[],'post-training-rollout')
    for tag in ['raw','ema']:
        s.check()
        dest=PUB/'W1-predecessor'/tag
        private=LOCAL/'W1-predecessor'/tag
        if not (dest/'result.json').exists():
            evaluate(m['job'],src,s.ck,m['checkpoint_sha256'],tag,private,dest,observer=run_eval)
        result=read(dest/'result.json')
        require(result['checkpoint_sha256']==m['checkpoint_sha256'] and result['evaluation_exit_code']==0 and result['n_tasks']==9 and result['variant']==tag,'W1 rollout receipt')
    receipt('W1-replay',action='separate author evaluations complete, original owner retains its own status',parent=m['run_id'],sha256=sha(s.ck))
def check_replay():
    m=get('W1')
    x=read(PUB/'W1-replay.json')
    require(x['parent']==m['run_id'] and x['sha256']==m['checkpoint_sha256'],'W1 replay changed')
    for tag in ('raw','ema'):
        v=read(PUB/'W1-predecessor'/tag/'result.json')
        require(v['variant']==tag and v['n_tasks']==9 and v['evaluation_exit_code']==0 and v['checkpoint_sha256']==x['sha256'],'unverified W1 replay')
def monitor(kind):
    LOCAL.mkdir(parents=True,exist_ok=True);PUB.mkdir(parents=True,exist_ok=True)
    with (STATE/('relay-'+kind+'.lock')).open('a') as token:
        fcntl.flock(token,fcntl.LOCK_EX|fcntl.LOCK_NB)
        changes=Changes();changes.add(STATE,CLOSE|MOVED)
        changes.add(STATE/'jobs',MOVED|CLOSE)
        items,shapes=validate_kit()
        require(items==audit(LOCAL/('audit-'+kind)),'new audit delta')
        require(sha(LOCAL/('audit-'+kind)/'files.tsv')==read(STATE/'gate.json')['source'],'recheck mismatch')
        running=ids()
        require(get(CHAINS[kind][0])['run_id']==os.environ['RELAY_EXPECTED_RUN'],'root run changed')
        require(set(running)<=ORIGINAL|{'W1'}|set(PRED),'initial owners')
        receipt(kind+'-monitor',action='armed',trigger='inotify only',commit=git(KIT,'rev-parse','HEAD'),
             expected_parent=os.environ['RELAY_EXPECTED_RUN'],profile=PROFILES[kind],shapes={k:v for k,v in shapes.items() if k[0]==kind},
             active_at_check=sorted(running),group=GID)
        for code in CHAINS[kind][1:]:
            while True:
                if (STATE/'queue.exit').exists() or get('W1').get('status') not in ('training','evaluating'):
                    receipt(kind+'-handoff',action='original queue owns remaining work',next_job=code);return
                if get(code):
                    receipt(kind+'-handoff',action='already claimed, no duplicate launch',next_job=code);return
                par=get(PRED[code])
                if not par or par.get('status') in ('failed','blocked_parent','blocked_diagnostic','evaluation_incomplete'):
                    receipt(kind+'-handoff',action='no parent release, leave to original queue',next_job=code);return
                if ready(par,code):
                    if code=='W2' and par['status']!='evaluating':
                        receipt(kind+'-handoff',action='primary driver advanced',next_job=code);return
                    try:conditions(code)
                    except (ValueError,psutil.Error,FileNotFoundError,sp.CalledProcessError) as ex:
                        receipt(kind+'-guard',action='no slot claimed',next_job=code,reason=type(ex).__name__)
                        if sum(get(k).get('status')=='training' for k in ANCHORS)<2:return
                    else:break
                # Subscribe only to status-file changes. No clock trigger.
                list(changes.take())
            if code=='W2':
                with (STATE/'successor-registration.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    evaluate_waiting_w1(items)
            require(not get(code),'job claimed before creation')
            with (ROOT/'logs'/('relay-'+code+'.log')).open('xb') as f:
                p=sp.Popen(['taskset','-c',PROFILES[kind]['cpus'],sys.executable,'-B',str(Path(__file__).resolve()),'worker',code],
                           cwd=ROOT,stdout=f,stderr=sp.STDOUT)
                rc=p.wait()
            m=get(code)
            receipt(code+'-worker',action='worker exited',exit_code=rc,reported=m.get('status'),run_id=m.get('run_id'))
            if rc or m.get('status')!='complete':return
        receipt(kind+'-handoff',action='successors processed, owner will use existing receipts')
def retire_if_orphaned():
    # The original owner only quits after all its own clients have exited. In the
    # rare case it has already returned with the service still in use, retire
    # that exact project daemon after the final successor is fully finished.
    g=read(COHORT)
    if psutil.pid_exists(g['coordinator']) or not (STATE/'expanded-formal-01.exit').exists():return
    endpoint=Path(g['pipe'])
    if not (endpoint/'nvidia-cuda-mps-control.pid').exists():return
    resolved(g)
    if any(clients(s) for s in servers()):return
    if any(get(k).get('status') in ('preparing','evaluating','training') for k in ORIGINAL|{'P2','P3'}):return
    control('quit')
    receipt('empty-service',action='retired empty private service after previous coordinator exit')
if __name__=='__main__':
    mode,code=sys.argv[1:3]
    if mode=='check':
        items,shapes=validate_kit()
        active=conditions(CHAINS[code][1],probe=True)
        print('kit',git(KIT,'rev-parse','HEAD'),'checked',list(shapes),'owners',active)
        require(len(active)==6,'expected current six before enabling the relay')
    elif mode=='worker':
        require(code in PRED,'unknown job')
        if code=='W2':check_replay()
        sys.exit(run_child(code))
    elif mode=='wait':
        require(code in CHAINS,'unsupported family')
        try:monitor(code)
        except BaseException as ex:
            receipt(code+'-error',action='admission or observer failed, original owner remains',failure=type(ex).__name__);raise
        finally:
            if code=='P':retire_if_orphaned()
    else:raise SystemExit(2)
