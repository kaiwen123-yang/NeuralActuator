"""Event-only supervision for the authorized D54 post-Done condition.
Never install hooks in a trainer. No deadline while a training loop is running.
"""
from common import *
import fcntl,math,re,select,shlex,shutil,signal,stat,tempfile,time,traceback
import psutil
from signals96 import Changes,CLOSE,MODIFY,MOVED
from w1_lanes import review,require,rt,fp,future,pidfd,g
from collections import Counter

GRACE=600
OUT=review.PUB/'termination'
PRIVATE=review.PRIVATE/'tails'
# Explicit exclusion of the private MPS cohort, including on metadata errors.
OWNED=set(future.FUTURE)-{'F1','F2','U2','W1'}
FLAGS=MOVED|CLOSE|0x100

def note(kind,**fields):
    r=dict(at=now(),event=kind,**fields)
    with (OUT/'events.jsonl').open('a') as log:print(json.dumps(r,allow_nan=False),file=log)
    print(r,flush=True)

def tail(path):
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-16384))
        return f.read().decode(errors='replace')

def finished(s):
    return s.endswith('\nDone.\n')

def regular(f):
    require(f.resolve()==f and stat.S_ISREG(f.lstat().st_mode),'not a normal file')
    v=f.stat()
    return v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns,v.st_ctime_ns

def conclusion(text,epoch,budget):
    require(finished(text) and 'Traceback (most recent call last)' not in text,'no clean Done')
    prefix,sep,stats=text.rpartition('Saving last model...')
    require(sep and 'last_params.pkl' in stats and 'MODEL STATISTICS' in stats and 'Measuring inference speed...' in stats,'missing save or benchmark')
    fps,lat=re.findall(r'Inference FPS: ([\d.]+)\s+Latency: ([\d.]+) ms/inference',stats)[-1]
    require(all(math.isfinite(float(x)) and float(x)>0 for x in (fps,lat)),'invalid timing')
    require(0<=epoch<budget,'epoch range')
    if 'EARLY STOPPING:' in prefix:
        require('EARLY STOPPING: Target reached!' in prefix and re.search(r'ALL tasks @Full trajectory meet: [^\n]+ after '+str(epoch)+r' epochs\b',prefix),'no matching author stop')
        return 'author_early_stop'
    require(epoch+1==budget,'incomplete training')
    return 'budget'

def standalone(m):
    return (m.get('code') in OWNED and m.get('execution')=='CUDA' and m.get('status')=='training'
        and m.get('mujoco')==m.get('mjx')=='3.10.0' and m.get('git')==rt.REVISION
        and m.get('environment_sha256')==future.DIGEST and m.get('training_exit_code') is None)

def directory(m):
    c=m['code'];run=m['run_id'];job=JOBS[c][0]
    require(m.get('job')==job and re.fullmatch(c+'-'+job+'-[a-z0-9_]{8}',run),'run identity')
    loc=ROOT/'runs'/run
    require(loc.resolve()==loc and loc/'code/NeuralActuator'==ROOT/m['training_path'] and
            ROOT/m['output_path']==loc/'code/NeuralActuator/outputs','location')
    return loc

def identity(m):
    c=m['code'];base=directory(m);src=base/'code/NeuralActuator'
    require(standalone(m) and not (base/'exit.json').exists() and read(STATE/'jobs'/(c+'.json'))==m
            and read(PUBLIC/'r2'/c/'manifest.json')==m,'no longer training')
    require(sha(PUBLIC/'r0/jobs.json')==review.TASKS_HASH and m['upstream_commit']==REV,'inventory')
    item=read(PUBLIC/'r0/jobs.json')[c];job=m['job']
    script='scripts/train_'+job+'.sh';config='configs/'+job+'.yaml'
    require(m['argv']==['bash',script,'0'] and sha(src/script)==item['script_sha256']
            and sha(src/config)==sha(base/'original.yaml')==m['config_sha256']==item['config_sha256']
            and m['dataset_sha256']==item['dataset_sha256'] and m['max_epochs']==item['settings']['epochs']
            and m['seed']==item['seed'] and sha(base/'dependencies.txt')==future.DIGEST,'entry point')
    shell=read(base/'live.json');owner=psutil.Process(shell['pid'])
    require(abs(owner.create_time()-shell['created'])<.01 and Path(owner.cwd())==src and owner.cmdline()==m['argv'],'bash identity')
    proc,=owner.children()
    args=shlex.split((src/script).read_text().split('CUDA_VISIBLE_DEVICES=$GPU ')[-1].replace('\\\n',' '))
    require(args[0]=='python' and args[1] in ('train_actuator_diffsim.py','train_actuator_diffsim_franka.py','train_actuator_diffsim_so101.py')
        and args[2:4]==['--train_config',config] and sha(src/args[1])==item['source_sha256']
        and proc.cmdline()==args and Path(proc.cwd())==src and not proc.children()
        and os.path.samefile(proc.exe(),sys.executable),'trainer identity')
    env=proc.environ()
    require(not any(k.startswith('CUDA_MPS_') for k in env)
            and env.get('CUDA_VISIBLE_DEVICES')=='0' and env.get('JAX_PLATFORMS')=='cuda'
            and env.get('JAX_PLATFORM_NAME')=='gpu' and proc.name().startswith('python'),'backend')
    mem=rt.procs().get(proc.pid)
    require(mem is not None and mem>0,'GPU no longer assigned')
    return (proc.pid,proc.create_time(),owner.pid,owner.create_time()),round(mem/2**20,2)

def details(token,mem):
    pid=token[0];p=psutil.Process(pid)
    wchans=Counter()
    for th in p.threads():
        try:wchans[Path('/proc',str(pid),'task',str(th.id),'wchan').read_text().strip()]+=1
        except OSError:pass
    return dict(at=now(),pid=pid,threads=p.num_threads(),thread_waits=wchans,
                cpu_s=sum(p.cpu_times()[:2]),rss_mib=round(p.memory_info().rss/2**20,3),
                gpu_mib=mem,io=p.io_counters()._asdict())

def files(m):
    base=directory(m);job=m['job'];out=base/'code/NeuralActuator/outputs'
    folder,=(out/('logs_'+job)).glob('run_*')
    return (base/'console.log',folder/'log.txt',out/(job+'_params.pkl'),folder/'last_params.pkl')

def stable(m):
    group=files(m)
    stamps=tuple(regular(f) for f in group)
    require(all(finished(tail(f)) for f in group[:2]),'logs are not both terminal')
    return stamps

def verify_artifacts(m,folder,console=None):
    # validate() writes only through a private temp root. The code link exposes the original
    # tracked files and outputs for reading. Discard its private temporary status flags.
    from queue96 import validate
    base=directory(m);logs=files(m)
    require(sha(logs[2])==sha(logs[3]),'final pair mismatch')
    (folder/'code').symlink_to(base/'code',target_is_directory=True)
    private=dict(m)
    validate(folder,folder/'audit',private,read(PUBLIC/'r0/jobs.json')[m['code']])
    info=private['training_summary']
    require(info['events']==info['epoch']+1 and not info['missing_train_events'] and info['all_logged_train_finite'],'incomplete event stream')
    causes=[conclusion(tail(f),info['epoch'],m['max_epochs']) for f in (console or logs[0],logs[1])]
    require(causes[0]==causes[1]==private['stop_reason'],'disagreeing logs')
    if causes[0]=='author_early_stop':require(info['last_test_epoch']==info['epoch'],'no last test')
    for f in (console or logs[0],*logs[1:]):
        shutil.copyfile(f,folder/f.name)
        require(sha(f)==sha(folder/f.name),'unstable copy')
    return dict(epoch=info['epoch'],cause=causes[0],events=info['events'],tests=info['test_count'],
                final_sha256=sha(logs[2]),log_copy_sha256=sha(logs[3]),console_sha256=sha(console or logs[0]),
                log_sha256=sha(logs[1]),best_test_sha256=private['checkpoint_sha256'],formal_completion=False)

def qualified(m,elapsed,stable_seconds,token,current,alive):
    return standalone(m) and elapsed>=GRACE and stable_seconds>=GRACE and token==current and alive

def act(entry):
    m,token,fd,stamps,start,initial=entry
    key=m['run_id']
    require(time.monotonic()-start>=GRACE and stable(m)==stamps,'insufficient grace or files changed')
    current,mem=identity(m)
    require(token==current and not select.select([fd],[],[],0)[0],'trainer changed')
    folder=PRIVATE/key
    folder.mkdir(exist_ok=False)
    checks=verify_artifacts(m,folder)
    data=dict(run_id=key,code=m['code'],git=g.HERE_GIT,initial=initial,after=details(token,mem),
              verified=checks,action='single_SIGTERM_requested',group_signal=False,at=now(),grace_s=GRACE)
    require(stable(m)==stamps and sha(files(m)[2])==sha(files(m)[3])==checks['final_sha256'],'unstable final pair')
    current,mem=identity(m)
    require(qualified(m,time.monotonic()-start,time.time()-max(v[3] for v in stamps)/1e9,
                     token,current,not select.select([fd],[],[],0)[0]),'final identity or time')
    require(identity(m)[0]==token and stable(m)==stamps,'changed after validation')
    write(OUT/(key+'.json'),data)
    signal.pidfd_send_signal(fd,signal.SIGTERM)
    note('SIGTERM_sent',code=m['code'],run_id=key,pid=token[0],elapsed_s=round(time.monotonic()-start,2))

def run():
    require(not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu','CPU only')
    require(hasattr(signal,'pidfd_send_signal') and not git(future.EXTENSION,'status','--porcelain'),'runtime')
    lock=(ROOT/'tmp/after-Done.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ch=Changes();root=ch.add(STATE,FLAGS);jobs=ch.add(STATE/'jobs',FLAGS)
    OUT.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(parents=True,exist_ok=True)
    watched={};done=set();pending={};last={}
    def refresh():
        for code in JOBS:
            m=rt.manifest(code)
            if not m:continue
            key=m.get('run_id')
            if key in done and type(m.get('training_exit_code'))==int and key not in last:
                last[key]=m['training_exit_code']
                note('owner_exit',run_id=key,exit_code=last[key])
            if m.get('status')!='training':continue
            d=directory(m)
            if not any(k['run_id']==key for k in watched.values()):
                wd=ch.add(d,FLAGS|MODIFY)
                watched[wd]=m
                try:inspect(m)
                except Exception:
                    traceback.print_exc()
                    note('no_action_at_discovery',run_id=key)
        write(OUT/'watch.json',dict(at=now(),git=g.HERE_GIT,pid=os.getpid(),grace_s=GRACE,
            monitoring={m['code']:m['run_id'] for m in watched.values() if m['run_id'] not in done},
            pending=sorted(pending),log_only=['F1','F2','U2'],trigger='inotify + pidfd',gpu_work=False))
    def inspect(m):
        key=m['run_id'];f=directory(m)/'console.log'
        if key in done or not f.exists() or not finished(tail(f)):return
        done.add(key)
        if not standalone(m):
            note('observation_only',run_id=key,execution=m.get('execution'))
            return
        token,mem=identity(m)
        fd=pidfd(token[0])
        try:
            require(identity(m)[0]==token,'pid changed')
            stamps=stable(m);initial=details(token,mem)
            pending[key]=(m,token,fd,stamps,time.monotonic(),initial)
            note('terminal_observed',run_id=key,initial=initial)
        finally:
            if key not in pending:os.close(fd)
    refresh()
    while not (STATE/'backfill310.finished').exists():
        remaining=[v[4]+GRACE-time.monotonic() for v in pending.values()]
        ready=select.select([ch.fd]+[v[2] for v in pending.values()],[],[],max(0,min(remaining)) if remaining else None)[0]
        update=False
        for wd,mask,name in (ch.take() if ch.fd in ready else ()):
            if wd<0 or (wd==root and name=='backfill310.finished') or (wd==jobs and name.endswith('.json')):update=True
            if wd in watched and name=='console.log':
                m=watched[wd]
                if m['run_id'] in done:continue
                try:inspect(m)
                except (psutil.NoSuchProcess,ProcessLookupError):note('already_exited',run_id=m['run_id'])
                except Exception:traceback.print_exc();note('observation_only',run_id=m['run_id'])
                if m['run_id'] in done:update=True
        for key,v in list(pending.items()):
            if v[2] not in ready and time.monotonic()-v[4]<GRACE:continue
            try:
                if select.select([v[2]],[],[],0)[0]:note('natural_exit_observed',run_id=key)
                else:act(v)
            except Exception:traceback.print_exc();note('no_further_action',run_id=key)
            finally:os.close(v[2]);del pending[key];update=True
        if update:refresh()
