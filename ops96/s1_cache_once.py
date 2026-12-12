"""D54: promote exact same-ticket, verified S1 JAX cache entries once, without launching a job."""
from common import *
from s1_policy import check_updates
from signals96 import Changes,MOVED,CLOSE
import re,fcntl,stat,tempfile
AREA=ROOT/'backfill-mjx310'
PUB=PUBLIC/'parallel/s1-20261212'
STATUS=PUB/'restart.json'
BASE='889d6cda102bd1a5a8952eaeb1767e9be5e3ce0f'
CONTROL='2e96da14a0a13b341d3335f09a8da46c28c55907'
OLD='S1-force_sensor-bn1cm4f2'
def require(condition,reason):
    if not condition:raise ValueError(reason)
def safe_dir(p):
    return p.is_dir() and p.resolve()==p and p.stat().st_uid==os.getuid() and not (p.stat().st_mode&0o022)
def publish(src,dst):
    """Atomic no-clobber copy. No symlinks, no serialized model or dataset files."""
    require(src.parent==dst.parent and src.name=='diag-cache' and dst.name=='cache','wrong pair')
    require(safe_dir(src.parent) and safe_dir(src) and safe_dir(dst),'untrusted cache')
    saved=[]
    for f in sorted(src.iterdir()):
        if not re.fullmatch(r'jit_(?:train_step|validate_step)-[0-9a-f]{64}-cache',f.name):continue
        info=f.lstat()
        require(stat.S_ISREG(info.st_mode) and not info.st_mode&0o022 and info.st_uid==os.getuid() and 0<info.st_size<128*2**20,'unsafe cache entry')
        target=dst/f.name
        if os.path.lexists(target):continue
        with os.fdopen(os.open(f,os.O_RDONLY|os.O_NOFOLLOW),'rb') as source:
            require(os.fstat(source.fileno())==info,'entry changed')
            data=source.read()
        digest=hashlib.sha256(data).hexdigest()
        require(len(data)==info.st_size and digest==sha(f),'unstable cache entry')
        # JAX sees only a fully written file; existing entries are never replaced.
        with tempfile.NamedTemporaryFile(dir=dst,prefix='.verified-') as tmp:
            tmp.write(data);tmp.flush()
            require(sha(tmp.name)==digest,'copy mismatch')
            try:os.link(tmp.name,target)
            except FileExistsError:continue
        saved.append(dict(name=f.name,sha256=digest,bytes=len(data)))
    return saved
def qualify(m):
    key=m.get('key','')
    require(m.get('stage')=='gpu_passed' and re.fullmatch('S1-[a-f0-9]{12}',key),'wrong stage or ticket')
    require(m['commit']==BASE and m['old_run_id']==OLD and m['accepted']==6,'wrong execution base')
    ticket=read(AREA/'tickets'/(key+'.json'))
    require(ticket['key']==key and ticket['action']=='S1' and ticket['git']==BASE and ticket['controller_commit']==CONTROL,'wrong dispatcher')
    p=AREA/'probes'/key
    require(safe_dir(p) and p.parent.resolve()==AREA/'probes','invalid private directory')
    rc=read(p/'shape/exit.json')
    require(rc==read(PUB/'gpu-resources.json') and rc['exit_code']==0 and rc['solver_library']=='libmujoco.so.3.10.0','failed GPU preflight')
    updates=read(p/'shape/passed.json')['updates'];check_updates(updates)
    require(updates==read(PUB/'gpu-updates.json') and not (p/'shape/sampler-errors.log').exists(),'diagnostic evidence')
    for sub,kind,name in [('shape','diagnostic','diag-cache'),('official','release','cache')]:
        launch=read(p/sub/'launch.json')
        env=launch['env']
        require(launch['git']==BASE and launch['mode']==kind and launch['cwd']==str(p/'shape'),'launch mismatch')
        require(Path(env['JAX_COMPILATION_CACHE_DIR'])==p/name and env['JAX_PLATFORMS']=='cuda' and env['NA96_EXPECTED_MJX']=='3.10.0','solver or cache mismatch')
        require(float(env['XLA_CLIENT_MEM_FRACTION'])==ticket['fraction']==m['fraction'],'different GPU pool')
        require(env['PYTHONPATH'].split(':')[0]==str(ROOT/'s1-investigation/versions/paper310'),'wrong private version')
    require(read(p/'official/exit.json')['exit_code']==0,'release check')
    require(sha(AREA/'dependencies.txt')==read(PUB/'environment.json')['environment_sha256'],'dependencies changed')
    require(read(STATE/'jobs/S1.json')['run_id']==OLD and {x.name for x in (ROOT/'runs').glob('S1-force_sensor-*')}=={OLD},'S1 already started')
    return p
def status(phase,**kv):
    info=dict(at=now(),phase=phase,pid=os.getpid(),trigger='inotify',gpu_work=False,**kv)
    print(info,flush=True);write(PUBLIC/'parallel/throughput-20261212/cache.json',info)
def run():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    require(read(PUBLIC/'parallel/u1-retry-20261212/handoff.json')['controller_commit']==CONTROL,'wrong controller')
    with (STATE/'s1-cache-copy.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        changes=Changes();changes.add(PUB,CLOSE|MOVED);changes.add(STATE/'jobs',CLOSE|MOVED);changes.add(STATE,CLOSE|MOVED)
        require(read(STATE/'jobs/S1.json')['run_id']==OLD and read(STATUS)['stage']=='waiting_for_capacity','unexpected S1 stage')
        status('armed',source_sha256=sha(Path(__file__)),execution_base=BASE,controller_commit=CONTROL)
        while True:
            m=read(STATUS)
            if (STATE/'backfill310.finished').exists() or read(STATE/'jobs/S1.json')['run_id']!=OLD or m['stage'] in ('error','worker_exited','preflight_error','training','evaluating'):
                status('closed_without_copy',reason=m['stage']);return
            if m['stage']=='gpu_passed':
                try:
                    p=qualify(m)
                    files=publish(p/'diag-cache',p/'cache')
                    status('copied' if files else 'no_new_entries',key=p.name,files=files)
                except Exception as ex:
                    status('skipped',reason=type(ex).__name__)
                    raise
                return
            list(changes.take())
if __name__=='__main__':run()
