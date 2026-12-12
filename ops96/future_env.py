"""Private, pinned dependency selection for unstarted D54 jobs and their evaluations."""
from common import *
from s1_checks import OVERLAY,environment,OLD
from s1_policy import SIX
from relay_policy import require
from functools import lru_cache
import importlib.metadata as md,shutil
FUTURE=('S1','W2','W3','W4','P2','P3','O1','X1','X2')
RESERVED=FUTURE[1:]
FUTURE=FUTURE+('P1',)
ORIGINAL_RESERVATION_KIT='14de37df72b3461e315c2d8922f81abf015c9af6'
EXTENSION=Path(__file__).resolve().parents[1]
WITH_U1=os.environ.get('NA96_U1_EXTENSION')=='1'
if WITH_U1:
    RESERVED+=('U1',)
    FUTURE+=('U1',)
SCOPE='d54-future-mjx310'
AREA=ROOT/'backfill-mjx310'
FREEZE=AREA/'dependencies.txt'
DIGEST='5cefb8c34719e9632b069933d935b56cda789c7c35d3d37aef7ea45e951c08f9'
ORIGINAL='be5be912af967238da302ca8cdd0c7f8688cbb07f7b526d697ee28a6bba22097'
RECEIPTS=PUBLIC/'parallel/mjx310-20261212'
VERSION='3.10.0'
def worker_env(code):
    require(code in FUTURE or code=='replay','unregistered code')
    env=dict(os.environ)
    require(not any(k.startswith('CUDA_MPS_') for k in env),'MPS inherited')
    env['PYTHONPATH']=os.pathsep.join(map(str,[EXTENSION/'ops96',HERE]))
    if code in FUTURE:
        env['PYTHONPATH']=str(OVERLAY)+os.pathsep+env['PYTHONPATH']
        env['JAX_COMPILATION_CACHE_DIR']=str(AREA/'bootstrap-cache'/code)
        env['NA96_EXPECTED_MJX']=VERSION
    else:
        env.pop('NA96_EXPECTED_MJX',None)
        env['JAX_COMPILATION_CACHE_DIR']=str(AREA/'bootstrap-cache'/'W1-original')
    return env
def validate_context(code,env,cwd=None):
    expected=worker_env(code)
    require(env['PYTHONPATH']==expected['PYTHONPATH'],'import order changed')
    require(shutil.which('python',path=env['PATH'])==sys.executable==str(ROOT/'py310/bin/python'),'python changed')
    require(not any(k.startswith('CUDA_MPS_') for k in env) and env['JAX_PLATFORMS']=='cuda' and env['JAX_PLATFORM_NAME']=='gpu' and env['CUDA_VISIBLE_DEVICES']=='0','unexpected backend')
    v=VERSION if code in FUTURE else '3.17.0'
    require(md.version('mujoco')==md.version('mujoco-mjx')==v,'solver mismatch')
    require(sha(STATE/'freeze.txt')==ORIGINAL,'incumbent freeze changed')
    if code in FUTURE:
        require(env.get('NA96_EXPECTED_MJX')==VERSION and sha(FREEZE)==DIGEST,'missing verified freeze')
        require(all(md.distribution(n).locate_file('')==OVERLAY for n in ('mujoco','mujoco-mjx')),'unexpected overlay')
        require(Path(env['JAX_COMPILATION_CACHE_DIR']).resolve().is_relative_to(AREA),'unqualified cache')
        if cwd is not None:
            for name in ('mujoco','mujoco.py','sitecustomize.py'):
                require(not os.path.lexists(Path(cwd)/name),'shadowed import')
def check_install(code):
    validate_context(code,os.environ)
    if code in FUTURE:
        freeze,wheels=environment()
        require(freeze==FREEZE.read_text() and hashlib.sha256(freeze.encode()).hexdigest()==DIGEST,'dependency drift')
        return wheels
def import_check(code):
    """Run only in a separate, CPU-only subprocess, without starting the training loop."""
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu','CPU check required')
    import importlib,mujoco,mujoco.mjx as mjx
    from mujoco.mjx._src import solver
    v=VERSION if code in FUTURE else '3.17.0'
    require(mujoco.__version__==md.version('mujoco-mjx')==md.version('mujoco')==v,'version mismatch')
    for mod in (mujoco,mjx,solver):
        require(Path(mod.__file__).resolve().is_relative_to(OVERLAY)==(code in FUTURE),'wrong solver origin')
    require(('libmujoco.so.'+v) in Path('/proc/self/maps').read_text(),'unexpected linked library')
    sys.path.insert(0,str(SRC))
    suffix='_franka' if code.startswith('P') else '_so101' if code[0] in 'OX' else ''
    key='W1' if code=='replay' else code
    item=read(PUBLIC/'r0/jobs.json')[key]
    trainer=importlib.import_module('train_actuator_diffsim'+suffix)
    evaluator=importlib.import_module('evaluate_actuator'+suffix)
    require(sha(trainer.__file__)==item['source_sha256'] and trainer.mujoco.__version__==v,'source changed')
    print(json.dumps(dict(code=code,job=item['job'],mujoco=v,mjx=v,solver_sha256=sha(solver.__file__),
        trainer_sha256=sha(trainer.__file__),evaluator_sha256=sha(evaluator.__file__),config_sha256=item['config_sha256'],
        dataset_sha256=item['dataset_sha256'],parent=item['parent'],environment_sha256=DIGEST if key!='W1' else ORIGINAL,
        cache='isolated',check='CPU imports and mapped library only',gpu_tested=False)))
def verify_routes():
    require(set(FUTURE)==((set(JOBS)-set(SIX))|{'P1'}|({'U1'} if WITH_U1 else set())) and sha(STATE/'freeze.txt')==ORIGINAL,'inventory')
    pinned=ROOT/'s1-investigation/retry-01/freeze.txt'
    require(sha(pinned)==DIGEST,'previous S1 check')
    AREA.mkdir(parents=True,exist_ok=True)
    if not FREEZE.exists():shutil.copyfile(pinned,FREEZE)
    require(sha(FREEZE)==DIGEST,'wrong 3.10 freeze')
    routes=[]
    for key in (*FUTURE,'replay'):
        env=worker_env(key)
        env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_PLATFORM_NAME='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'imports',key]
        p=sp.run(cmd,env=env,cwd=SRC,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
        if p.returncode:raise RuntimeError(p.stdout[-2000:])
        routes.append(json.loads(p.stdout.splitlines()[-1]))
    return routes
@lru_cache(None)
def revision():return git(KIT,'rev-parse','HEAD')
def reservation(c):
    require(c in RESERVED,'wrong reservation code')
    item=read(PUBLIC/'r0/jobs.json')[c]
    return dict(status='pending',owner=SCOPE,code=c,job=item['job'],git=revision(),run_id=None,
                training_verified=False,training_exit_code=None,evaluation_exit_code=None,checkpoint_sha256=None,
                config_sha256=item['config_sha256'],dataset_sha256=item['dataset_sha256'],parent=item['parent'],
                upstream_commit=REV,environment_sha256=DIGEST,mujoco=VERSION,mjx=VERSION)
def is_pending(c,m):
    if m.get('owner')==SCOPE or m.get('status')=='pending':
        expected=reservation(c)
        if m.get('git')==ORIGINAL_RESERVATION_KIT and m['git']!=revision():
            receipt=read(RECEIPTS/'handoff.json')
            require(receipt['git']==ORIGINAL_RESERVATION_KIT and sha(STATE/'jobs'/(c+'.json'))==receipt['pending_reservations'][c],'changed predecessor reservation')
            expected['git']=ORIGINAL_RESERVATION_KIT
        require(c in RESERVED and m==expected,'unexpected pending record')
        return True
    return False
def require_pending(c):
    p=STATE/'jobs'/(c+'.json')
    require(p.is_file() and not p.is_symlink() and is_pending(c,read(p)),'no verified reservation')
def reserve_all():
    """Hold only pending names. The first real manifest atomically replaces each hold."""
    require(not WITH_U1,'existing reservations must be inherited')
    require(read(STATE/'jobs/S1.json')['run_id']==OLD,'S1 changed')
    for c in RESERVED:
        f=STATE/'jobs'/(c+'.json')
        require(not f.exists() and not list((ROOT/'runs').glob(c+'-*')) and not (PUBLIC/'r2'/c/'manifest.json').exists(),'already assigned')
    for c in RESERVED:
        f=STATE/'jobs'/(c+'.json')
        tmp=AREA/('pending-'+c+'.json')
        write(tmp,reservation(c))
        # Same filesystem, atomic create-if-absent. No live state is unlinked.
        os.link(tmp,f)
        require_pending(c)
def ownership():
    for c in RESERVED:
        f=STATE/'jobs'/(c+'.json')
        require(f.is_file() and not f.is_symlink(),'missing reservation')
        m=read(f)
        if c=='U1' and m.get('run_id')==SIX['U1']:
            require(m.get('status')=='failed' and m.get('training_exit_code')==134 and sha(f)=='27671e9c42c1ec89389ec232e4f73806e255ac5f1e44e4eac21c5cc1f353e345','unexpected old U1')
            continue
        require(is_pending(c,m) or (m.get('run_id') and m.get('git')==revision() and m.get('code')==c
                and m.get('environment_sha256')==DIGEST and m.get('mujoco')==m.get('mjx')==VERSION),'unverified job owner')
if __name__=='__main__':
    assert sys.argv[1]=='imports' and len(sys.argv)==3
    import_check(sys.argv[2])
