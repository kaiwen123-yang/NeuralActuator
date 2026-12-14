"""Project-local, path-specific JAX cache delivery to future *diagnostics* only.
The original scheduler remains the only launcher. Never replace any entry. Fail closed on mismatch.
"""
from common import *
import fcntl,stat,shutil,tempfile,traceback,psutil,time,re,math
from cpu_cache import safe
from signals96 import Changes,CLOSE,MOVED
from accel_native import cache_file
from accel_driver import BASE,OUT
from future_env import AREA,FREEZE,OVERLAY,DIGEST,require_pending
from w1_parent import released,BEST,CERT
from fill_runtime import REVISION
from fill_policy import FRACTIONS
from measure import check_free
CREATE=0x100
ACCESS=1
CASES={'W2':'W2-b1','O1':'O1-b1','X1':'X1-b1'}
ISSUERS={'W2':(340246,'6a199fed86d0ba338cf88ebc713a0425b9dc59a5'),
         'O1':(165546,'2e96da14a0a13b341d3335f09a8da46c28c55907'),
         'X1':(165546,'2e96da14a0a13b341d3335f09a8da46c28c55907')}
def regular(p):
    st=p.lstat()
    assert p.resolve()==p and stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid()
    assert st.st_nlink==1 and not st.st_mode&0o022 and 0<st.st_size<128*2**20
    return st

def compute_identity():
    hw=check_free()
    return json.loads(json.dumps({k:hw[k] for k in ('gpu','driver','total_mib','compute_capability','cpu_max')}))

def compare(code):
    assert code in CASES and sha(FREEZE)==DIGEST
    work=BASE/CASES[code];safe(BASE);safe(work)
    items=read(PUBLIC/'r0/jobs.json');item=items[code]
    assert sha(PUBLIC/'r0/jobs.json')==read(STATE/'gate.json')['jobs']
    assert sha(SRC/('configs/'+item['job']+'.yaml'))==item['config_sha256']
    assert sha(SRC/item['settings']['mjcf_path'])==item['dynamics_sha256']
    assert sha(SRC/('train_actuator_diffsim'+('' if code=='W2' else '_so101')+'.py'))==item['source_sha256']
    assert git(SRC,'rev-parse','HEAD')==REV
    if code=='W2':assert released('W2',items)['checkpoint_sha256']==BEST
    else:assert not item['parent'] and not item['settings'].get('resume_from')
    details=[]
    for stage in ('build','recheck'):
        status=read(work/(stage+'-exit.json'));result=read(work/stage/'result.json')
        assert result['records'] and status['exit_code']==0 and status['peers_changed'] is False
        assert status['code']==result['code']==code and status['stage']==stage and status['tool']==sha(BASE/'accel_compile.py')
        assert status['free_min_mib']>=12000 and 0<status['peak_mib']<2300 and status['gpu_updates']==0
        assert result['source']==REV and result['training_updates']==0 and result['solver']=='3.10.0'
        assert result['verified_reloads']==(stage=='recheck')
        assert result['trainer_sha256']==item['source_sha256'] and result['parent_sha256']==(BEST if code=='W2' else None)
        assert result['config_sha256']==item['config_sha256'] and result['dataset_sha256']==item['dataset_sha256']
        assert [v['window'] for v in result['records']]==[128,256,320]
        assert all(v['batch']==16 and v['hit']==(stage=='recheck') for v in result['records'])
        assert not any(t in (work/(stage+'.log')).read_text(errors='replace') for t in ("Can't reduce memory use below",'out of memory','RESOURCE_EXHAUSTED','Error reading persistent'))
        details.append(dict(resources=status,**result))
    safe(work/'cache');safe(work/'shadow');safe(work/'inputs')
    for first,nextrow in zip(details[0]['records'],details[1]['records'],strict=True):
        assert all(first[k]==nextrow[k] for k in ('window','batch','temp_bytes','sha256','bytes'))
        assert first['temp_bytes']>0 and first['compile_or_load_s']>nextrow['compile_or_load_s']
        src=work/'cache'/first['cache_file'];alt=work/'shadow'/nextrow['cache_file']
        regular(src);regular(alt)
        assert src.name!=alt.name and sha(src)==sha(alt)==first['sha256']
        root=work/'inputs'/src.name.removesuffix('-cache');safe(root)
        for n in ('prefix','suffix','options','input.json'):regular(root/n)
        assert cache_file(root,src.parent)==src.name and cache_file(root,alt.parent)==alt.name
    elapsed=lambda r:sum(v['compile_or_load_s'] for v in r['records'])
    return dict(build=details[0],reload=details[1],architecture=compute_identity(),cpu_bridge_sha256=sha(BASE/'accel_native.py'),
          driver_sha256=sha(BASE/'accel_driver.py'),freeze_sha256=DIGEST,compile_sum_s=round(elapsed(details[0]),4),
          reload_sum_s=round(elapsed(details[1]),4),delta_s=round(elapsed(details[0])-elapsed(details[1]),4),
          qualification_credit=False,diagnostic_only=True)

def mapping(code,path,proof):
    out=[]
    work=BASE/CASES[code]
    assert proof==read(OUT/(code+'-cache.json'))
    for row in proof['build']['records']:
        src=work/'cache'/row['cache_file']
        regular(src)
        assert sha(src)==row['sha256']
        root=work/'inputs'/src.name.removesuffix('-cache')
        dest=path/cache_file(root,path)
        assert dest.parent==path and dest.resolve()==dest and re.fullmatch('jit_train_step-[0-9a-f]{64}-cache',dest.name)
        out.append((src,dest,row))
    assert len({dest.name for _,dest,_ in out})==3
    return out

def copy_absent(src,dest,h):
    st=regular(src);safe(dest.parent)
    if os.path.lexists(dest):return False
    with os.fdopen(os.open(src,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
        assert os.path.samestat(os.fstat(f.fileno()),st)
        with tempfile.NamedTemporaryFile(dir=dest.parent,prefix='.native-compile-') as shadow:
            shutil.copyfileobj(f,shadow);shadow.flush();os.fsync(shadow.fileno())
            assert sha(Path(shadow.name))==sha(src)==h and st.st_size==shadow.tell()
            try:os.link(shadow.name,dest)
            except FileExistsError:return False
    return True

def certify(code):
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    proof=compare(code)
    receipt=OUT/(code+'-cache.json')
    if receipt.exists():assert read(receipt)==proof
    else:write(receipt,proof)
    # Independent CPU replay in a third cache namespace. Test collisions on scratch only.
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        d=Path(tmp)
        pairs=mapping(code,d,proof)
        for src,dst,v in pairs:
            assert copy_absent(src,dst,v['sha256'])
            assert sha(dst)==v['sha256'] and src.stat().st_ino!=dst.stat().st_ino
            assert not copy_absent(src,dst,v['sha256'])
        try:copy_absent(pairs[0][0],d/'bad','0'*64)
        except AssertionError:pass
        else:raise ValueError('hash rejection')
        assert not (d/'bad').exists()
    seal=dict(at=now(),code=code,sha256=sha(receipt),namespace_reload_verified=True,atomic_collision_checked=True,
        corrupt_copy_rejected=True,programs=3)
    write(OUT/(code+'-seal.json'),seal)
    print(now(),code,'verified private build and reload',proof['delta_s'],flush=True)

def route(code,key,proof):
    assert re.fullmatch(code+'-[a-f0-9]{12}',key)
    d=AREA/'probes'/key;shape=d/'shape';safe(d);safe(shape)
    t=read(AREA/'tickets'/(key+'.json'))
    pid,revision=ISSUERS[code]
    assert (t['parent_pid'],t['controller_commit'])==(pid,revision) and psutil.pid_exists(pid)
    assert t['git']==REVISION and t['key']==key and t['action']==code and t['fraction']==FRACTIONS[code]
    assert not any((AREA/'events'/(key+tag)).exists() for tag in ('.allocated','.exit'))
    assert not (shape/'exit.json').exists() and not (shape/'passed.json').exists()
    launch=read(shape/'launch.json');e=launch['env']
    assert launch['mode']=='diagnostic' and launch['cwd']==str(shape) and launch['git']==REVISION
    assert launch['cmd'][:2]==[str(ROOT/'py310/bin/python'),'-B'] and launch['cmd'][-1]==code
    ext=ROOT/'kits'/('fill-'+revision[:12])
    expected=(ext if code=='W2' else KIT)/'ops96/slot_probe.py'
    assert Path(launch['cmd'][2])==expected and git(ext,'rev-parse','HEAD')==revision
    assert not git(ext,'status','--porcelain') and not git(KIT,'status','--porcelain')
    assert e['CUDA_VISIBLE_DEVICES']=='0' and e['JAX_PLATFORMS']=='cuda' and e['JAX_PLATFORM_NAME']=='gpu'
    assert e['NA96_EXPECTED_MJX']=='3.10.0' and e['PYTHONPATH'].split(':')[0]==str(OVERLAY)
    assert e.get('XLA_PYTHON_CLIENT_PREALLOCATE')=='true' and e['XLA_CLIENT_MEM_FRACTION']==str(FRACTIONS[code])
    assert not any(k.startswith('CUDA_MPS_') for k in e) and not e.get('XLA_FLAGS')
    assert proof['architecture']==compute_identity() and all(launch['resource'][k]==v for k,v in proof['architecture'].items())
    assert proof['freeze_sha256']==sha(FREEZE) and proof['build']['config_sha256']==sha(shape/'configs'/(JOBS[code][0]+'.yaml'))
    if code=='W2':
        assert t['certificate']==sha(CERT) and t['parent_sha256']==BEST
        assert sha(shape/'outputs/weight_all_params_best_test.pkl')==BEST
    else:assert not list((shape/'outputs').glob('*.pkl'))
    assert e['JAX_COMPILATION_CACHE_DIR']==str(d/'cache')
    require_pending(code)
    return d/'cache'

def listen():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    lock=(BASE/'activate-cache.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ch=Changes();watches={};processed={};access={};ready={};seen={}
    def add(d,flags=MOVED|CREATE|CLOSE):
        if d.is_dir() and d not in watches:watches[d]=ch.add(d,flags)
    add(AREA/'tickets');add(AREA/'probes');add(AREA/'events');add(STATE/'jobs');add(STATE)
    add(OUT,MOVED)
    def note(mode):
        record=dict(at=now(),pid=os.getpid(),script_sha256=sha(__file__),gpu_work=False,mode=mode,available=sorted(ready),
              trigger='inotify',attempts=processed,read_after_copy={k:sorted(v) for k,v in seen.items()})
        if previous[0]!=hashobj(dict(record,at=None)):
            previous[0]=hashobj(dict(record,at=None))
            write(OUT/'delivery.json',record)
            print(now(),mode,sorted(ready),list(processed),flush=True)
    previous=[None]
    while not (STATE/'backfill310.finished').exists():
        for c in CASES:
            seal=OUT/(c+'-seal.json')
            if c not in ready and seal.is_file():
                cert=read(seal)
                assert cert['code']==c and cert['sha256']==sha(OUT/(c+'-cache.json')) and cert['programs']==3
                assert cert['atomic_collision_checked'] and cert['namespace_reload_verified'] and cert['corrupt_copy_rejected']
                proof=compare(c)
                assert proof==read(OUT/(c+'-cache.json'))
                ready[c]=proof
        for c,proof in ready.items():
            for t in (AREA/'tickets').glob(c+'-*.json'):
                key=t.stem
                if key in processed or (AREA/'events'/(key+'.exit')).exists() or (AREA/'events'/(key+'.allocated')).exists():continue
                d=AREA/'probes'/key;add(d);add(d/'shape')
                if not (d/'shape/launch.json').exists():continue
                try:
                    path=route(c,key,proof)
                    path.mkdir(mode=0o700,exist_ok=True);safe(path)
                    entries=mapping(c,path,proof)
                    if (d/'shape/phase').exists():raise RuntimeError('qualification already at first shape')
                    made=[]
                    for src,dst,v in entries:
                        if copy_absent(src,dst,v['sha256']):made.append(dst.name)
                    processed[key]=dict(state='supplied',code=c,at=now(),entries=made,training_credit=False)
                    wd=ch.add(path,ACCESS);access[wd]=(key,set(made));seen[key]=set()
                except Exception as exc:
                    processed[key]=dict(state='unmodified owner continues',code=c,at=now(),error=type(exc).__name__)
                    traceback.print_exc()
        note('watching')
        if all(read(STATE/'jobs'/(c+'.json'))['status'] not in ('pending','preparing') for c in CASES):break
        while True:
            batch=list(ch.take())
            if any(wd<0 for wd,_,_ in batch):raise RuntimeError('lost file event')
            change=False
            for wd,mask,name in batch:
                if wd in access:
                    key,keys=access[wd]
                    if name in keys and name not in seen[key]:
                        seen[key].add(name);change=True
                elif name!='delivery.json' and not name.startswith('.'):change=True
            if change:break
    note('ended')

if __name__=='__main__':
    if sys.argv[1:]==['listen']:listen()
    elif len(sys.argv)==3 and sys.argv[1]=='certify':certify(sys.argv[2])
    else:raise SystemExit(2)
