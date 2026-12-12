"""Populate only unused evaluation keys on four qualified private 3.10 child probes."""
from cpu_shared import *
from relay_policy import check_parent
import re,stat,tempfile,shutil,traceback,time

PAIRS={'P2':'P1','P3':'P2','W3':'W2','X2':'X1'}
KEY=re.compile(r'jit_(?:eval_single_task|validate_step)-[0-9a-f]{64}-cache')
ACCESS=0x1

def safe(path):
    st=path.lstat()
    require(path.resolve()==path and stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid()
            and not (st.st_mode&0o022),'private cache directory required')

def copy_keys(src,dst):
    """Keep exact IDs. Child copies have distinct inodes. Never replace an existing file."""
    safe(src);safe(dst)
    require(src!=dst,'same directory')
    prepared=[]
    for f in sorted(src.iterdir()):
        if not KEY.fullmatch(f.name):continue
        st=f.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1
                and not (st.st_mode&0o022) and 0<st.st_size<128*2**20,'untrusted source file')
        target=dst/f.name
        if os.path.lexists(target):continue
        with os.fdopen(os.open(f,os.O_RDONLY|os.O_NOFOLLOW),'rb') as a:
            require(same_file_state(os.fstat(a.fileno()),st),'source changed')
            with tempfile.NamedTemporaryFile(dir=dst,prefix='.preparing-') as b:
                shutil.copyfileobj(a,b,1024*1024);b.flush()
                digest=sha(Path(b.name))
                require(digest==sha(f) and same_file_state(f.lstat(),st) and b.tell()==st.st_size,'unstable bytes')
                try:os.link(b.name,target)
                except FileExistsError:continue
                prepared.append(dict(key=f.name,bytes=st.st_size,sha256=digest))
    return prepared

def match(items,c):
    p=PAIRS[c];a,b=items[p],items[c]
    require(b['parent']==p and b['settings']['resume_from']=='outputs/'+a['job']+'_params_best_test.pkl','resume')
    require(a['upstream_commit']==REV and all(a[k]==b[k] for k in (
        'source_sha256','dynamics_sha256','dataset_sha256','train','val','test','upstream_commit')),'task mismatch')
    return p

def pair_env(old,new):
    for doc in (old,new):
        e=doc['env']
        require(doc['git']==BASE and e.get('NA96_EXPECTED_MJX')=='3.10.0' and
                e.get('JAX_PLATFORMS')=='cuda' and e.get('JAX_PLATFORM_NAME')=='gpu' and
                e.get('CUDA_VISIBLE_DEVICES')=='0' and not any(k.startswith('CUDA_MPS') for k in e),'route')
        require(e['PYTHONPATH'].split(':')[0]==str(ROOT/'s1-investigation/versions/paper310'),'overlay')
    for k in ('gpu','driver','total_mib','compute_capability'):
        require(old['resource'][k]==new['resource'][k],'gpu drift')
    for k in set(old['env'])|set(new['env']):
        if k not in ('PYTHONPATH','JAX_COMPILATION_CACHE_DIR'):
            require(old['env'].get(k)==new['env'].get(k),'execution context drift')
    require(old['mode']=='training' and new['mode']=='diagnostic','phase')

def verify(key,child):
    items=read(PUBLIC/'r0/jobs.json')
    require(sha(PUBLIC/'r0/jobs.json')==read(STATE/'gate.json')['jobs'],'original tasks')
    parent=match(items,child)
    require(re.fullmatch(child+'-[a-f0-9]{12}',key),'ticket ID')
    t=read(AREA/'tickets'/(key+'.json'))
    require(t['key']==key and t['action']==child and t['git']==BASE and t['controller_commit']==SUP,'ticket')
    m=read(STATE/'jobs'/(parent+'.json'))
    require(m['status']=='complete' and m['git']==BASE and m['mujoco']==m['mjx']=='3.10.0'
            and m['environment_sha256']==sha(AREA/'dependencies.txt')==FREEZE,'parent not final')
    check_parent(ROOT,PUBLIC,items,child,m,PAIRS)
    require(sha(ROOT/'runs'/m['run_id']/'dependencies.txt')==FREEZE,'parent solver')
    previous=m['admission']
    require(re.fullmatch(parent+'-[a-f0-9]{12}',previous),'parent ticket')
    q=read(AREA/'tickets'/(previous+'.json'))
    require(q['git']==BASE and q['action']==parent and q['key']==previous,'wrong prior ticket')
    src=AREA/'probes'/previous/'cache'
    d=AREA/'probes'/key
    safe(src);safe(d);safe(d/'shape')
    a=read(ROOT/'runs'/m['run_id']/'launch.json')
    b=read(d/'shape/launch.json')
    pair_env(a,b)
    dst=d/'cache'
    require(a['env']['JAX_COMPILATION_CACHE_DIR']==str(src) and b['env']['JAX_COMPILATION_CACHE_DIR']==str(dst),'cache route')
    require(b['cwd']==str(d/'shape') and Path(b['cmd'][-2]).name=='slot_probe.py' and b['cmd'][-1]==child,'probe route')
    require(sha(d/'shape'/items[child]['settings']['resume_from'])==m['checkpoint_sha256'],'probe parent')
    require(sha(d/'shape/configs'/(items[child]['job']+'.yaml'))==items[child]['config_sha256'],'child config')
    require(read(STATE/'jobs'/(child+'.json'))['status']=='pending' and not (d/'shape/exit.json').exists()
            and not any((AREA/'events'/(key+s)).exists() for s in ('.allocated','.exit')),'no longer qualifying')
    return src,dst,m['checkpoint_sha256']

def observe(tool):
    ch=Changes();watched=set();routed={};results={};reads={}
    def add(p,flags):
        if p.is_dir() and p not in watched:
            watched.add(p);return ch.add(p,flags)
    add(AREA/'tickets',MOVED|CLOSE)
    add(AREA/'probes',CREATE|MOVED)
    add(STATE,MOVED)
    def record():
        write(OUT/'cache.json',dict(at=now(),pid=os.getpid(),git=tool,mode='ended' if END.exists() else 'watching',
          gpu_work=False,only=PAIRS,prepared=results,read_after_copy={k:sorted(v) for k,v in reads.items()}))
    record()
    while not END.exists():
        for f in sorted((AREA/'tickets').glob('*.json')):
            key=f.stem;c=key.split('-')[0]
            if c not in PAIRS or key in results:continue
            d=AREA/'probes'/key
            add(d,CREATE|MOVED);add(d/'shape',MOVED|CLOSE)
            if not (d/'shape/launch.json').is_file():continue
            try:
                src,dst,parent_digest=verify(key,c)
                dst.mkdir(mode=0o700,exist_ok=True)
                safe(dst)
                wd=add(dst,ACCESS)
                entries=copy_keys(src,dst)
                results[key]=dict(at=now(),child=c,parent=PAIRS[c],parent_sha256=parent_digest,
                                   state='prepared' if entries else 'no_new_keys',files=entries)
                routed[wd]=(key,{x['key'] for x in entries})
                reads[key]=set()
                print(now(),key,'prepared',len(entries),flush=True)
            except Exception as e:
                results[key]=dict(at=now(),child=c,state='skipped',reason=type(e).__name__)
                traceback.print_exc()
            record()
        if END.exists():break
        for wd,mask,name in events(ch):
            if wd in routed and mask&ACCESS:
                key,allowed=routed[wd]
                if name in allowed and name not in reads[key]:
                    reads[key].add(name);record()
    record()

def isolated_check(tool):
    items=read(PUBLIC/'r0/jobs.json')
    for c in PAIRS:match(items,c)
    m=read(STATE/'jobs/P1.json')
    require(m['git']==BASE and m['environment_sha256']==FREEZE and m['admission']=='P1-590b557e8c6d','P1 source')
    p=AREA/'probes'/m['admission']
    a=read(ROOT/'runs'/m['run_id']/'launch.json')
    b=read(p/'shape/launch.json')
    pair_env(a,b)
    require(a['env']['JAX_COMPILATION_CACHE_DIR']==str(p/'cache'),'cache location')
    for k in ('driver','gpu'):
        changed=json.loads(json.dumps(b));changed['resource'][k]='mismatch'
        try:pair_env(a,changed)
        except ValueError:pass
        else:raise AssertionError('accepted wrong device')
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
        d=Path(folder)
        files=copy_keys(p/'cache',d)
        require(files and not copy_keys(p/'cache',d),'overwrite')
        for x in files:
            src=p/'cache'/x['key'];dst=d/x['key']
            require(sha(src)==sha(dst)==x['sha256'] and not os.path.samefile(src,dst),'integrity')
        require(not any('train_step' in x['key'] for x in files),'unexpected training artifact')
        bad=d/'unsafe';bad.mkdir(mode=0o700)
        (bad/files[0]['key']).symlink_to(d/files[0]['key'])
        try:copy_keys(bad,d)
        except ValueError:pass
        else:raise AssertionError('symlink accepted')
        try:verify('P2-000000000000','P2')
        except (ValueError,FileNotFoundError):pass
        else:raise AssertionError('unallocated ticket')
    r=dict(at=now(),git=tool,scope='CPU private scratch only',pairs=PAIRS,p1_snapshot=files,
           no_replace=True,distinct_inodes=True,device_drift_rejected=True,symlink_rejected=True,
           no_ticket_rejected=True,training_cache_excluded=True)
    write(OUT/'cache-check.json',r)
    print(now(),'cache check',len(files),sum(x['bytes'] for x in files),flush=True)

if __name__=='__main__':
    tool=setup()
    with exclusive('cache'):
        if sys.argv[1:]==['check']:isolated_check(tool)
        elif sys.argv[1:]==['listen']:
            require(read(OUT/'cache-check.json')['git']==tool,'missing isolated check')
            require(not (OUT/'cache.json').exists(),'existing cache operator record')
            observe(tool)
        else:raise SystemExit(2)
