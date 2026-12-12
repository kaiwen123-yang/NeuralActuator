"""Process complete optimizer-test snapshots and finished rollouts off the GPU path."""
from cpu_shared import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing,tempfile,traceback,time,statistics,shutil
import cpu_stages,cpu_final_compare,cpu_curves

ACTIVE={'training','evaluating','complete'}
INITIAL={'W1','F1','F2','P1','U1','U2'}
REPLAY=PUBLIC/'parallel/backfill-20261212'
N=6

def summary_path(name):
    return OUT/name/'summary.json'

def file_map(d):
    return {p.name:sha(p) for p in sorted([*d.glob('*.tsv'),*d.glob('*.png')])}

def ready_stage(c):
    f=STATE/'jobs'/(c+'.json');p=PUBLIC/'r2'/c
    if not f.is_file() or not (p/'progress.json').is_file() or not (p/'manifest.json').is_file():return
    m=read(f)
    if m.get('status') not in ACTIVE or not m.get('run_id'):return
    run=m['run_id']
    require(Path(run).name==run and run.startswith(c+'-'+JOBS[c][0]+'-'),'unrecognized run')
    if read(p/'manifest.json').get('run_id')!=run:return
    info=read(p/'progress.json')
    if info['at']<m['training_started'] or not info.get('test_count'):return
    path=ROOT/'runs'/run/'test_detail.tsv'
    if not path.exists() or path.resolve()!=path:return
    return m,info,path

def tasks(force=False):
    pending=[]
    for c in JOBS:
        ready=ready_stage(c)
        if ready:
            m,info,path=ready
            name='training/'+c
            fingerprint=[m['run_id'],info['test_count'],info['last_test_epoch'],sha(path)]
            if force or stale(name,fingerprint):pending.append((name,c,'trace',path,m,fingerprint))
        if c in ('W1','S1'):
            src=PUBLIC/'r1'/JOBS[c][0]
            name='release/'+c
            fingerprint=[sha(src/'result.json'),sha(src/'tasks.tsv')]
            if force or stale(name,fingerprint):pending.append((name,c,'release',src,None,fingerprint))
        if force:continue
        for tag in ('raw','ema'):
            directory=PUBLIC/'r2'/c/tag
            sources=[('final/'+c+'/'+tag,directory)]
            if c=='W1' and (REPLAY/'W1-replay.json').exists():
                sources.append(('replay/W1/'+tag,REPLAY/'W1'/tag))
            for name,src in sources:
                if not (src/'result.json').exists():continue
                if name.startswith('replay/'):
                    require(sha(src/'result.json')==read(REPLAY/'W1-replay.json')[tag],'replay receipt')
                fingerprint=[sha(src/'result.json'),sha(src/'tasks.tsv')]
                # Comparisons can gain a reference after their first publication.
                peer='F1' if c=='W4' else PARENTS.get(c)
                if peer:
                    for p in (PUBLIC/'r2'/peer/tag/'result.json',REPLAY/'W1-replay.json' if peer=='W1' else None):
                        fingerprint.append(sha(p) if p and p.is_file() else None)
                if stale(name,fingerprint):pending.append((name,c,tag,src,None,fingerprint))
    return pending

def stale(name,identity):
    file=summary_path(name)
    return not file.exists() or read(file)['input']!=identity or read(file)['git']!=REVISION

def freeze(job,where):
    name,c,mode,path,m,key=job
    if mode!='trace':return job
    # history.snapshot writes test_detail before atomically replacing progress.
    # Check the copy, row count and final epoch before allowing publication.
    dest=where/(c+'.tsv')
    before=path.stat()
    shutil.copyfile(path,dest)
    require(dest.stat().st_size==before.st_size and sha(dest)==sha(path) and same_file_state(before,path.stat()),'test snapshot changed')
    require(read(STATE/'jobs'/(c+'.json'))['run_id']==m['run_id'],'run changed')
    return name,c,mode,dest,m,key

def make(job,out):
    name,c,mode,source,m,key=job
    d=out/name
    d.mkdir(parents=True,exist_ok=False)
    if mode=='trace':
        result=cpu_stages.build(c,m,source,d)
        require([result['run_id'],result['tests'],result['last_epoch'],result['snapshot_sha256']]==key,'mismatched progress')
        if result['latest_pairs']>0 and not result['unparsed_task_tags']:
            meta,image=cpu_curves.draw((c,result,source.read_bytes(),tsv(d/'latest_tasks.tsv')))
            (d/'joints.png').write_bytes(image)
            result['figure']=meta
    else:
        result=cpu_final_compare.build(c,mode,source,d)
        require([result['result_sha256'],result['tasks_sha256']]==key[:2],'result changed')
        if mode=='release':
            deltas={(r['task'],r['window'],r['metric']):float(r['delta']) for r in tsv(d/'comparison.tsv')}
            known=tsv(source/'dev2_delta.tsv')
            require(known and all(deltas[r['task'],r['window'],r['metric']]==float(r['delta']) for r in known),'R1 reference drift')
            result['existing_deltas_verified']=len(known)
    return dict(name=name,input=key,result=result,tables=file_map(d),worker_pid=os.getpid())

def publish(tmp,record,tool):
    name=record['name']
    dest=OUT/name;dest.mkdir(parents=True,exist_ok=True)
    fresh=tmp/name
    require(file_map(fresh)==record['tables'],'staging changed')
    for f in record['tables']:
        (fresh/f).replace(dest/f)
    write(summary_path(name),dict(at=now(),git=tool,**record))

def pool():
    return ProcessPoolExecutor(max_workers=N,mp_context=multiprocessing.get_context('fork'))

def usage():
    return {k:int(v) for k,v in (r.split() for r in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())}

def benchmark(tool):
    # Compare identical snapshots. All temporary tables stay in private storage.
    initial=tasks(True)
    require({r[1] for r in initial if r[2]=='trace'}==INITIAL and len(initial)==8,'launch cohort changed')
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as w, pool() as executor:
        d=Path(w)
        jobs=[freeze(j,d) for j in initial]
        def run(i,parallel):
            loc=d/str(i);t=time.perf_counter()
            if parallel:
                futures=[executor.submit(make,j,loc) for j in jobs]
                payload=[f.result() for f in futures]
            else:payload=[make(j,loc) for j in jobs]
            elapsed=time.perf_counter()-t
            return payload,elapsed
        start=time.perf_counter();base=usage()
        serial=[];parallel=[];ref=None
        for i,par in enumerate([False,True,True,False,False,True]):
            result,cost=run(i,par)
            matched=[(x['name'],x['result'],x['tables']) for x in result]
            if ref is None:ref=matched
            require(ref==matched,'inconsistent results')
            (parallel if par else serial).append(cost)
        last=usage();wall=time.perf_counter()-start
        require(len({x['worker_pid'] for x in result})>1,'not parallel')
        for x in result:
            if x['name'].startswith('training/'):
                assert 'joints.png' in x['tables'] and x['result']['figure']['curve_points']>0
        rates=dict(at=now(),git=tool,stage='six live histories plus two verified release tables',
              cpus=sorted(os.sched_getaffinity(0)),nice=os.nice(0),workers=N,serial_s=serial,parallel_s=parallel,
              median_ratio=statistics.median(serial)/statistics.median(parallel),
              cgroup_cores=(last['usage_usec']-base['usage_usec'])/1e6/wall,
              cgroup_throttled_periods=last['nr_throttled']-base['nr_throttled'],
              identical_hashes=True,measurement='six charts, stages and two release comparisons on matched inputs, excludes training and original evaluation',
              tests=sum(x['result'].get('tests',0) for x in result),
              files=sum(len(x['tables']) for x in result),batches=result)
        write(OUT/'render-measurement.json',rates)
        print({k:v for k,v in rates.items() if k!='batches'},flush=True)

def listen(tool):
    # Event subscriptions on original directories only. No timer, no in-place
    # edits to the observer, author source, manifests or dispatch state.
    ch=Changes()
    tracked=set()
    def add(p):
        if p.is_dir() and p not in tracked:
            ch.add(p,MOVED|CREATE|CLOSE)
            tracked.add(p)
    def discover():
        for p in (STATE,STATE/'jobs',PUBLIC/'r2',REPLAY,REPLAY/'W1'):
            add(p)
        for c in JOBS:
            base=PUBLIC/'r2'/c
            add(base)
            for tag in ('raw','ema'):add(base/tag)
    def alert(name,exc):
        errors[name]=type(exc).__name__
        traceback.print_exc()
    errors={}
    with pool() as executor:
        while True:
            discover()
            end=END.exists()
            with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
                loc=Path(folder)
                work={}
                for job in tasks():
                    name=job[0]
                    try:work[name]=executor.submit(make,freeze(job,loc),loc)
                    except Exception as e:alert(name,e)
                for name,future in work.items():
                    try:
                        record=future.result()
                        publish(loc,record,tool)
                        print(now(),name,record['input'],flush=True)
                        errors.pop(name,None)
                    except Exception as e:alert(name,e)
            manifest={str(p.parent.relative_to(OUT)):read(p)['at'] for p in OUT.rglob('summary.json')}
            snap=dict(at=now(),git=tool,pid=os.getpid(),gpu_work=False,workers=N,
                      mode='stopped' if end else 'listening',published=manifest,errors=errors)
            write(OUT/'analysis.json',snap)
            if end:return
            while True:
                batch=events(ch)
                if any(name in ('progress.json','result.json','manifest.json','W1-replay.json','backfill310.finished','raw','ema')
                       or name in JOBS or name.removesuffix('.json') in JOBS for wd,mask,name in batch):break

if __name__=='__main__':
    tool=REVISION=setup()
    with exclusive('rendercheck' if sys.argv[1:]==['check'] else 'analysis'):
        if sys.argv[1:]==['check']:benchmark(tool)
        elif sys.argv[1:]==['listen']:
            require(read(OUT/'render-measurement.json')['git']==tool,'run on the measured kit')
            print(now(),'CPU analysis starting',os.getpid(),flush=True)
            listen(tool)
        else:raise SystemExit(2)
