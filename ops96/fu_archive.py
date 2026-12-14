"""Copy only matched periodic W2/W3 files on Linux file events. No GPU or training controls."""
from common import *
from signals96 import Changes,MODIFY,CLOSE,MOVED
import fcntl,re,shutil,stat,traceback,tempfile,time
BASE14=ROOT/'fu14'
PUB14=PUBLIC/'parallel/fu-20261214'
def archive(group,run,src,dst):
    if src.is_symlink() or src.resolve()!=src or run.resolve()!=run:return
    job=JOBS[group][0];logs=src/('logs_'+job);logs,=logs.glob('run_*')
    first=logs/'last_params.pkl';second=src/(job+'_params_last.pkl')
    if not first.exists() or not second.exists():return
    assert all(p.resolve()==p and p.stat().st_size<128*2**20 for p in [first,second])
    text=(logs/'log.txt').read_text(errors='replace')
    if 'Saving last model...' in text:return
    epochs=re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',text)
    if not epochs:return
    e=int(epochs[-1])
    if not e or e%100:return
    dest=dst/(str(e)+'.pkl')
    if dest.exists():return
    if shutil.disk_usage(BASE14).free<60*2**30:raise RuntimeError('insufficient private storage')
    stat0=[p.stat() for p in (first,second)]
    if not stat0[0].st_size or stat0[0].st_size!=stat0[1].st_size:return
    h=sha(first)
    if sha(second)!=h or stat0[1].st_mtime_ns>(logs/'log.txt').stat().st_mtime_ns:return
    with tempfile.NamedTemporaryFile(dir=dst) as out:
        with second.open('rb') as inp:shutil.copyfileobj(inp,out)
        out.flush();os.fsync(out.fileno())
        if sha(Path(out.name))!=h or [p.stat().st_mtime_ns for p in (first,second)]!=[v.st_mtime_ns for v in stat0]:return
        os.link(out.name,dest)
    row=dict(at=now(),run_id=run.name,code=group,epoch=e,sha256=h,mirrors=True,formal_selection=False,full_resume=False)
    with (PUB14/'payload-copies.jsonl').open('a') as f:print(json.dumps(row),file=f)
    return row
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and not sys.flags.optimize
    lock=(BASE14/'archive.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ch=Changes();watched={}
    status=PUB14/'payload-archive.json'
    def watch(p,flags):
        if p.is_dir() and p not in watched:watched[p]=ch.add(p,flags)
        return watched.get(p)
    jobs=watch(STATE/'jobs',MOVED|CLOSE)
    watch(STATE,MOVED|CLOSE)
    watch(ROOT/'backfill-mjx310/events',MOVED|CLOSE)
    latest={};observed={};errors={};old=None
    while True:
        active={};done=False
        for c in ('W2','W3'):
            m=read(STATE/'jobs'/(c+'.json'));state=m['status']
            if (c=='W3' and state in ('failed','complete','evaluation_incomplete','blocked_parent')) or (c=='W2' and state in ('failed','evaluation_incomplete','blocked_diagnostic')):done=True
            if state!='training':continue
            job=JOBS[c][0];name=m['run_id'];active[c]=name
            assert Path(name).name==name and name.startswith(c+'-'+job+'-') and m['upstream_commit']==REV
            run=ROOT/'runs'/name;src=run/'code/NeuralActuator/outputs'
            assert src==ROOT/m['output_path'] and m['parent']==PARENTS[c] and m['parent_checkpoint_sha256']
            assert sha(run/'original.yaml')==m['config_sha256']==read(PUBLIC/'r0/jobs.json')[c]['config_sha256']
            if c not in observed:observed[c]=name
            assert observed[c]==name
            watch(run,MODIFY|CLOSE);watch(src,0x100|MOVED|CLOSE)
            dst=BASE14/'periodic'/name;dst.mkdir(exist_ok=True,parents=True,mode=0o700)
            try:
                file=src/(job+'_params_last.pkl')
                if file.is_file() and latest.get(c,{}).get('mtime_ns')!=file.stat().st_mtime_ns:
                    row=archive(c,run,src,dst)
                    if row:latest[c]=dict(row,mtime_ns=file.stat().st_mtime_ns)
            except Exception as err:
                errors[c]=type(err).__name__
                traceback.print_exc()
        if (STATE/'backfill310.finished').exists():done=True
        info=dict(gpu_work=False,control_signals=False,pid=os.getpid(),mode='finished' if done else 'watching',active=active,latest=latest,errors=errors,trigger='inotify',scope=['W2','W3'])
        if hashobj(info)!=old:
            write(status,dict(at=now(),**info));old=hashobj(info)
            print(now(),active,latest,errors,flush=True)
        if done:return
        while True:
            changes=list(ch.take())
            if any(w<0 for w,_,_ in changes):raise RuntimeError('lost event')
            if any(n in ('W2.json','W3.json','backfill310.finished','console.log') or n.endswith('_params_last.pkl') for w,_,n in changes):break
if __name__=='__main__':main()
