"""Read-only event observer for an existing weight_all trainer. No polling, signals, scheduler or device access."""
import ctypes as c, os, sys, re, fcntl, hashlib, json, select, struct, time, shutil
from pathlib import Path
from datetime import datetime, timezone, timedelta
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='milliseconds')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(r,pid):
    proc=Path('/proc')/str(pid)
    out=r/'NA-R2-weight-YQEk7PpK/code/NeuralActuator/outputs'
    q=r/'queue-AKzmR8H3';log=q/'weight.log'
    assert proc.joinpath('cwd').resolve()==out.parent and b'train_actuator_diffsim.py' in (proc/'cmdline').read_bytes().split(b'\0')
    scope=Path('/sys/fs/cgroup')/(proc/'cgroup').read_text().split('::')[1].strip().lstrip('/')
    assert scope.name=='na-native-na-r1-7u9ih7fm.scope'
    base=r/'review';base.mkdir(exist_ok=True)
    lock=(base/'observe.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    history=base/'events.jsonl'
    def event(**row):
        with history.open('a') as f:print(json.dumps(dict(when=now(),**row)),file=f)
    def measure(kind):
        values={}
        for k in ('current','peak','max','high','swap.current','swap.max','events'):
            try:values[k]=(scope/('memory.'+k)).read_text().strip()
            except OSError:pass
        if proc.is_dir():
            try:values.update(dict(re.findall(r'^(VmRSS|VmHWM|VmSwap):\s+(\d+)',(proc/'status').read_text(),re.M)))
            except OSError:pass
        values.update(dict(re.findall(r'^(SwapFree|MemAvailable):\s+(\d+)',Path('/proc/meminfo').read_text(),re.M)))
        event(kind=kind,**values)
    def copy_checkpoint(epoch):
        if not (1600<=epoch<=5200 or epoch%1000==0):return
        src=out/'weight_all_params_last.pkl'
        log_copy,=(out/'logs_weight_all').glob('run_*/last_params.pkl')
        dest=base/f'epoch-{epoch}'
        if dest.exists():return
        allowed=sha(src)
        if sha(log_copy)!=allowed:raise ValueError('last checkpoint copies differ')
        dest.mkdir()
        dst=dest/src.name
        shutil.copy2(src,dst)
        assert sha(dst)==allowed==sha(src)==sha(log_copy)
        event(kind='checkpoint',epoch=epoch,sha256=allowed,size=dst.stat().st_size)
    libc=c.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC); pidfd=os.pidfd_open(pid)
    assert min(fd,pidfd)>=0
    def watch(path):
        x=libc.inotify_add_watch(fd,os.fsencode(path),2|8)
        if x<0:raise OSError(c.get_errno(),str(path))
        return x
    wlog=watch(log);ws=watch(r/'native-process.tsv');wm=watch(scope/'memory.events')
    file=log.open('rb');raw=file.read(); mark=re.compile(rb'\[Epoch (\d+)\] Last checkpoint saved ->')
    last=int(mark.findall(raw)[-1]);copy_checkpoint(last);measure('attach')
    buf=b''
    while True:
        ready,_,_=select.select([fd,pidfd],[],[])
        if pidfd in ready:break
        data=os.read(fd,65536);idx=0;seen=set()
        while idx<len(data):
            wd,mask,cookie,n=struct.unpack_from('iIII',data,idx);idx+=16+n;seen.add(wd)
        if wm in seen:measure('memory_event')
        if ws in seen:measure('process_sample')
        if wlog in seen:
            b=buf+file.read();lines=b.split(b'\n');buf=lines.pop()[-8192:]
            for ln in lines:
                m=mark.search(ln)
                if m:
                    last=int(m.group(1));copy_checkpoint(last)
                if b'Running test set evaluation' in ln or b'Test MAE @Full:' in ln:
                    event(kind='eval_start' if b'Running test' in ln else 'eval_result',epoch=last)
                if re.search(rb'RESOURCE_EXHAUSTED|Traceback \(most recent|CUDA_ERROR|Out of memory|out of memory|XlaRuntimeError|F external/',ln):
                    measure('failure_signal')
                    if not (base/'first-error.log').exists():(base/'first-error.log').write_bytes(log.read_bytes())
    measure('trainer_exit')
    event(kind='exit',last_saved_epoch=last)
    archive=base/'trainer-exit';archive.mkdir(exist_ok=True)
    for p in [log,q/'weight-gpu.csv',q/'events.tsv',r/'native-process.tsv',out.parent/'configs/weight_all.yaml',*out.glob('weight_all_params*.pkl')]:
        if p.is_file():shutil.copy2(p,archive/p.name)
    print('finished',now())
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
