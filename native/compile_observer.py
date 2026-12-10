"""Observe JAX course changes through existing file events only. No writes to the target process."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import ctypes as c,psutil,select,sys,os,json,re,collections,fcntl
r=Path(sys.argv[1]).resolve();pid=int(sys.argv[2]);p=psutil.Process(pid)
assert Path(p.cwd())==r/'NA-R2-weight-YQEk7PpK/code/NeuralActuator'
assert 'train_actuator_diffsim.py' in p.cmdline()
lib=c.CDLL(None,use_errno=True);fd=lib.inotify_init1(os.O_CLOEXEC);pf=os.pidfd_open(pid)
assert lib.inotify_add_watch(fd,os.fsencode(r/'native-process.tsv'),2)>=0
log=r/'queue-AKzmR8H3/weight.log'
with (r/'review/compile.samples.jsonl').open('x',buffering=1) as out:
    last={};cycle=0
    while p.is_running():
        ready=select.select([fd,pf],[],[])[0]
        if pf in ready:break
        os.read(fd,65536)
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-64000));raw=f.read()
        k=re.findall(rb'\|\s*([0-9]+)/100000\s+\[',raw)
        if k:cycle=int(k[-1])
        if cycle>5025:break
        if not (1940<=cycle<=2025 or 4940<=cycle<=5025):continue
        try:
            t={x.id:round(x.user_time+x.system_time,3)for x in p.threads()}
            active=collections.Counter()
            for tid,value in t.items():
                if value-last.get(tid,value)>.01:
                    try:active[Path('/proc',str(pid),'task',str(tid),'comm').read_text().strip()]+=1
                    except FileNotFoundError:pass
            last=t
            children=[x.name() for x in p.children() if x.is_running()]
            print(json.dumps(dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='milliseconds'),counter=cycle,
                rss_mib=p.memory_info().rss//2**20,cpu_seconds=round(sum(t.values()),3),threads=active,children=children)),file=out)
        except (psutil.NoSuchProcess,FileNotFoundError):break
