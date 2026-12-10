"""Place only this run's live queue in a transient user memory scope. No restart, global settings or sudo."""
import sys,os,subprocess,json,time
from pathlib import Path
import psutil
from datetime import datetime,timezone,timedelta
r=Path(sys.argv[1]).resolve()
p=psutil.Process(int((r/'native-queue.pid').read_text()))
assert str(r) in p.cmdline() and 'offline/serial.sh' in p.cmdline()
assert p.uids().real==os.getuid()
procs=[p,*p.children(recursive=True)]
trainers=[x for x in procs if any(s.endswith('train_actuator_diffsim.py') for s in x.cmdline())]
assert len(trainers)==1
first=trainers[0]
name='na-native-'+r.name.lower()+'.scope'
def cmd(*args):
    return subprocess.check_output(args,text=True).strip()
def detail(prop):return cmd('systemctl','--user','show',name,'-p',prop,'--value')
def mark(action):
    d=dict(action=action,when=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
           scope=name,active=detail('ActiveState'),charged_bytes=detail('MemoryCurrent'),
           high_bytes=detail('MemoryHigh'),max_bytes=detail('MemoryMax'),ram_available_MiB=psutil.virtual_memory().available//2**20)
    print(json.dumps(d),flush=True)
    with (r/'native-scope.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
if detail('ActiveState')!='active':
    ids=[]
    for x in procs:
        if x.uids().real!=os.getuid():raise RuntimeError('Foreign child')
        (Path('/proc')/str(x.pid)/'oom_score_adj').write_text('1000')
        ids.append(str(x.pid))
    # Already resident allocations stay charged to the original cgroup on migration.
    # Bound *additional* allocations until the initial compiler/trainer is gone.
    cmd('busctl','--user','call','org.freedesktop.systemd1','/org/freedesktop/systemd1',
        'org.freedesktop.systemd1.Manager','StartTransientUnit','ssa(sv)a(sa(sv))',name,'fail',
        '4','PIDs','au',str(len(ids)),*ids,'MemoryHigh','t',str(3000*2**20),
        'MemoryMax','t',str(3584*2**20),'MemorySwapMax','t',str(256*2**20),'0')
    time.sleep(.4)
assert detail('ActiveState')=='active'
for x in (p,first):
    assert name in (Path('/proc')/str(x.pid)/'cgroup').read_text()
mark('bounded_live_queue')
first.wait()
if p.is_running() and detail('ActiveState')=='active':
    # The next stage gets a fresh budget after existing charges have been released.
    available=psutil.virtual_memory().available//2**20
    limit=min(10240,max(3584,available-2600))
    cmd('systemctl','--user','set-property','--runtime',name,f'MemoryHigh={limit-512}M',f'MemoryMax={limit}M')
    mark('fresh_stage_budget')
