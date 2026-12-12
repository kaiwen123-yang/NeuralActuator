"""D54 CPU feedback for the existing successor-registration flock, never a launcher."""
from common import *
import contextlib,fcntl,psutil,select,time,traceback
from history import events
from signals96 import Changes,MOVED,MODIFY,CLOSE
import fill_runtime as rt
from fill_dispatch import pidfd
from mix_policy import decide,eligible,rate,full,TRIAL

PUB=PUBLIC/'parallel/mixing-20261212'
CTRL='2e96da14a0a13b341d3335f09a8da46c28c55907'
HERE_GIT=git(Path(__file__).resolve().parents[1],'rev-parse','HEAD')
PRESET={'W1':41479,'F1':68857,'F2':69057,'P1':159394,'U1':166501,'U2':70067}
FIRST=datetime.fromisoformat('2026-12-12T17:15:00+08:00').timestamp()
SILENCE=600  # safety release of a waiting admission on missing data only

def check():
    assert sys.flags.optimize==0 and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert os.environ['NA96_U1_EXTENSION']=='1'
    path=ROOT/'kits'/('fill-'+CTRL[:12])
    assert not git(path,'status','--porcelain') and git(path,'rev-parse','HEAD')==CTRL
    p=read(PUBLIC/'parallel/u1-retry-20261212/handoff.json')
    assert p['controller_commit']==CTRL and p['git']==rt.REVISION and p['controller_pid']==165546
    pid=p['controller_pid']
    assert psutil.Process(pid).cmdline()==['python','-B','-u',str(path/'ops96/u1_dispatch.py'),'wait']
    m=rt.current()
    snap=rt.observe_plan({'P1','U1'})
    assert snap['slots']==0 and not snap['action'] and set(snap['owners'])==set(PRESET)
    assert sha(PUBLIC/'r0/jobs.json')==read(STATE/'gate.json')['jobs']
    source_ok()
    for c,n in PRESET.items():
        assert n in rt.procs() and m[c]['status']=='training'
        assert Path(psutil.Process(n).cwd())==ROOT/m[c]['training_path']
        assert bool(psutil.Process(n).environ().get('CUDA_MPS_PIPE_DIRECTORY'))==(c in ('F1','F2','U2'))
    assert os.getpid() not in rt.procs() and not (STATE/'backfill310.finished').exists()
    return pid

def outstanding(area):
    pending=[]
    for path in (area/'tickets').glob('*.json'):
        if not any((area/'events'/(path.stem+tail)).exists() for tail in ('.allocated','.exit')):
            pending.append(read(path))
    return pending

class Lease:
    def __init__(self,handle):
        self.handle=handle
        self.locked=False
    def arm(self):
        if self.locked:return
        try:fcntl.flock(self.handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        self.locked=True
    def release(self):
        if self.locked:
            fcntl.flock(self.handle,fcntl.LOCK_UN)
            self.locked=False

def sample(active,settings,start):
    tracks={}
    for c,m in active.items():
        loc=ROOT/m['output_path']/('logs_'+m['job'])
        assert loc.is_relative_to(ROOT/'runs'/m['run_id'])
        ds=events(loc)
        # history.events is process-local and incremental. Bound the cache.
        if len(ds)>260:
            last=max(ds)
            for e in list(ds):
                if e<last-230:del ds[e]
        tracks[c]=rate(m['run_id'],ds,settings[c]['settings'],start)
    return tracks

def identity(active):
    return tuple(sorted((c,m['run_id']) for c,m in active.items()))

class Throughput:
    def __init__(self,lease,supervisor):
        self.lease=lease
        self.supervisor=supervisor
        self.cfg=read(PUBLIC/'r0/jobs.json')
        self.ch=Changes()
        self.root=self.ch.add(STATE,MOVED|CLOSE)
        self.ctrl={self.ch.add(p,MOVED|CLOSE) for p in
                   [STATE/'jobs',rt.AREA/'tickets',rt.AREA/'events']}
        self.watch={}
        self.signature=None
        self.since=FIRST
        self.baseline={}
        self.waiting=None
        self.last_message=None
        self.counter=0

    def emit(self,mode,why,tracks,checks=None,ticket=None):
        key=ticket['key'] if ticket else None
        action=ticket['action'] if ticket else None
        detail=(mode,why,key,tuple(tracks))
        rec=dict(at=now(),git=HERE_GIT,controller=CTRL,pid=os.getpid(),mode=mode,reason=why,
                 candidate=action,ticket=key,armed=self.lease.locked,tracks=tracks,
                 peer_pids_at_deployment=PRESET,comparisons=checks or [],
                 baseline=self.baseline if ticket else {},gpu_work=False)
        write(PUB/'feedback.json',rec)
        if detail!=self.last_message:
            with (PUB/'decisions.jsonl').open('a') as log:print(json.dumps(rec,allow_nan=False),file=log)
            print(rec['at'],mode,why,action,{k:v and v['epoch'] for k,v in tracks.items()},checks or '',flush=True)
            self.last_message=detail

    def give_back(self,ticket,why,data,checks=None):
        self.lease.release()
        self.emit('pass',why,data,checks,ticket)
        self.waiting=None
        self.baseline={}
        self.since=time.time()

    def snapshot(self):
        jobs={p.stem:read(p) for p in (STATE/'jobs').glob('*.json')}
        active={k:v for k,v in sorted(jobs.items()) if v['status']=='training'}
        for c,m in active.items():
            key=m['run_id']
            assert m['code']==c and c in JOBS and m['config_sha256']==self.cfg[c]['config_sha256']
            if key not in self.watch:self.watch[key]=self.ch.add(ROOT/'runs'/key,MODIFY|CLOSE)
        def in_transition(k,v):
            if k=='W1' and v.get('status')=='evaluating' and (rt.PUB/'W1-replay.json').is_file():
                return (ROOT/'runs'/v['run_id']/'evaluation/raw/launch.json').exists()
            return v.get('status') in ('preparing','evaluating')
        changing=any(in_transition(k,v) for k,v in jobs.items())
        return active,changing

    def candidate(self,ticket,active,changing):
        if ticket.get('parent_pid')!=self.supervisor or ticket.get('controller_commit')!=CTRL or changing:
            return self.give_back(ticket,'other_owner_or_transition',{})
        if ticket['action'] not in TRIAL:
            return self.give_back(ticket,'priority_or_outside_scope',{})
        key=ticket['key']
        if self.waiting is None:
            t=time.time()
            data=sample(active,self.cfg,t)
            reason=eligible(ticket['action'],self.baseline,data)
            if reason:return self.give_back(ticket,reason,data)
            self.waiting=dict(key=key,start=t,origin={c:v['epoch'] for c,v in data.items()},
                              deadline=time.monotonic()+SILENCE)
        w=self.waiting
        if key!=w['key']:return self.give_back(ticket,'changed_ticket',{})
        data=sample(active,self.cfg,w['start'])
        if set(data)!=set(w['origin']) or any(not v or time.time()-v['ts']>SILENCE for v in data.values()):
            return self.give_back(ticket,'stale_or_changed',data)
        watermark=min(v['ts'] for v in data.values())
        if watermark>w.get('watermark',0):
            w.update(watermark=watermark,deadline=time.monotonic()+SILENCE)
        mode,why,checks=decide(ticket['action'],self.baseline,data,w['origin'])
        if mode=='pass':return self.give_back(ticket,why,data,checks)
        # The worker itself always rechecks on admission, even on exceptions.
        try:snap=rt.observe_plan(ticket['skip'],ticket['floor'])
        except (ValueError,psutil.Error,FileNotFoundError,ProcessLookupError):
            return self.give_back(ticket,'ownership_recheck',data)
        if (snap['action']!=ticket['action'] or snap.get('fraction')!=ticket['fraction']
              or set(snap['owners'])!=set(data)):
            return self.give_back(ticket,'resource_or_priority_change',data)
        self.emit(mode,why,data,checks,ticket)

    def tick(self):
        active,changing=self.snapshot()
        pending=outstanding(rt.AREA)
        if pending:
            if self.lease.locked and len(pending)==1:
                return self.candidate(pending[0],active,changing)
            # Never race a worker after passing a ticket, even across new ones.
            self.lease.release()
            self.waiting=None
            self.baseline={}
            self.since=time.time()
            self.emit('open','qualifying_or_external_worker',{},ticket=pending[0])
            return
        self.waiting=None
        sig=(identity(active),changing)
        if self.signature is not None and sig!=self.signature:self.since=time.time()
        self.signature=sig
        # Keep the most recent stable, pre-departure baseline across the
        # retiring job's evaluation. Do not benchmark during the evaluation.
        if changing or len(active)<4:
            self.emit('watch','transition_or_small_cohort',{})
            return
        data=sample(active,self.cfg,self.since)
        if full(data) and all(time.time()-v['ts']<SILENCE for v in data.values()):
            self.baseline=data
        if self.baseline and len(self.baseline)>=5:
            self.lease.arm()
            if outstanding(rt.AREA):
                # A worker may have won the race before we armed. Only a
                # confirmed lock owner can delay it. Never take its lock away.
                self.lease.release()
                self.baseline={}
        self.emit('watch','steady' if full(data) else 'building_baseline',data)

    def loop(self,owner_fd):
        self.tick()
        while not (STATE/'backfill310.finished').exists():
            # No periodic wakeup. A timeout is used only as a fail-open
            # safety bound if a pending ticket loses its progress events.
            timeout=max(0,self.waiting['deadline']-time.monotonic()) if self.waiting else None
            ready=select.select([owner_fd,self.ch.fd],[],[],timeout)[0]
            if owner_fd in ready:break
            if not ready or (self.waiting and time.monotonic()>=self.waiting['deadline']):
                self.lease.release()
                self.emit('open','lost_progress_events',{})
                return
            force=False
            for wd,mask,name in self.ch.take():
                if wd<0:raise RuntimeError('inotify overflow')
                if wd==self.root and name=='backfill310.finished':return
                if wd in self.ctrl:force=True
                if wd in self.watch.values() and name=='console.log':self.counter+=1
            if force or self.counter>=16:
                self.counter=0
                self.tick()

def main():
    with contextlib.ExitStack() as stack:
        guard=stack.enter_context((STATE/'throughput-feedback.lock').open('a'))
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        supervisor=check()
        fd=pidfd(supervisor)
        stack.callback(os.close,fd)
        handle=stack.enter_context((STATE/'successor-registration.lock').open('a'))
        assert not outstanding(rt.AREA)
        client=Throughput(Lease(handle),supervisor)
        try:client.loop(fd)
        finally:
            client.lease.release()
            os.close(client.ch.fd)
            client.emit('open','observer_exit',{})

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('feedback disabled',type(exc).__name__,flush=True)
        traceback.print_exc()
        sys.exit(1)
