"""D54 one-shot O1 admission measurement after a real vacancy.
Use only the existing advisory registration lock. No signals, process pausing, task creation,
or changes to the CUDA allocator. Any missing evidence returns the lock to the owner.
"""
from common import *
import fcntl,time,select,math,traceback,psutil
from signals96 import Changes,MOVED,CLOSE,MODIFY
from w1_lanes import snapshot,pick,rt,fp,AREA,GATE,g
from mix_policy import GAIN,LIMIT
from fill_dispatch import pidfd

OUT=PUBLIC/'parallel/accelerate-20261214'
PROOF=OUT/'six-first-cycle.json'
STATUS=OUT/'width.json'
LOG=OUT/'width.jsonl'
OWNER=165546;OBSERVER=340246
CODES={'S1','F1','U1','U2','P3','W4'}
# A >10 min validation pass need not imply a dead trainer. Use activity in its actual console.
def usable(t):
    return (bool(t) and all(v and v.get('hourly') and v['hourly'][0] and
            math.isfinite(v['hourly'][0]) and v['hourly'][0]>0 for v in t.values()))

def effort(t,block=0):
    return sum(v['hourly'][block]*v['work'] for v in t.values())

def current_ref(msg,ref):
    """Only evidence from this cohort and these run IDs. Two blocks still go to the original policy."""
    t=msg.get('tracks',{})
    if msg.get('pid')!=OBSERVER or msg.get('mode')!='watch' or set(t)!=CODES or not usable(t):return None
    if any(v['run']!=ref['tasks'][k]['run_id'] for k,v in t.items()):return None
    return dict(at=msg['at'],tracks=t)

def warranted(candidate,active,ref,now_s,queue):
    if not ref or candidate.get('action')!='O1' or candidate.get('parent_pid')!=OWNER:return False
    if candidate.get('controller_commit')!=g.CTRL or candidate.get('git')!=rt.REVISION:return False
    if queue.get('eligible_payload') or queue.get('action')!='O1' or queue['slots']!=1:return False
    if now_s-datetime.fromisoformat(candidate['at']).timestamp()>90:return False
    if now_s-datetime.fromisoformat(ref['at']).timestamp()>1200:return False
    if len(active)!=5 or not set(active)<CODES or not usable(ref['tracks']):return False
    if sum(m['execution']=='CUDA' for m in active.values())<3:return False
    return all(m['run_id']==ref['tracks'][c]['run'] and m['status']=='training' for c,m in active.items())

def decision(base,origin,after):
    if set(after)!=set(origin) or not set(after)<set(base):return 'release_cohort',[]
    if any(not v or v['run']!=base[c]['run'] or v['horizon']!=base[c]['horizon']
           or v['work']!=base[c]['work'] for c,v in after.items()):return 'release_profile',[]
    advance=[v['epoch']-origin[k] for k,v in after.items()]
    if min(advance)<0 or max(advance)>=LIMIT:return 'release_limit',[]
    previous=effort(base)
    comparisons=[]
    for j in range(2):
        if any(not v['hourly'][j] for v in after.values()):break
        total=effort(after,j)
        relative=sum(v['hourly'][j]/base[k]['hourly'][0] for k,v in after.items())/len(base)
        gain=total/previous
        comparisons.append(dict(before=round(previous),after=round(total),ratio=gain,normalized=relative))
        if not (gain>=GAIN and relative>=1):return 'release_no_gain',comparisons
    if len(comparisons)==2:return 'hold_measured',comparisons
    if min(advance)>220 or max(advance)>600:return 'release_insufficient_cycles',comparisons
    return 'measuring',comparisons

def note(state,**v):
    rec=dict(at=now(),state=state,pid=os.getpid(),script_sha256=sha(__file__),gpu_work=False,
        candidate='O1',exempt=['W2','W3'],gate_only=True,**v)
    write(STATUS,rec)
    with LOG.open('a') as f:print(json.dumps(rec,allow_nan=False),file=f)
    print(now(),state,flush=True)

def roster(ticket):
    tasks,hw,used=snapshot()
    current={k:v for k,v in tasks.items() if v.get('status') in fp.ACTIVE}
    if set(current)!=set(used) or len(used)!=5 or any(v.get('status')!='training' for v in current.values()):return {},{}
    check=rt.observe_plan(ticket['skip'],ticket['floor'])
    check['eligible_payload']=bool(pick(tasks,hw,used))
    return current,check

def lease_once(ticket,ref,approval,channel,owners):
    # Never supersede a completed comparison, stale-data release, timeout, priority route, or start in progress.
    if not (approval.get('pid')==OBSERVER and approval.get('mode')=='pass' and approval.get('ticket')==ticket['key']
            and approval.get('candidate')=='O1' and approval.get('reason') in ('no_single_vacancy','baseline_incomplete')):return
    marker=AREA/'probes'/ticket['key']
    with GATE.open('a') as gate:
        try:fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if marker.exists() or g.outstanding(AREA)!=[ticket]:return
        active,queue=roster(ticket)
        if not warranted(ticket,active,ref,time.time(),queue):return
        start=time.time()
        cfg=read(PUBLIC/'r0/jobs.json')
        old=ref['tracks']
        # Sampled before the departure, bounded to a 100-event period per job.
        if any(start-v['ts']>1200 for v in old.values()):return
        first=g.sample(active,cfg,start)
        if not all(first.values()):return
        origin={k:v['epoch'] for k,v in first.items()}
        if decision(old,origin,first)[0]!='measuring':return
        current=None
        while True:
            if marker.exists() or g.outstanding(AREA)!=[ticket]:break
            active,queue=roster(ticket)
            if (set(active)!=set(origin) or queue.get('action')!='O1' or
                queue['slots']!=1 or queue.get('eligible_payload')):break
            data=g.sample(active,cfg,start)
            reason,details=decision(old,origin,data)
            if reason!=current:
                note(reason,admission=ticket['key'],origin=origin,checks=details)
                current=reason
            if reason.startswith('release_'):return
            # This is only a fail-open bound for a blocked admission. Training has no timeout.
            last=min((ROOT/'runs'/m['run_id']/'console.log').stat().st_mtime for m in active.values())
            remain=120-time.time()+last
            if remain<=0:break
            ready=select.select([channel.fd,*owners],[],[],remain)[0]
            if not ready or any(fd in ready for fd in owners):break
            changes=list(channel.take())
            if any(w<0 for w,_,_ in changes):break
        note('released_on_change',admission=ticket['key'])

def main():
    assert sys.flags.optimize==0 and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    ref=read(PROOF)
    assert ref['independent']==4 and ref['mps']==2 and ref['ratio']<1/GAIN and set(ref['tasks'])==CODES
    assert all(v['epoch']-v['from_epoch']==100 and v['test_epochs'] for v in ref['tasks'].values())
    with (ROOT/'accel14/secondary-admission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gcheck=read(g.PUB/'feedback.json')
        assert gcheck['pid']==OBSERVER and gcheck['armed'] and not g.outstanding(AREA)
        assert read(STATE/'jobs/O1.json')['status']=='pending' and not STATUS.exists()
        tasks=rt.current()
        for k,q in ref['tasks'].items():
            assert tasks[k]['status']=='training' and tasks[k]['run_id']==q['run_id']
            assert Path(psutil.Process(q['pid']).cwd())==ROOT/tasks[k]['training_path']
        owners=[pidfd(OWNER),pidfd(OBSERVER)]
        ch=Changes()
        roots={ch.add(p,MOVED|CLOSE) for p in [g.PUB,STATE/'jobs',AREA/'events',AREA/'tickets',STATE]}
        active={c:tasks[c] for c in CODES}
        for m in active.values():ch.add(ROOT/'runs'/m['run_id'],MODIFY|CLOSE)
        # Keep the incremental readers warm before any vacancy. No acquisition during training.
        assert all(g.sample(active,read(PUBLIC/'r0/jobs.json'),0).values())
        before=current_ref(read(g.PUB/'feedback.json'),ref)
        assert read(OUT/'width-checks.json')['script']==sha(__file__)
        note('armed',reference_sha256=sha(PROOF),threshold=GAIN,reference_ready=bool(before),
             maximum_peer_advances=LIMIT,signal_count=0,registration_lock_held=False)
        while not (STATE/'backfill310.finished').exists():
            ready=select.select([ch.fd,*owners],[],[])[0]
            if any(fd in ready for fd in owners):break
            changes=list(ch.take())
            if any(w<0 for w,_,_ in changes):break
            if not any(w in roots and (n=='feedback.json' or n.endswith(('.json','.allocated','.exit','.finished'))) for w,_,n in changes):continue
            msg=read(g.PUB/'feedback.json')
            if msg.get('pid')!=OBSERVER or read(STATE/'jobs/O1.json')['status']!='pending':break
            if any((ROOT/'runs'/v['run_id']/'exit.json').exists() for v in active.values()) and not before:break
            tasks=rt.current()
            now_active={k:v for k,v in tasks.items() if v.get('status') in fp.ACTIVE}
            if not set(now_active)<=CODES or len(now_active)<5:break
            before=current_ref(msg,ref) or before
            tickets=g.outstanding(AREA)
            if (before and len(tickets)==1 and tickets[0].get('action')=='O1' and
                msg.get('mode')=='pass' and msg.get('candidate')=='O1'):
                lease_once(tickets[0],before,msg,ch,owners)
                break
        note('finished',registration_lock_held=False)
if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        raise
