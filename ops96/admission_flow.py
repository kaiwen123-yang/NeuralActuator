"""Admission improvements only. Neither launch nor alter any training or evaluation."""
from common import *
from statistics import median,quantiles
import time, math, re, traceback
from history import events
from mix_policy import GAIN,horizon,full
import mix_gate as g
import fill_policy as fp
import fill_runtime as rt

LOG=PUBLIC/'parallel/core-20261212'
FAMILY={'P2':'P1','P3':'P2'}
SPAN=20

def ordinary_check(base,intervals):
    """Fast rejection only. Give the reduced cohort zero validation and test cost.
    Use fast p20 ordinary intervals plus a 3% throughput cushion in each block.
    No short observation ever authorizes an extended hold.
    """
    if not full(base) or not 4<=len(intervals)==len(base)-1 or not set(intervals)<set(base):return []
    previous=sum(v['work']*sum(v['hourly'])/2 for v in base.values())
    answer=[]
    for j in range(2):
        estimate=0.
        for c,blocks in intervals.items():
            values=blocks[j]
            if len(values)<16 or any(not (math.isfinite(x) and x>0) for x in values):return []
            fast=quantiles(values,n=5,method='inclusive')[0]
            if max(values)>1.5*median(values) or median(values)>1.08*fast:return []
            estimate+=base[c]['work']*3600/fast
        estimate*=1.03
        answer.append(dict(baseline_per_hour=round(previous),optimistic_per_hour=round(estimate),
                           ratio=round(estimate/previous,5),below_threshold=estimate<GAIN*previous))
    return answer

def blocks(rows,start,settings,expected):
    ids=sorted(i for i,v in rows.items() if v.get('time',0)>=start)
    if len(ids)<2*SPAN+1:return
    ids=ids[:2*SPAN+1]
    if ids[-1]!=ids[0]+2*SPAN or any(horizon(settings,i)!=expected for i in ids):return
    out=[[],[]]
    for off,i in enumerate(ids[:-1]):
        a,b=rows[i],rows[i+1]
        if not math.isfinite(b.get('Loss/Train_Total',float('nan'))):return
        if i%settings['val_interval'] and i%settings['eval_interval']:
            out[off//SPAN].append(b['time']-a['time'])
    return out

def comparable(action,base,active,items):
    p=FAMILY.get(action)
    if not p or set(base)-set(active)!={p} or len(active)!=5 or not full(base):return False
    f=items[action];b=items[p]
    return (f['parent']==p and all(f[k]==b[k] for k in ('source_sha256','dataset_sha256','dynamics_sha256'))
            and all(f['settings'][k]==b['settings'][k] for k in
                    ('batch_size','rollout_steps','sim_step_size','val_interval','eval_interval')))

def slot_for_force(t,snap,retiring):
    if t['action'] not in FAMILY or not retiring or 'S1' in t['skip']:return False
    if snap.get('action')!=t['action'] or snap.get('fraction')!=t['fraction']:return False
    if not set(retiring)<=set(snap['committed_mib']):return False
    options=fp.S_POOLS if t['floor']<=.28 else fp.LARGE_POOLS
    costs=[fp.cost('S1',q,snap['total_mib']) for q in options if q>=t['floor']]
    if not costs:return False
    # Only hold if releasing a specific evaluator would create the first
    # admissible S1 slot and the waiting Franka job would consume that margin.
    room=snap['available_mib']-fp.RESERVE
    expense=fp.cost(t['action'],t['fraction'],snap['total_mib'])
    return any(room<min(costs)<=room+snap['committed_mib'][c]<min(costs)+expense for c in retiring)

def note(kind,**more):
    LOG.mkdir(exist_ok=True,parents=True)
    record=dict(at=now(),event=kind,**more)
    with (LOG/'flow.jsonl').open('a') as out:print(json.dumps(record,allow_nan=False),file=out)
    print(record,flush=True)

class FreshProgress:
    """Recover a discarded wakeup only after a real, pre-work exit 75.
    No alteration of .exit, .allocated, tickets or main dispatch state.
    """
    def __init__(self,area,supervisor):
        self.area=area
        self.supervisor=supervisor
        self.seen=set((area/'events').glob('*.exit'))
        self.pending=None
        self.notified=set()

    def step(self,active,observe):
        directory=self.area/'events'
        for path in sorted(set(directory.glob('*.exit'))-self.seen):
            receipt=read(path);self.seen.add(path)
            if receipt.get('worker_exit')!=75 or receipt.get('key')!=path.stem:continue
            if not re.fullmatch(r'(?:S1|W[234]|O1|P[23]|X[12]|replay)-[a-f0-9]{12}',path.stem):continue
            if (directory/(path.stem+'.allocated')).exists():continue
            t=read(self.area/'tickets'/(path.stem+'.json'))
            if (t['key']!=path.stem or t.get('parent_pid')!=self.supervisor or
                    t.get('controller_commit')!=g.CTRL or t.get('git')!=rt.REVISION):continue
            self.pending=(t,time.time())
        if not self.pending:return
        t,ts=self.pending
        if g.outstanding(self.area):
            self.pending=None
            return
        proof=None
        for c,m in active.items():
            rows=events(ROOT/m['output_path']/('logs_'+m['job']))
            if not rows:continue
            i=max(rows)
            if rows[i].get('time',0)>ts and math.isfinite(rows[i].get('Loss/Train_Total',float('nan'))):
                proof=dict(code=c,run=m['run_id'],epoch=i,wall_time=rows[i]['time'])
                break
        if not proof and not active:
            # No training event will follow the last departure. Only publish a
            # real idle observation once the dispatcher is back in select.
            # One bounded handoff, only when a rejected ticket was the last
            # work. With no trainers left there will be no next epoch event.
            stop=time.monotonic()+1
            while 'select' not in Path('/proc',str(self.supervisor),'wchan').read_text():
                if time.monotonic()>=stop or g.outstanding(self.area):return
                time.sleep(.01)
            if rt.procs() or g.outstanding(self.area):return
            proof=dict(idle_gpu=True,observed=now())
        if not proof:return
        try:snap=observe(t['skip'],t['floor'])
        except (ValueError,FileNotFoundError,ProcessLookupError,g.psutil.Error):return
        if not snap.get('action'):return
        marker=(snap['action'],snap['fraction'],tuple(sorted(snap['committed_mib'])),tuple(sorted(t['skip'])),t['floor'])
        self.pending=None
        if marker in self.notified or g.outstanding(self.area):return
        self.notified.add(marker)
        report=dict(at=now(),kind='progress_recheck_only',previous_ticket=t['key'],
                    observation=proof,eligible=snap['action'],available_mib=snap['available_mib'])
        dst=directory/(t['key']+'.recheck')
        if dst.exists():return
        # The dispatcher subscribes to directory changes and independently
        # reruns its normal ownership, capacity and parent verification.
        write(dst,report)
        note('fresh_recheck',report=report)

class Flow(g.Throughput):
    def __init__(self,lease,supervisor):
        super().__init__(lease,supervisor)
        self.progress=FreshProgress(rt.AREA,supervisor)

    def tick(self):
        super().tick()
        if self.progress.pending or set((rt.AREA/'events').glob('*.exit'))-self.progress.seen:
            active,_=self.snapshot()
            self.progress.step(active,rt.observe_plan)

    def protect(self,t,active):
        if t['action'] not in FAMILY or 'S1' in t['skip']:return False
        current=rt.current()
        if current['S1']['run_id']!=rt.OLD_ID or current['W1']['status']!='training':return False
        if any(m['status']=='preparing' for m in current.values()):return False
        retiring=[c for c,m in current.items() if m['status']=='evaluating' and m.get('training_verified')
                  and m.get('training_exit_code')==0]
        if not retiring or not set(retiring)<={'F1','F2','U1','U2'}:return False
        snap=rt.observe_plan(t['skip'],t['floor'])
        if not slot_for_force(t,snap,retiring):return False
        if not self.waiting or not self.waiting.get('reserve_force'):
            self.waiting=dict(key=t['key'],reserve_force=True,deadline=time.monotonic()+g.SILENCE)
            note('protect_s1',candidate=t['action'],evaluating=retiring,available_mib=snap['available_mib'])
        if self.waiting['key']!=t['key']:return False
        self.emit('measure','pending_release_for_s1',{},ticket=t)
        return True

    def candidate(self,ticket,active,changing):
        if self.waiting and self.waiting.get('reserve_force') and self.waiting.get('key')!=ticket.get('key'):
            return self.give_back(ticket,'changed_ticket',{})
        if not (ticket.get('parent_pid')==self.supervisor and ticket.get('controller_commit')==g.CTRL
                and ticket.get('git')==rt.REVISION and ticket['action'] in FAMILY):
            return super().candidate(ticket,active,changing)
        try:
            if changing and self.protect(ticket,active):return
        except (ValueError,FileNotFoundError,ProcessLookupError,g.psutil.Error):
            return self.give_back(ticket,'revalidate_on_transition',{})
        if self.waiting and self.waiting.get('reserve_force'):
            return self.give_back(ticket,'s1_capacity_recheck',{})
        # Preserve the two complete 100-update windows for every positive hold.
        super().candidate(ticket,active,changing)
        if not self.waiting or not self.lease.locked:return
        if self.waiting.get('fast_checked') or not comparable(ticket['action'],self.baseline,active,self.cfg):return
        p=FAMILY[ticket['action']]
        parent=rt.manifest(p)
        if (parent.get('execution')!='CUDA' or parent.get('run_id')!=self.baseline[p]['run']
                or parent.get('mjx')!='3.10.0' or parent.get('status')!='complete'):return
        intervals={}
        for c,m in active.items():
            data=events(ROOT/m['output_path']/('logs_'+m['job']))
            v=blocks(data,self.waiting['start'],self.cfg[c]['settings'],self.baseline[c]['horizon'])
            if not v:return
            intervals[c]=v
        checks=ordinary_check(self.baseline,intervals)
        self.waiting['fast_checked']=True
        restore=len(checks)==2 and all(v['below_threshold'] for v in checks)
        note('franka_screen',candidate=ticket['action'],parent=p,pass_early=restore,checks=checks)
        if restore:
            data=g.sample(active,self.cfg,self.waiting['start'])
            return self.give_back(ticket,'two_short_blocks_below_hold_threshold',data,checks)

    def loop(self,owner_fd):
        # Preserve the legacy event-driven loop, but release only this ticket
        # if its evidence expires. Keep monitoring subsequent vacancies.
        import select
        self.tick()
        while not (STATE/'backfill310.finished').exists():
            timeout=max(0,self.waiting['deadline']-time.monotonic()) if self.waiting else None
            children=[fd for _,fd,_ in getattr(self,'w_children',{}).values()]
            ready=select.select([owner_fd,self.ch.fd,*children],[],[],timeout)[0]
            if owner_fd in ready:break
            if not ready or (self.waiting and time.monotonic()>=self.waiting['deadline']):
                pending=g.outstanding(rt.AREA)
                if self.waiting and len(pending)==1 and pending[0]['key']==self.waiting['key']:
                    self.give_back(pending[0],'safety_release',{})
                else:
                    self.lease.release()
                    self.waiting=None
                    self.baseline={}
                if not ready:continue
            if self.ch.fd not in ready:
                self.tick()
                continue
            force=any(f in ready for f in children)
            for wd,mask,name in self.ch.take():
                if wd<0:raise RuntimeError('inotify overflow')
                if wd==self.root and name=='backfill310.finished':return
                if wd in self.ctrl:force=True
                if wd in self.watch.values() and name=='console.log':self.counter+=1
            if force or self.counter>=(2 if self.progress.pending else 8 if self.waiting else 16):
                self.counter=0
                self.tick()
