"""Prefer the original paper groups before admitting a new extended SO-101 run.
Only the existing CPU admission lock is used. Never launch, stop or edit any GPU work.
"""
from admission_flow import Flow,rt,g,fp,LOG,note
from common import *

PRIMARY=frozenset(('W1','W2','W3','S1'))
SECONDARY=frozenset(('W4','F1','F2','P1','P2','P3','O1'))
EXTENDED=frozenset(('X1','X2'))
CORE=PRIMARY | SECONDARY
def blockers(jobs):
    # Pending descendants of a failed parent cannot hold other chains indefinitely.
    return sorted(k for k,v in jobs.items() if k in CORE and v.get('status') in fp.ACTIVE)

def eligible_ticket(t,pid):
    return t.get('action') in EXTENDED and t.get('parent_pid')==pid and t.get('git')==rt.REVISION and t.get('controller_commit')==g.CTRL

class CoreFirst(Flow):
    def __init__(self,lease,supervisor):
        super().__init__(lease,supervisor)
        self.handed=set()
        self.parked=None

    def give_back(self,ticket,why,data,checks=None):
        self.handed.add(ticket['key'])
        self.parked=None
        return super().give_back(ticket,why,data,checks)

    def tick(self):
        pending=g.outstanding(rt.AREA)
        # The old listener acquired the lock only on a stable cohort of 5–6.
        # Arm on smaller cohorts too. Never retake a granted worker's lock.
        if not self.lease.locked:
            if not pending:
                self.lease.arm()
            elif len(pending)==1 and eligible_ticket(pending[0],self.supervisor):
                key=pending[0]['key']
                if key not in self.handed and not (rt.AREA/'probes'/key).exists():
                    self.lease.arm()
        if not pending:self.parked=None
        super().tick()

    def candidate(self,ticket,active,changing):
        if not eligible_ticket(ticket,self.supervisor):
            self.parked=None
            return super().candidate(ticket,active,changing)
        # The original dispatcher is the sole GPU allocator. An extension may
        # arrive while no higher-priority job currently fits. Re-evaluate on
        # every real training / queue change while the extension waits.
        if (rt.AREA/'probes'/ticket['key']).exists() or ticket['key'] in self.handed:
            return self.give_back(ticket,'already_entered',{})
        try:
            busy=blockers(rt.current())
            if not busy:
                if self.parked:note('core_activity_ended',candidate=ticket['action'])
                return self.give_back(ticket,'core_activity_ended',{})
            plan=rt.observe_plan(ticket['skip'],ticket['floor'])
        except (ValueError,FileNotFoundError,ProcessLookupError,g.psutil.Error):
            # The incumbent worker will independently reject a changed or
            # unverified roster. Never block evaluation for this optimization.
            return self.give_back(ticket,'original_gate_recheck',{})
        if plan.get('action')!=ticket['action'] or plan.get('fraction')!=ticket['fraction']:
            if self.parked:note('core_replan',candidate=ticket['action'],next=plan.get('action'))
            return self.give_back(ticket,'yield_to_dispatcher',{})
        current=(ticket['key'],tuple(busy))
        if current!=self.parked:
            self.parked=current
            note('hold_extended_only',candidate=ticket['action'],active_core=busy)
        self.waiting=None
        self.emit('watch','extended_deferred_for_core',g.sample(active,self.cfg,self.since),
                  [dict(core=busy)],ticket)

def regression():
    from unittest.mock import patch
    from tempfile import TemporaryDirectory
    from test_admission_flow import run_tests
    result=run_tests()
    passed=[]
    def check(k,ok):
        if not ok:raise AssertionError(k)
        passed.append(k)
    check('explicit_scope',CORE|EXTENDED|{'U1','U2'}==set(JOBS))
    check('free_subsets_left_running',not blockers({'U1':dict(status='training'),'U2':dict(status='evaluating')}))
    check('failed_not_counted',not blockers({'P1':dict(status='failed'),'P2':dict(status='blocked_parent')}))
    check('all_core_states',all(blockers({k:dict(status=s)})==[k] for k in CORE for s in fp.ACTIVE))
    # Exercise actual inotify and file locks strictly in a private scratch area.
    with TemporaryDirectory(dir=ROOT/'tmp') as folder:
        d=Path(folder)
        for sub in ('state','state/jobs','events','tickets','probes','pub'):(d/sub).mkdir()
        with patch.object(g,'STATE',d/'state'),patch.object(g,'PUB',d/'pub'),patch.object(rt,'AREA',d), \
             patch.object(g,'sample',return_value={}),patch(__name__+'.note'), \
             (d/'lock').open('a') as f:
            gate=g.Lease(f)
            ctl=CoreFirst(gate,10101)
            t=dict(key='X1-aabbccddeeff',action='X1',parent_pid=10101,controller_commit=g.CTRL,
                   git=rt.REVISION,skip=['S1'],floor=0,fraction=.12)
            jobs={'S1':dict(status='training')}
            plan=dict(action='X1',fraction=.12)
            try:
                with patch.object(rt,'current',return_value=jobs),patch.object(rt,'observe_plan',return_value=plan):
                    ctl.tick()
                    check('rearm_small_group',gate.locked)
                    write(d/'tickets'/(t['key']+'.json'),t)
                    ctl.tick()
                    check('x1_during_s1',gate.locked and ctl.parked and ctl.waiting is None)
                    jobs['S1']['status']='evaluating'
                    ctl.tick()
                    check('evaluation_not_displaced',gate.locked)
                    plan.update(action='W2',fraction=.16)
                    ctl.tick()
                    check('recheck_w2_now',not gate.locked and not ctl.parked)
                    ctl.tick()
                    check('avoid_relocking_worker',not gate.locked)
                    write(d/'events'/(t['key']+'.exit'),dict(key=t['key'],worker_exit=0))
                    plan.update(action='X2',fraction=.12)
                    x=dict(t,action='X2',key='X2-aabbccddeeff')
                    write(d/'tickets'/(x['key']+'.json'),x)
                    ctl.tick()
                    check('x2_during_core',gate.locked and ctl.parked)
                    jobs['S1']['status']='complete'
                    ctl.tick()
                    check('resume_extension',not gate.locked)
                    check('no_fake_results',not list((d/'events').glob('*.allocated')) and read(d/'tickets'/(x['key']+'.json'))==x)
                    check('all_priority_routes_bypass_new_hold',not any(eligible_ticket(dict(t,action=k),10101) for k in CORE|{'replay'}))
            finally:os.close(ctl.ch.fd)
    result.update(priority_checks=passed,supervisor=g.check(),primary=sorted(PRIMARY),
         paper_groups=sorted(SECONDARY),new_extensions_deferred=sorted(EXTENDED),incumbent_subsets=['U1','U2'])
    assert not g.outstanding(rt.AREA)
    write(LOG/'checks.json',result)
    print('CORE',len(passed),'original',len(result['checks'])+len(result['legacy']),flush=True)
if __name__=='__main__':regression()
