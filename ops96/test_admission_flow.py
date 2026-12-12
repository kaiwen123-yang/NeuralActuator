"""CPU-only isolated exercises of real admission policy, registration and wakeup logic."""
from common import *
from unittest.mock import patch
import tempfile,select
import admission_flow as flow
from admission_flow import g,rt,fp
import mix_check
import mix_policy as policy

def run_tests():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    legacy=mix_check.test()
    outcomes=[]
    def ok(name,condition):
        if not condition:raise ValueError(name)
        outcomes.append(name)
    items=read(PUBLIC/'r0/jobs.json')
    def base_track(c):
        s=items[c]['settings']
        return dict(run=c+'-unit',horizon=s['rollout_steps'],work=s['batch_size']*s['rollout_steps']*s['sim_step_size'],
                    ts=flow.time.time(),epoch=6000,hourly=[360,360])
    all6={c:base_track(c) for c in g.PRESET}
    active={c:dict(v,epoch=6043,hourly=[None,None]) for c,v in all6.items() if c!='P1'}
    ok('matching_franka',flow.comparable('P2',all6,active,items))
    ok('no_guess_on_other_tasks',not flow.comparable('X2',all6,active,items))
    ok('parent_must_leave',not flow.comparable('P3',all6,active,items))
    def data(dt):
        return {n:{'time':1000+dt*(n-6000),'Loss/Train_Total':1.} for n in range(6000,6041)}
    sample=data(10)
    def by_job(scale):
        return {c:flow.blocks(data(scale),1000,items[c]['settings'],v['horizon']) for c,v in active.items()}
    fast=flow.ordinary_check(all6,by_job(10))
    ok('early_release_supported',len(fast)==2 and all(r['below_threshold'] for r in fast))
    high=flow.ordinary_check(all6,by_job(7.5))
    ok('high_throughput_keep_measuring',len(high)==2 and not any(r['below_threshold'] for r in high))
    slow=by_job(10);slow['W1'][0][2]=20
    ok('noisy_wait_for_full_cycle',not flow.ordinary_check(all6,slow))
    bad=data(10);del bad[6002]
    ok('incomplete_sample',flow.blocks(bad,1000,items['W1']['settings'],320) is None)
    ok('wrong_stage',flow.blocks(sample,1000,items['W1']['settings'],128) is None)
    changed=dict(active);changed['U1']=dict(active['U1'],horizon=128)
    ok('transition_uncertainty_pass',policy.eligible('P2',all6,changed)=='changed_profile')
    tick=dict(action='P2',key='P2-0123456789ab',parent_pid=12345,git=rt.REVISION,
              controller_commit=g.CTRL,skip=['P1'],floor=0,fraction=.06)
    snap=dict(action='P2',fraction=.06,total_mib=97887,available_mib=18983,
              committed_mib={'F1':14330,'F2':13862,'U1':10226,'U2':9936,'W1':29526},owners=list(active))
    for code in ('F1','F2'):
        ok(code+'_preserve_s1',flow.slot_for_force(tick,snap,[code]))
    ok('small_release_no_hold',not flow.slot_for_force(tick,snap,['U2']))
    ok('larger_s1_floor',not flow.slot_for_force(dict(tick,floor=.28),snap,['F1']))
    ok('do_not_hold_if_both_fit',not flow.slot_for_force(tick,dict(snap,available_mib=28000),['F1']))
    ok('no_s1_retry_no_hold',not flow.slot_for_force(dict(tick,skip=['S1']),snap,['F2']))
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        d=Path(tmp)
        for sub in ['tickets','events','state','state/jobs','report','flow']:(d/sub).mkdir()
        with patch.object(g,'STATE',d/'state'),patch.object(g,'PUB',d/'report'),patch.object(rt,'AREA',d),patch.object(flow,'LOG',d/'flow'):
            with (d/'fake.lock').open('a') as lock:
                gate=g.Lease(lock);gate.arm()
                ctl=flow.Flow(gate,12345)
                tpath=d/'tickets'/(tick['key']+'.json')
                write(tpath,tick)
                ctl.baseline=all6
                profiles={c:dict(job=c,output_path='tmp') for c in active}
                parent=dict(status='complete',execution='CUDA',mjx='3.10.0',run_id=all6['P1']['run'])
                try:
                    with patch.object(g,'sample',return_value=active), patch.object(rt,'manifest',return_value=parent), patch.object(rt,'observe_plan',return_value=snap), patch.object(flow,'events',return_value=sample):
                        ctl.candidate(tick,profiles,False)
                        ok('real_gate_keeps_waiting_on_short_sample',gate.locked and bool(ctl.waiting))
                        ctl.waiting['start']=1000
                        ctl.candidate(tick,profiles,False)
                        ok('real_gate_releases_on_two_losses',not gate.locked and read(d/'report/feedback.json')['reason']=='two_short_blocks_below_hold_threshold')
                        gate.arm()
                        jobstate={'F1':dict(status='evaluating',training_exit_code=0,training_verified=True),
                                  'W1':dict(status='training'),'S1':dict(run_id=rt.OLD_ID,status='failed')}
                        with patch.object(rt,'current',return_value=jobstate):
                            ctl.candidate(tick,profiles,True)
                            ok('evaluation_keeps_candidate_pending',gate.locked and ctl.waiting.get('reserve_force'))
                            snap.update(action='S1',fraction=.195,available_mib=33313)
                            del snap['committed_mib']['F1']
                            ctl.candidate(tick,profiles,False)
                            ok('revalidate_never_launch',not gate.locked and not ctl.waiting)
                        gate.arm()
                        ctl.candidate(dict(tick,action='S1'),profiles,False)
                        ok('s1_direct_access',not gate.locked)
                    # Use only scratch files for the original wait_event protocol.
                    fake={c:{'job':c,'output_path':'tmp','run_id':c+'-unit'} for c in active}
                    write(d/'events'/(tick['key']+'.exit'),dict(key=tick['key'],worker_exit=75))
                    def observe(skip,floor):return snap
                    with patch.object(flow,'events',return_value={6000:{'time':1000,'Loss/Train_Total':1.}}):
                        ctl.progress.step(fake,observe)
                    ok('no_stale_notification',not list((d/'events').glob('*.recheck')))
                    if select.select([ctl.ch.fd],[],[],0)[0]:list(ctl.ch.take())
                    fresh={6001:{'time':flow.time.time()+1,'Loss/Train_Total':1.}}
                    with patch.object(flow,'events',return_value=fresh):
                        ctl.progress.step(fake,observe)
                        ok('real_inotify_new_progress',bool(select.select([ctl.ch.fd],[],[],1)[0]) and
                           any(n.endswith('.recheck') and wd in ctl.ctrl for wd,mask,n in ctl.ch.take()))
                        ctl.progress.step(fake,observe)
                        key2='P2-111111111111'
                        write(d/'tickets'/(key2+'.json'),dict(tick,key=key2))
                        write(d/'events'/(key2+'.exit'),dict(key=key2,worker_exit=75))
                        ctl.progress.step(fake,observe)
                        ok('no_repeat_for_same_roster',len(list((d/'events').glob('*.recheck')))==1)
                    key3='O1-222222222222'
                    write(d/'tickets'/(key3+'.json'),dict(tick,key=key3,action='O1',skip=['P1','S1']))
                    write(d/'events'/(key3+'.exit'),dict(key=key3,worker_exit=75))
                    ctl.progress.supervisor=12345
                    with patch.object(flow,'Path',side_effect=lambda *args:Path(*args) if args[0]!='/proc' else d/'wchan'),patch.object(rt,'procs',return_value={}):
                        (d/'wchan').write_text('do_select')
                        ctl.progress.step({},lambda *_:dict(snap,action='O1',fraction=.12,committed_mib={}))
                        ok('empty_card_recheck',read(d/'events'/(key3+'.recheck'))['observation']['idle_gpu'])
                    ok('no_allocation_or_launch_record',not list((d/'events').glob('*.allocated')) and read(tpath)==tick)
                finally:os.close(ctl.ch.fd)
    return dict(at=now(),source=REV,git=g.HERE_GIT,cpu_only=True,legacy=legacy,checks=outcomes)

if __name__=='__main__':
    result=run_tests()
    print('NEW',len(result['checks']),flush=True)
    result['supervisor']=g.check()
    assert not g.outstanding(rt.AREA)
    write(flow.LOG/'checks.json',result)
