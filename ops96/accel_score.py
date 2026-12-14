"""Exercise opt-in secondary gate with recorded inputs and an isolated lock only."""
from common import *
import accel_width as a
from unittest.mock import patch
import copy,tempfile,time,fcntl
def main():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    tests=[]
    def ok(name,z):
        assert z,name
        tests.append(name)
    r=read(a.PROOF);cfg=read(PUBLIC/'r0/jobs.json')
    b={k:dict(epoch=x['epoch'],hourly=[x['events_h'],None],run=x['run_id'],horizon=x['horizon'],
        work=cfg[k]['settings']['batch_size']*cfg[k]['settings']['sim_step_size']*x['horizon']) for k,x in r['tasks'].items()}
    ok('reproduce_six',abs(a.effort(b)-r['current_six_cycle_work_h'])<.01)
    series={v['code']:v for v in tsv(PUBLIC/'parallel/mix-20261214/by-job.tsv') if v['phase']=='five-P3'}
    survivors={k:dict(b[k],hourly=[float(q['cycle_substeps_hour'])/b[k]['work']]*2) for k,q in series.items()}
    start={k:v['epoch']-200 for k,v in survivors.items()}
    ok('reproduce_five',abs(a.effort(survivors)-r['original_five_cycle_work_h'])<.01)
    x=a.decision(b,start,survivors)
    ok('repeated_historical_advantage',x[0]=='hold_measured' and len(x[1])==2)
    bad=copy.deepcopy(survivors)
    for v in bad.values():v['hourly'][1]*=.75
    ok('mixed_speed_releases',a.decision(b,start,bad)[0]=='release_no_gain')
    missing=copy.deepcopy(survivors);missing['S1']['hourly'][1]=None
    ok('one_cycle_insufficient_to_extend',a.decision(b,start,missing)[0]=='measuring')
    ok('bound_incomplete',a.decision(b,{k:v-30 for k,v in start.items()},missing)[0]=='release_insufficient_cycles')
    ok('bound_legacy',a.decision(b,{k:v-a.LIMIT for k,v in start.items()},survivors)[0]=='release_limit')
    for field,value in [('run','different'),('horizon',320),('work',42)]:
        altered=copy.deepcopy(survivors);altered['S1'][field]=value
        ok(field+'_change',a.decision(b,start,altered)[0]=='release_profile')
    ok('departed',a.decision(b,start,dict(list(survivors.items())[1:]))[0]=='release_cohort')
    active={k:dict(run_id=v['run'],status='training',execution=r['tasks'][k]['mode']) for k,v in survivors.items()}
    ref=dict(at=now(),tracks=b)
    t=dict(at=now(),action='O1',parent_pid=a.OWNER,controller_commit=a.g.CTRL,git=a.rt.REVISION,key='O1-aabbccddeeff')
    queue=dict(action='O1',eligible_payload=False,slots=1)
    ok('one_lower_priority',a.warranted(t,active,ref,time.time(),queue))
    for job in ('W2','W3','W4','P3','S1','X1','X2'):
        ok(job+'_exempt',not a.warranted(dict(t,action=job),active,ref,time.time(),queue))
    for field,value in [('eligible_payload',True),('slots',2),('action','W2')]:
        ok('skip_'+field,not a.warranted(t,active,ref,time.time(),dict(queue,**{field:value})))
    ok('old_trial',not a.warranted(t,active,ref,time.time()+120,queue))
    ok('only_two_direct',not a.warranted(t,{k:dict(v,execution='MPS' if k=='U1' else v['execution']) for k,v in active.items()},ref,time.time(),queue))
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        d=Path(tmp);gate=d/'gate'
        permit=dict(pid=a.OBSERVER,mode='pass',ticket=t['key'],candidate='O1',reason='baseline_incomplete')
        with patch.object(a,'GATE',gate),patch.object(a,'AREA',d),patch.object(a.g,'outstanding',return_value=[t]),patch.object(a,'roster',return_value=({},{})) as mocked:
            for why in ['no_consistent_advantage','safety_release','stale_or_changed','priority_or_outside_scope','changed_ticket']:
                a.lease_once(t,ref,dict(permit,reason=why),None,[])
                ok(why+'_not_overridden',not gate.exists())
            with gate.open('a') as incumbent:
                fcntl.flock(incumbent,fcntl.LOCK_EX)
                a.lease_once(t,ref,permit,None,[])
                ok('already_taken',not mocked.called)
            a.lease_once(t,ref,permit,None,[])
            ok('free_window',mocked.call_count==1)
            with gate.open('a') as confirm:
                fcntl.flock(confirm,fcntl.LOCK_EX|fcntl.LOCK_NB);ok('no_leaked_lock',True)
    result=dict(at=now(),script=sha(a.__file__),tests=tests,real_six_rate=a.effort(b),real_five_reference=a.effort(survivors),
            synthetic_repeated_five_blocks=True,no_real_gate_used=True,signals=0)
    write(a.OUT/'width-checks.json',result)
    print(len(tests),'cases',flush=True)
if __name__=='__main__':main()
