"""Isolated CPU-only throughput and Linux lock tests. No real tickets or launches."""
from common import *
import tempfile,fcntl,select,time
from unittest.mock import patch
import mix_gate as g
from mix_policy import block,decide,rate,full
from signals96 import Changes,CLOSE,MOVED

def test():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']==''
    passed=[]
    cfg=dict(batch_size=16,sim_step_size=4,rollout_steps=320,eval_interval=100,val_interval=10)
    def points(speed=1):
        return {i:{'Loss/Train_Total':1.,'Loss/Val_Total':1.,'Test/Max_deg':1.,
                   'time':1+(i*9+100*((i+99)//100))/speed} for i in range(201)}
    assert block(points(),200,cfg,1)==360
    assert block(points(),200,cfg,1100) is None
    assert block(points(),200,dict(cfg,curriculum_epochs=[150],curriculum_steps=[256]),1) is None
    bad=points()
    del bad[100]['Test/Max_deg']
    assert block(bad,200,cfg,1) is None
    assert block({i:v for i,v in points().items() if i!=100},100,cfg,1) is None
    passed+=['full_cycles_including_tests','reject_pre_transition','reject_window_change','reject_missing_test']
    for n in (5,6):
        codes=['W1','F1','U2','U1','F2','P1'][:n]
        old={c:rate(c,points(),cfg,1) for c in codes}
        low={c:rate(c,points(1.4),cfg,1) for c in codes[:-1]}
        slower={c:rate(c,points(1.1),cfg,1) for c in codes[:-1]}
        origin=dict.fromkeys(low,0)
        assert full(old) and decide('P2',old,low,origin)[0]=='hold'
        assert decide('P2',old,slower,origin)[0]=='pass'
        assert decide('P2',old,{c:dict(v,hourly=[504,None]) for c,v in low.items()},origin)[0]=='measure'
        assert decide('P2',old,{c:dict(v,hourly=[504,360]) for c,v in low.items()},origin)[0]=='pass'
        assert decide('P2',old,{c:dict(v,epoch=2000) for c,v in low.items()},origin)[0]=='pass'
        assert decide('P2',old,{c:dict(v,run='other') for c,v in low.items()},origin)[0]=='pass'
        for a in ['S1','W2','W3','replay','R2-M']:
            assert decide(a,old,low,origin)[0]=='pass'
        passed.append(str(n)+'_to_'+str(n-1)+'_rates_identity_priority_and_cap')
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
        d=Path(temp)
        for sub in ['tickets','events','jobs','pub','state','state/jobs']:(d/sub).mkdir()
        file=d/'fake.lock'
        with file.open('a') as owner, file.open('a') as guest:
            primary=g.Lease(owner);secondary=g.Lease(guest)
            with patch.object(g,'PUB',d/'pub'),patch.object(g,'STATE',d/'state'),patch.object(g.rt,'AREA',d):
                client=g.Throughput(primary,10101)
                try:
                    primary.arm()
                    assert primary.locked
                    secondary.arm()
                    assert not secondary.locked
                    ticket=dict(parent_pid=10101,key='simulation',controller_commit=g.CTRL,
                                action='P2',fraction=.06,floor=0,skip=[])
                    write(d/'tickets/simulation.json',ticket)
                    assert select.select([client.ch.fd],[],[],1)[0] and list(client.ch.take())
                    assert g.outstanding(d)==[ticket]
                    client.baseline=old
                    fake={k:dict(v,ts=time.time()) for k,v in low.items()}
                    match=dict(action='P2',fraction=.06,owners=list(low))
                    with patch.object(g,'sample',return_value=fake),patch.object(g.rt,'observe_plan',return_value=match):
                        client.candidate(ticket,{},False)
                        assert primary.locked and read(d/'pub/feedback.json')['mode']=='hold'
                        match['action']='S1'
                        client.candidate(ticket,{},False)
                        assert not primary.locked and read(d/'pub/feedback.json')['mode']=='pass'
                    secondary.arm()
                    assert secondary.locked
                    secondary.release()
                    write(d/'events/simulation.allocated',{})
                    assert not g.outstanding(d)
                    primary.arm()
                    client.candidate(dict(ticket,action='S1'),{},False)
                    assert not primary.locked
                    passed+=['inotify_private_ticket','lock_exclusion','eligible_hold','priority_change_release','handoff','S1_no_sampling']
                finally:os.close(client.ch.fd)
        code="import sys,fcntl,os;f=open(sys.argv[1],'a');fcntl.flock(f,fcntl.LOCK_EX);os._exit(17)"
        assert sp.run([sys.executable,'-B','-c',code,str(file)]).returncode==17
        with file.open('a') as h:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        passed.append('kernel_unlock_on_exit')
    print('PASS',len(passed))
    return passed

if __name__=='__main__':
    tests=test()
    if sys.argv[1:]==['check']:
        owner=g.check()
        assert not g.outstanding(g.rt.AREA)
        active={c:m for c,m in g.rt.current().items() if m['status']=='training'}
        snap=g.sample(active,read(PUBLIC/'r0/jobs.json'),g.FIRST)
        assert set(snap)==set(g.PRESET) and all(v and v['hourly'][0] for v in snap.values())
        print(snap)
        write(g.PUB/'checks.json',dict(at=now(),git=g.HERE_GIT,controller=owner,isolated=tests,
            read_only_training_observation=snap,source=REV,gpu_work=False))
