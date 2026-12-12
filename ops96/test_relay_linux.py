"""Exercise the Linux event path with synthetic manifests only, no formal artifacts."""
from pathlib import Path
import sys,tempfile,unittest,os,threading,time
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server96'))
import relay
from common import read,write
import queue96

class Lifecycle(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        root=Path(t.name)
        for name in ('ROOT','PUBLIC','STATE','PUB','LOCAL'):
            x=root/name;x.mkdir()
            patch=mock.patch.object(relay,name,x);patch.start();self.addCleanup(patch.stop)
        (relay.STATE/'jobs').mkdir()
        (relay.ROOT/'logs').mkdir()
        items=read(relay.KIT/'reports/server96/r0/jobs.json')
        write(relay.STATE/'gate.json',dict(source='ok'))
        for name,value in [('audit',items),('sha','ok'),('git','test'),('ids',{'W1':1,'P1':2}),('validate_kit',(items,{k:{} for k in relay.PRED}))]:
            p=mock.patch.object(relay,name,return_value=value);p.start();self.addCleanup(p.stop)
        self.env=mock.patch.dict(os.environ,RELAY_EXPECTED_RUN='original');self.env.start();self.addCleanup(self.env.stop)
        self.put('W1','training');self.put('P1','training')
    def put(self,c,status):
        write(relay.STATE/'jobs'/(c+'.json'),dict(status=status,run_id='original',code=c,
          training_verified=status in ('complete','evaluating'),training_exit_code=0 if status!='training' else None,
          selection_rule='best_test',checkpoint_sha256='test'))
    def test_event_order(self):
        launched=[]
        class Runner:
            def __init__(other,cmd,**kwargs):
                other.code=cmd[-1];launched.append(other.code)
            def wait(other):self.put(other.code,'complete');return 0
        with mock.patch.object(relay,'conditions'),mock.patch.object(relay.sp,'Popen',Runner):
            thread=threading.Thread(target=relay.monitor,args=('P',),daemon=True)
            thread.start()
            for _ in range(200):
                if (relay.PUB/'P-monitor.json').is_file():break
                time.sleep(.01)
            self.assertEqual(launched,[])
            self.put('P1','complete')
            thread.join(5)
            self.assertFalse(thread.is_alive());self.assertEqual(launched,['P2','P3'])
            self.assertFalse((relay.STATE/'queue.exit').exists())
    def test_no_new_claim_if_advanced(self):
        self.put('W1','complete');self.put('P1','complete')
        with mock.patch.object(relay.sp,'Popen') as p:
            relay.monitor('P');p.assert_not_called()
    def test_waiter_handles_parent_failure(self):
        self.put('P1','failed')
        with mock.patch.object(relay.sp,'Popen') as p:
            relay.monitor('P');p.assert_not_called()
            self.assertFalse((relay.STATE/'jobs/P2.json').exists())
    def test_no_duplicate(self):
        self.put('P2','training');self.put('P1','complete')
        with mock.patch.object(relay.sp,'Popen') as p:
            relay.monitor('P');p.assert_not_called()
    def test_cannot_claim_motor_or_unrelated(self):
        for c in ('S1','O1','F1','P1','W1','W4','M1',None):
            with self.assertRaises(ValueError):queue96.schedule(only=c,successor=object())
    def test_insufficient_peers(self):
        self.put('P1','complete')
        with mock.patch.object(relay,'conditions',side_effect=ValueError('busy')),mock.patch.object(relay.sp,'Popen') as p:
            relay.monitor('P');p.assert_not_called()
            self.assertFalse((relay.STATE/'jobs/P2.json').exists())
    def test_w1_precheck_failure_keeps_child_pending(self):
        self.put('W1','evaluating')
        with mock.patch.object(relay,'conditions'),mock.patch.object(relay,'evaluate_waiting_w1',side_effect=ValueError('bad replay')),mock.patch.object(relay.sp,'Popen') as p:
            with self.assertRaises(ValueError):relay.monitor('W')
            p.assert_not_called()
            self.assertFalse((relay.STATE/'jobs/W2.json').exists())
    def test_admission_lock_released_only_after_allocation(self):
        with tempfile.TemporaryDirectory() as d:
            code='P2';slot=relay.Slot.__new__(relay.Slot)
            slot.kind='P';slot.code=code;slot.profile=relay.PROFILES['P']
            slot.items={code:dict(settings={'resume_from':'parent.pkl'})}
            slot.prev={'checkpoint_sha256':'ok'}
            slot.handle=(Path(d)/'lock').open('a')
            self.addCleanup(slot.handle.close)
            cmd=['bash','scripts/train_franka_lift_hold_ft1.sh','0']
            def observe(*args,admission=None):
                self.assertFalse(slot.handle.closed)
                admission(set());self.assertFalse(slot.handle.closed)
                admission({42});self.assertTrue(slot.handle.closed)
                return 11
            with mock.patch.object(relay,'get',return_value=dict(status='training',training_path='a',job='franka_lift_hold_ft1',run_id='mock')),mock.patch.object(relay,'read',return_value={}),mock.patch.object(relay,'resolved'),mock.patch.object(relay,'observe_new',side_effect=observe):
                self.assertEqual(slot.observe(cmd,relay.ROOT/'a',Path(d)),11)
    def test_fallback_after_group_exit(self):
        self.put('P1','complete')
        (relay.STATE/'queue.exit').write_text('2')
        with mock.patch.object(relay.sp,'Popen') as p:
            relay.monitor('P');p.assert_not_called()
            self.assertFalse((relay.STATE/'jobs/P2.json').exists())
    def test_no_shutdown_with_clients(self):
        (relay.STATE/'expanded-formal-01.exit').write_text('1')
        s=relay.STATE/'nvidia-cuda-mps-control.pid';s.write_text('100')
        with mock.patch.object(relay,'read',return_value=dict(coordinator=0,pipe=str(relay.STATE))),mock.patch.object(relay.psutil,'pid_exists',return_value=False),mock.patch.object(relay,'resolved'),mock.patch.object(relay,'servers',return_value={1}),mock.patch.object(relay,'clients',return_value={2}),mock.patch.object(relay,'control') as c:
            relay.retire_if_orphaned();c.assert_not_called()
    def test_invalid_parent_identity(self):
        self.put('P1','complete')
        with mock.patch.dict(os.environ,RELAY_EXPECTED_RUN='different'),self.assertRaises(ValueError):
            relay.monitor('P')
    def test_no_service_action_on_running_owner(self):
        with mock.patch.object(relay,'read',return_value={'coordinator':os.getpid()}),mock.patch.object(relay,'control') as c:
            relay.retire_if_orphaned();c.assert_not_called()
if __name__=='__main__':unittest.main()
