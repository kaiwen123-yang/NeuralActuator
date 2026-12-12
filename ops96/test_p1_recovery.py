"""CPU-only checks for the one approved P1 replacement. No training or state writes."""
import unittest,sys
from unittest import mock
from test_fill import scenario
from fill_policy import budget,plan,SIX,RESERVE
from common import read,PUBLIC
from slot_probe import schedule
import queue96
class Qualification(unittest.TestCase):
    def setUp(self):
        tasks,hw,used,_=scenario(['P1'])
        tasks['P1'].update(status='failed',nan_abort=True,training_exit_code=1,training_verified=False,checkpoint_sha256=None)
        hw['free_mib']=19634;used.update(F1=14330,U1=9934,U2=9936)
        self.tasks=tasks;self.hw=hw;self.used=used
    def choose(self,**kw):
        return plan(self.tasks,self.hw,self.used,False,False,owned=True,p1_retry=True,**kw)
    def test_capacity(self):
        p=self.choose()
        self.assertEqual((p['action'],p['fraction'],p['available_mib']),('P1',.06,19275))
        self.assertGreaterEqual(p['available_mib']-p['cost_mib'],RESERVE)
    def test_guard(self):
        self.assertIsNone(self.choose(skip=['P1'])['action'])
        self.hw['free_mib']=18800
        self.assertIsNone(self.choose()['action'])
    def test_no_second_attempt(self):
        p=self.tasks['P1']
        p.update(restart_of=SIX['P1'],seed=2,run_id='P1-franka_lift_hold-test',execution='CUDA',allocation_fraction=.06,
                 initialization='fresh_original_seed',mujoco='3.10.0',mjx='3.10.0')
        self.assertIsNone(self.choose()['action'])
        p.update(status='training',training_exit_code=None)
        self.assertEqual(self.choose()['slots'],0)
        p.update(seed=5)
        with self.assertRaises(ValueError):self.choose()
    def test_registration_gap(self):
        self.tasks.pop('P1')
        self.assertEqual(budget(self.tasks,self.hw,self.used,False,launching='P1')['slots'],1)
    def test_parameters(self):
        cfg=read(PUBLIC/'r0/jobs.json')['P1']['settings']
        self.assertEqual(schedule('P1',cfg),{128:50})
        with self.assertRaises(AssertionError):schedule('P1',dict(cfg,seed=3))
    def test_scope(self):
        with self.assertRaises(ValueError):queue96.schedule(only='W1',p1_retry=mock.Mock(code='W1'))
        with self.assertRaises(ValueError):queue96.schedule(only='P1',p1_retry=mock.Mock(code='P1'),s1_retry=True)
if __name__=='__main__':unittest.main()
