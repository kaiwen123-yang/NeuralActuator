"""Read-only and temporary checks. The new U1 cannot be the old MPS client."""
import sys,unittest,os
from test_fill import scenario
from fill_policy import plan,budget,SIX
from common import read,PUBLIC,SRC
from slot_probe import schedule,seed_for
import yaml
class Recovery(unittest.TestCase):
    def setUp(self):
        self.t,self.h,self.u,_=scenario(['U1'])
        self.h['free_mib']=23047
        self.u.update(F1=14330,U2=9936)
        self.t['U1']=dict(run_id='U1-lift_hold-fresh',code='U1',status='training',seed=0,allocation_fraction=.094,
            execution='CUDA',initialization='fresh_original_seed',batch=16,max_epochs=100000,restart_of=SIX['U1'],mujoco='3.10.0',mjx='3.10.0')
        self.t['P1'].update(run_id='P1-franka_lift_hold-fresh',seed=2,allocation_fraction=.06,execution='CUDA',
            initialization='fresh_original_seed',restart_of=SIX['P1'],mujoco='3.10.0',mjx='3.10.0')
    def test_gap(self):
        del self.t['U1']
        s=budget(self.t,self.h,self.u,False,launching='U1')
        self.assertEqual((s['available_mib'],s['slots']),(22309,1))
    def test_running(self):
        self.u['U1']=9910
        self.h['free_mib']-=9910
        s=plan(self.t,self.h,self.u,False,False,owned=True)
        self.assertEqual((s['slots'],s['action'],s['available_mib']),(0,None,12083))
    def test_invalid(self):
        for k,v in [('seed',2),('initialization','resume'),('batch',12),('mjx','3.17.0'),('restart_of',None),('parent','W1')]:
            with self.assertRaises(ValueError):
                budget(dict(self.t,U1=dict(self.t['U1'],**{k:v})),self.h,self.u,False)
    def test_next_s1(self):
        self.u['U1']=9910;self.h['free_mib']-=9910
        for c in ('F1','F2'):
            self.t[c].update(status='complete',training_exit_code=0)
            self.h['free_mib']+=self.u.pop(c)
        self.assertEqual(plan(self.t,self.h,self.u,False,False,owned=True)['action'],'S1')
    def test_script_and_shapes(self):
        cfg=yaml.safe_load((SRC/'configs/lift_hold.yaml').read_text())
        self.assertEqual(list(schedule('U1',cfg)),[128,256,320])
        self.assertEqual(seed_for('U1',cfg),0)
        self.assertIn('--seed 0',(SRC/'scripts/train_lift_hold.sh').read_text())
        with self.assertRaises(AssertionError):schedule('U1',dict(cfg,seed=1))
if __name__=='__main__':unittest.main()
