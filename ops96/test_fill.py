"""Counterfactual scheduling with no live state writes or CUDA initialization."""
import copy,itertools,unittest,sys,tempfile,os,contextlib,shutil
from pathlib import Path
from unittest import mock
from fill_policy import *
def scenario(released=()):
    # NVML observation 2026-12-12 10:50 Beijing. Only hypothetical departures.
    used=dict(W1=29526,F1=14326,F2=13822,U1=9930,U2=9932,P1=6516)
    hw=dict(gpu='NVIDIA RTX PRO 6000',total_mib=97887,free_mib=13129.44+sum(used[k] for k in released),
        memory_max=120*2**30,anon_mib=34000,disk_free_gib=310,cpu_max='2500000 100000')
    tasks={c:dict(run_id=n,status='training',code=c,training_exit_code=None) for c,n in SIX.items()}
    tasks['S1']=dict(status='failed',training_exit_code=1,run_id='old')
    for k in released:
        used.pop(k)
        tasks[k].update(status='evaluating' if k=='W1' else 'complete',training_exit_code=0,
           training_verified=True,selection_rule='best_test',checkpoint_sha256='example')
    return tasks,hw,used,'W1' in released
class Rules(unittest.TestCase):
    def test_busy(self):
        self.assertIsNone(plan(*scenario(),False)['action'])
        for k in ('F1','F2','U1','U2'):self.assertIsNone(plan(*scenario([k]),False)['action'])
    def test_w_replay(self):
        self.assertEqual(plan(*scenario(['W1']),False)['action'],'replay')
        self.assertEqual(plan(*scenario(['W1']),True)['action'],'S1')
    def test_full_matrix(self):
        for n in (0,1,2,3,4,5):
            for closed in itertools.combinations(SIX,n):
                args=scenario(closed)
                for replay in (True,False):
                    event=plan(*args,replay)
                    if event['action']:
                        self.assertGreaterEqual(event['slots'],1)
                        self.assertGreaterEqual(event['available_mib']-event['cost_mib'],RESERVE)
                        if event['action']=='S1':self.assertIn(event['fraction'],S_POOLS)
    def test_pair(self):
        for pair,q in [(('F1','F2'),.28),(('F1','U2'),.24),(('F2','U1'),.23),(('U1','U2'),.195)]:
            p=plan(*scenario(pair),True);self.assertEqual((p['action'],p['fraction']),('S1',q))
    def test_peak_held_for_evaluation(self):
        tasks,hw,used,w=scenario(['F1','F2'])
        tasks['F2']['status']='evaluating'
        self.assertIsNone(plan(tasks,hw,used,w,False)['action'])
    def test_one_more_relay(self):
        tasks,hw,used,w=scenario(['W1','U2'])
        a=plan(tasks,hw,used,w,True)
        self.assertEqual(a['fraction'],.22)
        tasks['S1']=dict(status='training',allocation_fraction=a['fraction'])
        used['S1']=a['cost_mib'];hw['free_mib']-=used['S1']
        self.assertEqual(plan(tasks,hw,used,w,True,s_pending=False)['action'],'W2')
    def test_guards(self):
        t,h,u,w=scenario(['F1','F2'])
        for f,v in [('free_mib',30000),('anon_mib',70000),('disk_free_gib',40)]:
            self.assertIsNone(plan(t,dict(h,**{f:v}),u,w,True)['action'])
        with self.assertRaises(ValueError):plan(t,h,dict(u,foreign=100),w,False)
        t['W1']['run_id']='new'
        with self.assertRaises(ValueError):plan(t,h,u,w,True)
    def test_low_pool_oom_must_wait(self):
        self.assertIsNone(plan(*scenario(['U1','U2']),False,floor=.23)['action'])
    def test_recycle_P(self):
        self.assertEqual(plan(*scenario(['P1']),False)['action'],'P2')
        t,h,u,w=scenario(['P1']);t['P1']['training_verified']=False
        self.assertIsNone(plan(t,h,u,w,False)['action'])
    def test_roots_only_after_s1(self):
        self.assertEqual(plan(*scenario(['F2']),False,s_pending=False)['action'],'O1')
        self.assertIsNone(plan(*scenario(['F2']),False,s_pending=True)['action'])
    def test_cannot_start_without_parent(self):
        t,h,u,w=scenario(['F2'])
        self.assertIsNone(plan(t,h,u,w,False,skip=['O1','X1'],s_pending=False)['action'])
    def test_serial_ownership(self):
        t,h,u,w=scenario(['W1'])
        self.assertIsNone(plan(t,h,u,False,False)['action'])
if __name__=='__main__':unittest.main()
