"""Temporary-fixture tests of the D54 3.10 handover. No GPU or live writes."""
from pathlib import Path
import contextlib,io,tempfile,shutil,unittest,os,sys
from unittest import mock
import future_env as fu
import fill_runtime as rt
import fill_dispatch as fd
from fill_policy import plan
from test_fill import scenario
from common import KIT,read,write,sha,SRC,REV
from slot_probe import schedule as stages
import queue96 as q
class Route(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.tmp=Path(tmp.name)
        self.stack=contextlib.ExitStack();self.addCleanup(self.stack.close)
        for name in ('state/jobs','reports/r0','runs','area/events'):(self.tmp/name).mkdir(parents=True)
        self.state=self.tmp/'state';self.public=self.tmp/'reports'
        self.cfg=read(KIT/'reports/server96/r0/jobs.json')
        write(self.public/'r0/jobs.json',self.cfg)
        self.freeze=self.tmp/'area/dependencies.txt';self.freeze.write_text('fixture-310')
        for mod in (fu,rt,fd,q):
            for name,val in dict(STATE=self.state,ROOT=self.tmp,PUBLIC=self.public,AREA=self.tmp/'area').items():
                if hasattr(mod,name):self.patch(mod,name,val)
        self.patch(fu,'FREEZE',self.freeze);self.patch(fu,'DIGEST',sha(self.freeze))
        self.patch(rt,'PUB',self.public/'dispatch')
        self.patch(fu,'RECEIPTS',self.public/'migration')
        write(self.state/'jobs/S1.json',dict(code='S1',status='failed',run_id=fu.OLD))
    def patch(self,mod,name,val):
        self.stack.enter_context(mock.patch.object(mod,name,val))
    def test_ten_future_jobs(self):
        self.assertEqual(len(fu.FUTURE),10)
        for c in fu.FUTURE:
            env=fu.worker_env(c)
            self.assertEqual(env['PYTHONPATH'].split(':')[0],str(fu.OVERLAY))
            self.assertEqual(env['NA96_EXPECTED_MJX'],'3.10.0')
            self.assertIn('/bootstrap-cache/'+c,env['JAX_COMPILATION_CACHE_DIR'])
        self.assertNotIn(str(fu.OVERLAY),fu.worker_env('replay')['PYTHONPATH'])
        for c in (*[v for v in fu.SIX if v!='P1'],'external-M'):
            with self.assertRaises(ValueError):fu.worker_env(c)
    def test_legacy_cannot_claim(self):
        fu.reserve_all();fu.ownership()
        self.assertEqual(set(rt.current()),{'S1'})
        for c in fu.RESERVED:
            p=self.state/'jobs'/(c+'.json')
            self.assertTrue(p.is_file());self.assertEqual(read(p)['status'],'pending')
            self.assertFalse((self.public/'r2'/c/'manifest.json').exists())
        self.assertEqual(rt.manifest('S1')['run_id'],fu.OLD)
        with self.assertRaises(ValueError):fu.reserve_all()
    def test_reject_wrong_solver(self):
        fu.reserve_all()
        write(self.state/'jobs/W3.json',dict(fu.reservation('W3'),mjx='3.17.0'))
        with self.assertRaises(ValueError):fu.ownership()
        with self.assertRaises(ValueError):fu.require_pending('W3')
    def test_wrong_path(self):
        env=dict(fu.worker_env('P2'),PYTHONPATH=str(KIT))
        with self.assertRaises(ValueError):fu.validate_context('P2',env)
    def test_post_master_idle(self):
        tasks,hw,used,_=scenario(list(fu.SIX))
        tasks['W1']['status']='complete'
        self.assertFalse(plan(tasks,hw,used,False,False)['action'])
        self.assertEqual(plan(tasks,hw,used,False,False,owned=True)['action'],'S1')
        self.assertEqual(plan(tasks,hw,used,False,False,owned=True,s_pending=False)['action'],'W2')
        self.assertEqual(plan(tasks,hw,used,False,False,owned=True,floor=.36)['fraction'],.36)
    def test_w1_evaluation_lock(self):
        tasks,hw,used,_=scenario(['W1','F1'])
        self.assertIsNone(plan(tasks,hw,used,False,False,owned=True)['action'])
    def test_all_probe_shapes(self):
        import yaml
        for c in fu.RESERVED:
            cfg=yaml.safe_load((SRC/'configs'/(self.cfg[c]['job']+'.yaml')).read_text())
            windows=list(dict.fromkeys(cfg.get('curriculum_steps',[])+[cfg['rollout_steps']]))
            self.assertEqual(list(stages(c,cfg)),windows)
            self.assertEqual(bool(cfg.get('skip_nonfinite_updates')),c[0]!='P')
            self.assertNotIn('--seed',(SRC/'scripts'/('train_'+self.cfg[c]['job']+'.sh')).read_text())
    def test_joined_exit_not_legacy(self):
        fu.reserve_all()
        (self.state/'queue.exit').write_text('2')
        d=fd.Dispatcher()
        try:
            d.skip.update(('P1','S1'))
            self.assertFalse(d.finish_if_settled())
            self.assertFalse((self.state/'backfill310.finished').exists())
            for c in fu.SIX:write(self.state/'jobs'/(c+'.json'),dict(status='complete'))
            d.skip.update(fu.RESERVED)
            with contextlib.redirect_stdout(io.StringIO()):self.assertTrue(d.finish_if_settled())
            self.assertEqual(read(self.public/'dispatch/status.json')['stage'],'ended')
            result=read(self.state/'backfill310.finished')
            self.assertEqual(result['verified'],6)
            self.assertEqual(result['statuses']['S1'],'retry_held')
        finally:os.close(d.ch.fd)
    def test_queue_consumes_only_owned_reservation(self):
        fu.reserve_all()
        state=self.state;pub=self.public;items=self.cfg
        (state/'freeze.txt').write_text('fixture-317')
        (pub/'r0/files.tsv').write_text('fixture')
        write(state/'gate.json',dict(jobs=sha(pub/'r0/jobs.json'),source=sha(pub/'r0/files.tsv')))
        for job in ('weight_all','force_sensor'):write(state/(job+'.diagnostic.json'),dict(status='passed'))
        def audit(p):
            p.mkdir();shutil.copyfile(pub/'r0/files.tsv',p/'files.tsv');return items
        def checkout(cmd,**kw):
            self.assertEqual(cmd[-1],REV)
            src=Path(cmd[-2])/'NeuralActuator'
            for name in ('scripts/train_so101_weight.sh','configs/so101_weight.yaml'):
                (src/name).parent.mkdir(parents=True);shutil.copyfile(SRC/name,src/name)
        seen=[]
        def train(cmd,cwd,dest):
            self.assertEqual(cmd,['bash','scripts/train_so101_weight.sh','0'])
            self.assertEqual((dest/'dependencies.txt').read_text(),'fixture-310')
            self.assertEqual(read(state/'jobs/O1.json')['environment_sha256'],sha(self.freeze))
            seen.append('train')
            return dict(exit_code=1,elapsed_s=0,peaks={},at='fixture')
        for k,v in dict(audit=audit,source_ok=lambda *a:None,check_free=lambda:{},sp=mock.Mock(run=checkout)).items():self.patch(q,k,v)
        obj=mock.Mock(code='O1');obj.metadata.return_value=dict(mjx='3.10.0',mujoco='3.10.0',environment_sha256=sha(self.freeze));obj.observe=train
        with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(q.schedule(only='O1',future_worker=obj),2)
        self.assertEqual(seen,['train']);fu.ownership()
        self.assertEqual((state/'freeze.txt').read_text(),'fixture-317')
        self.assertFalse((pub/'server_queue_exit.json').exists())
        with self.assertRaises(ValueError):q.schedule(only='O1',future_worker=obj)
if __name__=='__main__':unittest.main()
