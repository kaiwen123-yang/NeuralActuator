"""Admission and worker simulation. CPU only, separate temporary paths."""
from pathlib import Path
import os,sys,unittest,tempfile,contextlib,shutil,io
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server96'))
from s1_policy import SIX,reasons,check_updates
from common import KIT,SRC,REV,read,write,sha
import queue96 as q
class Policy(unittest.TestCase):
    def setUp(self):
        self.j={k:dict(run_id=v,status='complete',training_exit_code=0) for k,v in SIX.items()}
        self.hw=dict(gpu='NVIDIA RTX PRO 6000',total_mib=97887,free_mib=96780,memory_max=120*2**30,
                     disk_free_gib=90,cpu_max='2500000 100000',anon_mib=18000)
    def test_wait_for_all(self):
        for k in SIX:
            for stage in ('preparing','training','evaluating'):
                jobs={**self.j,k:dict(self.j[k],status=stage)}
                self.assertIn(k,reasons(jobs,True,set(),self.hw))
        self.assertEqual(reasons(self.j,True,set(),self.hw),[])
        self.assertTrue(reasons(self.j,False,set(),self.hw))
        self.assertTrue(reasons(self.j,True,{123},self.hw))
        self.assertTrue(reasons(self.j,True,set(),dict(self.hw,free_mib=13130)))
        self.assertTrue(reasons(dict(self.j,W2={'status':'preparing'}),True,set(),self.hw))
        with self.assertRaises(ValueError):reasons(dict(self.j,F2={'run_id':'changed'}),True,set(),self.hw)
    def test_windows(self):
        rows=[dict(window=h,step_before=i,step_after=i+1,batch=32,backend='gpu',x64=True,accepted=True,
                   grad_finite=True,finite=True,total_notfinite=0,nan_in_outputs=False,max_param_delta=.01)
              for i,h in enumerate([128,128,256,256,320,320])]
        check_updates(rows)
        for key,value in [('total_notfinite',1),('grad_finite',False),('max_param_delta',0),('backend','cpu'),('x64',False)]:
            with self.assertRaises(ValueError):check_updates(rows[:-1]+[dict(rows[-1],**{key:value})])
        with self.assertRaises(ValueError):check_updates(rows[:4])
    def trial(self,failure):
        with tempfile.TemporaryDirectory(prefix='s1-unit-') as t,contextlib.ExitStack() as c:
            root=Path(t);pub=root/'reports';state=root/'state';runs=root/'runs';runs.mkdir()
            item=read(KIT/'reports/server96/r0/jobs.json')
            write(pub/'r0/jobs.json',item)
            (pub/'r0/files.tsv').write_text('fixture')
            old=state/'jobs/S1.json'
            write(old,dict(run_id='previous',status='failed'))
            (state/'freeze.txt').write_text('original')
            write(state/'gate.json',dict(jobs=sha(pub/'r0/jobs.json'),source=sha(pub/'r0/files.tsv')))
            for k in ('weight_all','force_sensor'):write(state/(k+'.diagnostic.json'),dict(status='passed'))
            def audit(path):
                path.mkdir();shutil.copyfile(pub/'r0/files.tsv',path/'files.tsv');return item
            def checkout(cmd,**kw):
                self.assertEqual(cmd[-1],REV)
                src=Path(cmd[-2])/'NeuralActuator'
                for name in ('scripts/train_force_sensor.sh','configs/force_sensor.yaml'):
                    (src/name).parent.mkdir(parents=True)
                    shutil.copyfile(SRC/name,src/name)
            history=[]
            retry=mock.Mock();retry.code='S1';retry.freeze=root/'isolated.txt';retry.freeze.write_text('private')
            retry.metadata.return_value=dict(environment_sha256=sha(retry.freeze),restart_of='previous')
            def prior():
                self.assertEqual(read(old)['run_id'],'previous')
            def observe(cmd,cwd,dest):
                history.append('train')
                self.assertEqual(cmd,['bash','scripts/train_force_sensor.sh','0'])
                self.assertEqual((dest/'dependencies.txt').read_text(),'private')
                self.assertNotEqual(read(old)['run_id'],'previous')
                return dict(exit_code=int(failure),elapsed_s=1,peaks={},at='test')
            def validate(run,out,m,entry):
                self.assertIsNone(m['parent_checkpoint_sha256'])
                m.update(checkpoint_sha256='test',training_verified=True)
                return Path('test')
            def evaluate(job,src,ck,h,tag,raw,out,observer):
                self.assertEqual(observer,observe);history.append(tag);return {}
            retry.check=prior;retry.archive_previous=prior;retry.observe=observe
            for k,v in dict(ROOT=root,STATE=state,PUBLIC=pub,git=lambda *args:'test',source_ok=lambda path:None,
                 audit=audit,evaluate=evaluate,validate=validate,check_free=lambda:{},sp=mock.Mock(run=checkout),
                 wait_idle=mock.Mock(side_effect=ValueError('wrong lane'))).items():
                c.enter_context(mock.patch.object(q,k,v))
            with self.assertRaises(ValueError):q.schedule(only='F1',s1_retry=retry)
            with contextlib.redirect_stdout(io.StringIO()):rc=q.schedule(only='S1',s1_retry=retry)
            self.assertEqual(rc,2 if failure else 0)
            self.assertEqual(history,['train'] if failure else ['train','raw','ema'])
            self.assertEqual(read(old)['status'],'failed' if failure else 'complete')
            self.assertEqual((state/'freeze.txt').read_text(),'original')
            self.assertFalse((pub/'server_queue_exit.json').exists())
            with self.assertRaises(AssertionError):q.schedule(only='S1',s1_retry=retry)
    def test_restart(self):self.trial(False)
    def test_failure(self):self.trial(True)
if __name__=='__main__':unittest.main()
