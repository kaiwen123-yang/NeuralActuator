"""Disposable CPU-only dispatch simulation with original scripts as byte references.
Does not run a trainer, write live state or create an experiment receipt.
"""
import os,sys,tempfile,unittest,contextlib,shutil,io
from pathlib import Path
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server96'))
from common import KIT,ROOT,SRC,REV,JOBS,PARENTS,read,write,sha
import queue96 as queue

class Lifecycle(unittest.TestCase):
    def trial(self,code,fail=False):
        parent=PARENTS[code];job=JOBS[code][0];pjob=JOBS[parent][0]
        data=read(KIT/'reports/server96/r0/jobs.json')
        with tempfile.TemporaryDirectory(prefix='relay-unit-') as folder,contextlib.ExitStack() as stack:
            r=Path(folder);state=r/'state';reports=r/'reports';runs=r/'runs'
            for d in (state/'jobs',runs,reports/'r0'):d.mkdir(parents=True)
            write(reports/'r0/jobs.json',data);(reports/'r0/files.tsv').write_text('fixture')
            (state/'freeze.txt').write_text('fixture')
            write(state/'gate.json',dict(jobs=sha(reports/'r0/jobs.json'),source=sha(reports/'r0/files.tsv')))
            for k in ('weight_all','force_sensor'):write(state/(k+'.diagnostic.json'),dict(status='passed'))
            original=runs/'fixture-parent'/'code/NeuralActuator'/data[code]['settings']['resume_from']
            original.parent.mkdir(parents=True);original.write_bytes(b'fixture, not a model')
            write(state/'jobs'/(parent+'.json'),dict(run_id='fixture-parent',job=pjob,training_verified=True,
                status='complete',training_exit_code=0,checkpoint_file=str(original.relative_to(runs/'fixture-parent')),checkpoint_sha256=sha(original)))
            trace=[]
            def audit(p):
                p.mkdir();shutil.copyfile(reports/'r0/files.tsv',p/'files.tsv');return data
            def checkout(cmd,**kw):
                self.assertEqual(cmd[-1],REV)
                path=Path(cmd[-2])/'NeuralActuator'
                for name in ('configs/'+job+'.yaml','scripts/train_'+job+'.sh'):
                    (path/name).parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(SRC/name,path/name)
            def train(cmd,cwd,dest):
                self.assertEqual(cmd,['bash','scripts/train_'+job+'.sh','0'])
                self.assertEqual(sha(cwd/data[code]['settings']['resume_from']),sha(original))
                trace.append('train')
                return dict(exit_code=1 if fail else 0,elapsed_s=1,peaks={},at='fixture')
            def validate(run,out,m,item):
                self.assertEqual(m['parent_checkpoint_sha256'],sha(original))
                self.assertEqual(m['parent_run_id'],'fixture-parent')
                self.assertEqual(m['training_exit_code'],0)
                m.update(checkpoint_sha256='fixture',training_verified=True)
                return Path('fixture')
            def evaluate(jobname,src,ck,h,tag,raw,out,observer):
                self.assertEqual(jobname,job);self.assertEqual(observer,train)
                trace.append(tag);return {}
            observer=mock.Mock();observer.code=code;observer.metadata.return_value={};observer.observe=train
            for key,val in dict(ROOT=r,STATE=state,PUBLIC=reports,audit=audit,git=lambda *a:'fixture',
                                evaluate=evaluate,validate=validate,source_ok=lambda src:None,check_free=lambda:{}).items():
                stack.enter_context(mock.patch.object(queue,key,val))
            stack.enter_context(mock.patch.object(queue,'sp',mock.Mock(run=checkout)))
            stack.enter_context(mock.patch.object(queue,'wait_idle',side_effect=AssertionError('serial gate reached')))
            with contextlib.redirect_stdout(io.StringIO()):
                result=queue.schedule(only=code,successor=observer)
            self.assertEqual(result,2 if fail else 0)
            expected=['train'] if fail else (['train','ema','raw'] if code=='W3' else ['train','raw','ema'])
            self.assertEqual(trace,expected)
            self.assertFalse((reports/'server_queue_exit.json').exists())
            final=read(state/'jobs'/(code+'.json'))
            self.assertEqual(final['status'],'failed' if fail else 'complete')
            with self.assertRaises(FileExistsError):queue.schedule(only=code,successor=observer)
    def test_p2(self):self.trial('P2')
    def test_p3(self):self.trial('P3')
    def test_w2(self):self.trial('W2')
    def test_w3(self):self.trial('W3')
    def test_no_evaluation_after_failure(self):self.trial('P2',True)

if __name__=='__main__':unittest.main()
