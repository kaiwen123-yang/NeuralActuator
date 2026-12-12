"""Exercise Linux notifications and the real worker gate without starting CUDA."""
from pathlib import Path
import os,sys,unittest,tempfile,select,subprocess as sp,contextlib
from unittest import mock
from test_fill import scenario
import fill_dispatch as controller
import fill_runtime as rt
import fill_worker as worker
import fill_policy as fp
from common import write,read
class Flow(unittest.TestCase):
    def setUp(self):
        x=tempfile.TemporaryDirectory();self.addCleanup(x.cleanup)
        self.tmp=Path(x.name)
        self.stack=contextlib.ExitStack();self.addCleanup(self.stack.close)
        for mod,key in ((controller,'STATE'),(rt,'STATE'),(rt,'AREA'),(rt,'PUB'),(controller,'ROOT')):
            folder=self.tmp/key;folder.mkdir(exist_ok=True)
            self.patch(mod,key,folder)
        for d in (rt.STATE/'jobs',rt.AREA/'events',rt.AREA/'probes',rt.AREA/'tickets'):d.mkdir()
    def patch(self,o,k,v):self.stack.enter_context(mock.patch.object(o,k,v))
    def test_worker_preflight_zero_side_effects(self):
        t=dict(action='S1',key='t',git=rt.REVISION,parent_pid=os.getppid(),skip=[],floor=0)
        write(rt.AREA/'tickets/t.json',t)
        stub=mock.Mock(side_effect=rt.psutil.NoSuchProcess(1))
        self.patch(rt,'observe_plan',stub)
        self.assertEqual(worker.entry('t'),75)
        self.assertEqual(list((rt.AREA/'probes').iterdir()),[])
    def test_process_exit(self):
        d=controller.Dispatcher()
        p=sp.Popen([sys.executable,'-B','-c','pass'])
        fd=controller.pidfd(p.pid)
        d.workers['O1']=(p,fd,dict(key='check'))
        self.assertEqual(d.waiting(),['O1'])
        d.wait_event();d.harvest()
        self.assertFalse(d.workers);self.assertEqual(d.skip,{'O1'})
        os.close(d.ch.fd)
    def test_allocation_and_recheck(self):
        d=controller.Dispatcher()
        d.workers['S1']=(None,0,dict(key='t'))
        self.assertEqual(d.waiting(),['S1'])
        write(rt.AREA/'events/t.allocated',dict(at='test'))
        d.wait_event()
        self.assertFalse(d.waiting())
        os.close(d.ch.fd)
    def test_training_then_eval(self):
        tasks,h,u,w=scenario(['F1','F2'])
        self.patch(rt,'current',lambda:dict(tasks));self.patch(rt,'identify',lambda _:dict(u))
        self.patch(rt,'guard_master',lambda:None);self.patch(rt,'check_free',lambda:h)
        self.patch(rt,'procs',lambda:{i:1 for i in range(len(u))})
        tasks['S1']=dict(status='training',allocation_fraction=.28,git=rt.REVISION)
        self.assertEqual(len(rt.before_launch('S1',.28)),4)
        u['S1']=27500
        with self.assertRaises(ValueError):rt.before_launch('S1',.28)
        u.pop('S1');h['free_mib']-=5000
        with self.assertRaises(ValueError):rt.before_launch('S1',.28)
    def test_roster_and_probe_separation(self):
        f=self.tmp/'group.json';write(f,dict(codes=['F1'],slots=5,fractions={'F1':.14}))
        self.patch(rt,'ROSTER',f);self.patch(rt,'roster',lambda:read(f))
        write(rt.AREA/'enabled.json',dict(git=rt.REVISION))
        folder=rt.AREA/'probes/t';folder.mkdir()
        self.patch(rt,'ROOT',self.tmp)
        rt.register('S1',folder)
        self.assertFalse((rt.STATE/'jobs/S1.json').exists())
        self.assertFalse(read(rt.STATE/'jobs/diagnostics/S1.json')['formal'])
        rt.register('S1')
        self.assertEqual(read(f),dict(codes=['F1','diagnostics/S1','S1'],slots=5,fractions={'F1':.14}))
    def test_no_reuse_after_failure(self):
        d=controller.Dispatcher()
        class Exited:
            def poll(self):return 2
            def wait(self):return 2
        d.workers['X1']=(Exited(),os.open('/dev/null',os.O_RDONLY),dict(key='x'))
        d.harvest()
        self.assertIn('X1',d.skip)
        with self.assertRaises(ValueError):d.launch(dict(action='X1'))
        os.close(d.ch.fd)
    def test_only_approved_families(self):
        from queue96 import schedule
        for code in ('S1','F1','W1','M1','W2','P2',None):
            with self.assertRaises(ValueError):schedule(only=code,backfill=mock.Mock(code=code))
if __name__=='__main__':unittest.main()
