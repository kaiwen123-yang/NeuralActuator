"""CPU-only lifecycle and checkout tests in isolated temporary roots."""
import tempfile,unittest,sys,json,shutil,copy
from pathlib import Path
from relay_policy import *

REF=Path(__file__).resolve().parents[1]/'reports/server96/r0/jobs.json'
class Policy(unittest.TestCase):
    def setUp(self):
        self.items=load(REF)
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name).resolve()
        self.public=self.root/'reports'
        self.hw=dict(gpu='NVIDIA RTX PRO 6000 Blackwell Server Edition',total_mib=97887,free_mib=19650,
                     disk_free_gib=329,memory_max=120*2**30,anon_mib=35000,cpu_max='2500000 100000')
    def parent(self,c):
        k=PRED[c];e=self.items[k];j=e['job']
        name=k+'-'+j+'-fixture'
        d=self.root/'runs'/name
        d.mkdir(parents=True)
        (d/'original.yaml').write_text('fixture')
        e['config_sha256']=digest(d/'original.yaml')
        (d/'exit.json').write_text('{"exit_code":0}')
        rel='code/NeuralActuator/outputs/'+j+'_params_best_test.pkl'
        path=d/rel;path.parent.mkdir(parents=True);path.write_bytes(b'test')
        alt=path.parent/('logs_'+j)/'run_fixture'/'best_test_params.pkl'
        alt.parent.mkdir(parents=True);shutil.copyfile(path,alt)
        for tag in ('raw','ema'):
            p=self.public/'r2'/k/tag/'result.json'
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(dict(job=j,variant=tag,evaluation_exit_code=0,checkpoint_sha256=digest(path),n_tasks=e['test'])))
        return path,dict(job=j,run_id=name,code=k,training_exit_code=0,evaluation_exit_code=0,training_verified=True,
                         epoch=200,training_summary=dict(epoch=200,all_logged_train_finite=True,missing_train_events=0),
                         upstream_commit=e['upstream_commit'],status='complete',stop_reason='author_early_stop',
                         checkpoint_sha256=digest(path),selection_rule='best_test',checkpoint_file=rel,
                         config_sha256=e['config_sha256'],dataset_sha256=e['dataset_sha256'],seed=e['seed'])
    def check(self,c,m):return check_parent(self.root,self.public,self.items,c,m)
    def test_eligible(self):
        for c in PRED:
            check_shapes(self.items,c)
            p,m=self.parent(c)
            self.assertEqual(self.check(c,m),p)
    def test_live_parent_never_ready(self):
        p,m=self.parent('P2')
        for state in ('preparing','training','failed','evaluating','evaluation_incomplete'):
            self.assertFalse(ready(dict(m,status=state),'P2'))
        self.assertFalse(ready({},'P2'))
        self.assertFalse(ready(dict(m,training_exit_code=None),'P2'))
        self.assertFalse(ready(dict(m,training_exit_code=False),'P2'))
    def test_broken_checks(self):
        p,m=self.parent('P2')
        for k,val in [('checkpoint_sha256','bad'),('selection_rule','best_val'),('checkpoint_file','other.pkl'),
                      ('training_verified',False),('stop_reason','budget'),('dataset_sha256','bad'),('seed',42),
                      ('training_exit_code',1),('evaluation_exit_code',1),('code','P3')]:
            with self.assertRaises(ValueError):self.check('P2',dict(m,**{k:val}))
        p.write_bytes(b'broken')
        with self.assertRaises(ValueError):self.check('P2',m)
    def test_mirror_required(self):
        p,m=self.parent('W2')
        self.assertTrue(ready(dict(m,status='evaluating'),'W2'))
        next(p.parent.glob('logs_*/run_*/best_test_params.pkl')).write_bytes(b'changed')
        with self.assertRaises(ValueError):self.check('W2',m)
    def test_missing_track(self):
        p,m=self.parent('P3')
        (self.public/'r2/P2/ema/result.json').unlink()
        with self.assertRaises(FileNotFoundError):self.check('P3',m)
    def test_no_extra_shapes(self):
        for k in ('P2','P3','W2','W3'):
            for key,bad in [('batch_size',32),('hidden_dim',256),('rollout_steps',512),('resume_from','wrong')]:
                items=copy.deepcopy(self.items);items[k]['settings'][key]=bad
                with self.assertRaises(ValueError):check_shapes(items,k)
    def test_fits_only_after_release(self):
        admit(self.hw,'P',5,True)
        admit(dict(self.hw,free_mib=42500),'W',4,True)
        for change in [dict(free_mib=13134),dict(anon_mib=70000),dict(memory_max=64*2**30),dict(disk_free_gib=5)]:
            with self.assertRaises(ValueError):admit(dict(self.hw,**change),'P',5,True)
        for n in (0,1,6,7):
            with self.assertRaises(ValueError):admit(self.hw,'P',n,True)
        with self.assertRaises(ValueError):admit(self.hw,'P',4,False)
        with self.assertRaises(ValueError):admit(self.hw,'P',4,True,False)
    def test_parent_really_loaded(self):
        for k in ('P2','W3'):
            cfg=self.items[k]['settings']
            text='Loading pretrained params from '+cfg['resume_from']+'... Successfully loaded checkpoint'
            if k.startswith('W'):
                with self.assertRaises(ValueError):check_load_text(text,k,cfg)
                text+=' Adopted feature normalization stats from checkpoint'
            check_load_text(text,k,cfg)
            for s in ('[NEW]','[SKIP]','[EXPAND]','[RANK MISMATCH]','[SHAPE MISMATCH]'):
                with self.assertRaises(ValueError):check_load_text(text+s,k,cfg)
if __name__=='__main__':unittest.main()
