"""Only temporary receipts and immutable CPU evidence. Never invokes training or model evaluation."""
import os,select,sys,subprocess,tempfile,json,unittest
from pathlib import Path
from motor_finish import ORDER,receipts,readback,save,sha,CFG

class ReceiptTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name)
        self.q=q=root/'q';q.mkdir()
        self.job=job=root/'job'
        out=job/'code/NeuralActuator/outputs'
        out.mkdir(parents=True)
        (q/'order.txt').write_text('motor\n')
        (q/'queue.exit').write_text('0\n')
        (q/'events.tsv').write_text(''.join('test\t'+a+'\n' for a in ORDER))
        (job/'train.log').write_text('Saving last model...\nDone.\n')
        (q/'follow.log').write_text('observer finished')
        hashes=''
        for k in ('','_last','_best_train','_best_test'):
            p=out/('motor_condition_params'+k+'.pkl')
            p.write_bytes(b'receipt-test-only')
            hashes+=sha(p)+'  outputs/'+p.name+'\n'
        (job/'produced.sha256').write_text(hashes)
        (q/'motor-hashes.txt').write_text(hashes)
        report=job/'evaluated-test'
        entries=[]
        for v in ['raw','ema']:
            folder=report/'motor_condition'/v
            folder.mkdir(parents=True)
            dummy=dict(n_samples=5062,tp=2113,tn=2949,fp=0,fn=0,accuracy=1,auc_roc=1)
            save(folder/'motor_condition_eval.json',dict(CLASSIFICATION_J3=dummy))
            ema=folder/'eval_ema.yaml';ema.write_text('test-only')
            entries.append(dict(variant=v,job='motor_condition',selection='best_train',tasks=4,
                parent=None,config_sha256=CFG,sha256=sha(p),result='motor_condition/'+v,eval_sha256=sha(ema) if v=='ema' else CFG))
        save(report/'complete.json',dict(chain='motor',count=2))
        save(report/'checkpoints.json',entries)
        (q/'motor-eval.log').write_text('motor_condition best_train raw\nmotor_condition best_train ema\nevaluated-test')
        self.report=report

    def test_live_queue_rejected(self):
        (self.q/'events.tsv').write_text('test\tmotor\tstart\n')
        self.assertRaises(ValueError,receipts,self.job,self.q)
    def test_failure_rejected(self):
        (self.q/'queue.exit').write_text('1\n')
        self.assertRaises(ValueError,receipts,self.job,self.q)
    def test_missing_receipt_rejected(self):
        save(self.report/'complete.json',dict(chain='motor',count=1))
        self.assertRaises(ValueError,receipts,self.job,self.q)
    def test_tampering_rejected(self):
        (self.job/'code/NeuralActuator/outputs/motor_condition_params.pkl').write_bytes(b'changed')
        self.assertRaises(ValueError,receipts,self.job,self.q)
    def test_unexpected_stage_rejected(self):
        with (self.q/'events.tsv').open('a') as f:f.write('test\textra\tstart\n')
        self.assertRaises(ValueError,receipts,self.job,self.q)
    def test_pidfd(self):
        with subprocess.Popen([sys.executable,'-c','pass']) as child:
            fd=os.pidfd_open(child.pid)
            try:self.assertEqual(select.select([fd],[],[],10)[0],[fd])
            finally:os.close(fd)
    @unittest.skipUnless(os.environ.get('NA_CHECK_OMX'),'pinned config needed')
    def test_valid_files(self):
        c=self.job/'code/NeuralActuator/configs';c.mkdir()
        (c/'motor_condition.yaml').write_bytes((Path(os.environ['NA_CHECK_OMX'])/'configs/motor_condition.yaml').read_bytes())
        self.assertEqual(receipts(self.job,self.q)['queue_rc'],0)
if __name__=='__main__':unittest.main(verbosity=2)
