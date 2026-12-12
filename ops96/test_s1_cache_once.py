"""Standalone cache tests under a temporary root, never under the active queue."""
import tempfile,unittest
from pathlib import Path
import s1_cache_once as c
class CacheTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.src=self.root/'diag-cache';self.dst=self.root/'cache'
        for f in (self.src,self.dst):f.mkdir(mode=0o700)
        self.name='jit_train_step-'+'a'*64+'-cache'
    def test_selected_only(self):
        (self.src/self.name).write_bytes(b'fixture')
        (self.src/'params.pkl').write_bytes(b'ignore')
        (self.src/'jit_train_step-other-cache').write_bytes(b'ignore')
        self.assertEqual(len(c.publish(self.src,self.dst)),1)
        self.assertEqual(list(self.dst.iterdir()),[self.dst/self.name])
        self.assertEqual((self.dst/self.name).read_bytes(),b'fixture')
        self.assertNotEqual((self.src/self.name).stat().st_ino,(self.dst/self.name).stat().st_ino)
    def test_no_clobber(self):
        (self.src/self.name).write_bytes(b'a')
        (self.dst/self.name).write_bytes(b'b')
        self.assertEqual(c.publish(self.src,self.dst),[])
        self.assertEqual((self.dst/self.name).read_bytes(),b'b')
    def test_no_symlink(self):
        (self.src/self.name).symlink_to(self.root)
        with self.assertRaises(ValueError):c.publish(self.src,self.dst)
    def test_other_ticket(self):
        with self.assertRaises(ValueError):c.publish(self.src,self.root/'other'/'cache')
    def test_bad_proof(self):
        with self.assertRaises(ValueError):c.qualify(dict(stage='gpu_preflight',key='S1-'+'a'*12))
    def test_bad_key(self):
        with self.assertRaises(ValueError):c.qualify(dict(stage='gpu_passed',key='../etc/passwd'))
if __name__=='__main__':unittest.main()
