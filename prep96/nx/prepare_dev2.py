"""Assemble only the local numerical fixtures and the checked Appendix F interface."""
from pathlib import Path
import sys,hashlib,json,shutil
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(bundle,personal,dest):
    manifest=bundle/'manifest.json'
    assert digest(manifest)=='0fc80a0fb7e3c3e76dee716532f67a00ee519a957e2d818329d63a0790333d89'
    reader=personal/'personal/bc/appendix_f.py'
    assert digest(reader)=='a4d5b842d169f7950365b54e7fc4ff3d29376b5d79b0b915f9102e4326f51e64'
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    for p in [reader,manifest]:shutil.copy2(p,dest/p.name)
    doc=json.loads(manifest.read_text())
    for v in doc['groups'].values():
        for row in v['tasks']:
            p=bundle/(row['task']+'.npz')
            assert p.parent==bundle and digest(p)==doc['files'][p.name]
            shutil.copy2(p,dest/p.name)
    assert len(list(dest.glob('*.npz')))==21
if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
