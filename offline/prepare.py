"""Retrieve the pinned public references and four additional weight files, with no changes to R1."""
from pathlib import Path
import os,shutil,subprocess,sys,tempfile,json
from inventory import KIT,REL,REV,git
from hashlib import sha256
def acquire(dest,cmd,expected=None):
    if dest.exists():
        if expected and sha256(dest.read_bytes()).hexdigest()!=expected:raise ValueError(dest)
        return
    with tempfile.NamedTemporaryFile(prefix=dest.name+'.',suffix='.part',dir=dest.parent,delete=False) as temp:
        subprocess.run(cmd,check=True,stdout=temp)
    part=Path(temp.name)
    if not part.stat().st_size:raise ValueError(part)
    if expected and sha256(part.read_bytes()).hexdigest()!=expected:raise ValueError(part)
    part.rename(dest)
def prepare(r1):
    src=r1/'upstream/NeuralActuator';records=r1.parent/'records'
    records.mkdir(exist_ok=True)
    assert git(src,'rev-parse','HEAD')==REV
    api=[shutil.which('gh.exe') or 'gh','api']
    repo='Frank-ZY-Dou/Dynamics-Modeling'
    tag='neuralactuator-weights-v1.0'
    acquire(records/'release-tree.json',api+[f'repos/{repo}/git/trees/{REL}?recursive=1'])
    acquire(records/'published.tsv',api+[f'repos/{repo}/releases/tags/{tag}','--jq','.assets[]|[.name,.size,.digest]|@tsv'])
    assert json.loads((records/'release-tree.json').read_bytes())['sha']==REL
    published={n:(int(b),h) for n,b,h in (l.split('\t') for l in (records/'published.tsv').read_text().splitlines())}
    curl=['curl','-fsSL','--http1.1','--retry','5','--retry-all-errors']
    acquire(records/'arxiv-v2.html',curl+['https://arxiv.org/html/2607.11734v2'])
    extra=r1/'extra_weights';extra.mkdir(exist_ok=True)
    for line in (KIT/'weights.sha256').read_text().splitlines():
        h,n=line.split()
        assert published[n][1]=='sha256:'+h
        f=src/'checkpoints'/n
        if n in {'omx_pick_place.pkl','omx_weight_all.pkl','so101_weight_extended.pkl','so101_weight_residual.pkl'}:
            f=extra/n
            acquire(f,curl+[f'https://github.com/{repo}/releases/download/{tag}/{n}'],h)
        assert sha256(f.read_bytes()).hexdigest()==h and f.stat().st_size==published[n][0]
        print(n,'verified')
if __name__=='__main__':prepare(Path(sys.argv[1]).resolve())
