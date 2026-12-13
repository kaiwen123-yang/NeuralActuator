"""Three fresh CPU checks in new private directories. Never write W1 training state."""
from common import *
import w1_cpu_recheck as cpu, tempfile,shutil
from pathlib import Path
source=cpu.private
base=ROOT/'w1-admission-20261213'
previous=cpu.pub
cpu.private=base/'replayed'
cpu.private.mkdir(exist_ok=False)
cpu.pub=PUBLIC/'parallel/w1-admission-20261213/replayed'
cpu.pub.mkdir(parents=True,exist_ok=False)
(cpu.private/'sealed').mkdir()
for name in ['dependencies.txt','weight_all_params_best_test.pkl','weight_all_params.pkl','weight_all_params_last.pkl']:
    src=source/'sealed'/name
    dest=cpu.private/'sealed'/name
    shutil.copy2(src,dest)
    assert sha(src)==sha(dest)
assert sha(cpu.private/'sealed/weight_all_params_best_test.pkl')=='0d82c4d21d9e33d3f7d4ed0fe9b77344a67a32246c3bded8cc795fb6da36a8f9'
assert sha(cpu.private/'sealed/weight_all_params.pkl')==sha(cpu.private/'sealed/weight_all_params_last.pkl')=='58f5e6cd607bafccfb94d1fcbe10f1693c876e982feb4df8ee040c0bd06c6de2'
for tag in ['raw','ema','stop']:
    cpu.main(tag)
    d=cpu.pub/('cpu-'+tag)
    old=previous/d.name
    print(tag,sha(d/'tasks.tsv')==sha(old/'tasks.tsv'),flush=True)
