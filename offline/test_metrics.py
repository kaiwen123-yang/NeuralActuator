"""Exercise real data consistency checks without touching a pinned checkout or GPU."""
from inventory import split
from metrics import analyze, gate_stats, WEIGHTS, COUNTS, aggregate
from eval_chain import JOBS,specs
import tempfile,sys,json,shutil
from pathlib import Path
import numpy as np
import yaml
def test(run):
    src=run/'upstream/NeuralActuator'
    for chain,jobs in JOBS.items():
        for job in jobs:
            group,selector,ck,module,config=specs(src,job)
            assert selector==('best_train' if job=='motor_condition' else 'best_test')
            assert len(split(src,yaml.safe_load(config.read_text()))[2])
    pool=gate_stats(np.array([False,True,False,True]),np.array([.5,.501,.6,0]))
    assert (pool['tn'],pool['tp'],pool['fp'],pool['fn'])==(1,1,1,1)
    with tempfile.TemporaryDirectory(dir=run) as temp:
        dst=Path(temp);group='weight_all'
        origin=src/'outputs';json_path=dst/(group+'_eval.json')
        d=json.loads((origin/json_path.name).read_text())
        roll=dst/(group+'_rollouts')
        roll.symlink_to(origin/roll.name,target_is_directory=True)
        def reject(content):
            json_path.write_text(json.dumps(content))
            try:analyze(src,dst,group,expected=COUNTS[group])
            except (AssertionError,ValueError,KeyError):return
            raise AssertionError('corrupted result accepted')
        bad=dict(d);bad['unknown']=bad.pop('go_up_stay_400g');reject(bad)
        for key,value in [('Force@100',1.23456),('J5@600',3.4567),('J1',float('nan')),('n_steps',9999)]:
            bad=dict(d);bad['pick_place_200g']={**d['pick_place_200g'],key:value};reject(bad)
        json_path.write_text(json.dumps(d))
        rows,gates,loads,changes,ids=analyze(src,dst,group,expected=9)
        assert len(rows)==45 and len(ids)==9 and len(changes)==8
        assert len([r for r in loads if r['tagged']])==7
        assert sum(r['tagged'] for r in loads)==3914
        assert len(aggregate(rows))==15
    print('PASS: 16 evaluation mappings, threshold boundary, identity swaps, force, finger, NaN and length checks, original payload outputs.')
if __name__=='__main__':test(Path(sys.argv[1]).resolve())
