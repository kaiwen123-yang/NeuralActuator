"""Audit wording versus implementation for the original OMX force threshold. Read-only."""
import json,os,sys,hashlib
from pathlib import Path
import yaml
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'offline'))
from inventory import REV,git,save,tab
base=Path(os.environ['NA_RUNS_DIR'])
run=Path((base/'records/current-r1').read_text().strip())
src=run/'upstream/NeuralActuator'
assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','HEAD','--name-only','--','.')
text=(src/'train_actuator_diffsim.py').read_text().splitlines()
code=(src/'evaluate_actuator.py').read_text().splitlines()
assert "task_force = r.get('Force', 0.0)" in text[2344] and "force_pass = task_force < target_force_threshold" in text[2352]
assert 'forceZ <' in text[2382] and "results['Force'] = float(mae_force_primary)" in code[727]
config=yaml.safe_load((src/'configs/weight_all.yaml').read_text())
threshold=float(config['target_force_threshold'])
file=src/'outputs/weight_all_eval.json'; data=json.loads(file.read_text())
dest=root/'reports/dev2/r0'; stored=root/'reports/dev2/r1/official'/file.name
assert file.read_bytes()==stored.read_bytes()
rows=[]
for key in config['test_datasets']:
    x=data[key]
    assert x['ForceAxis']=='ALL' and x['Force']==x['ForceAll'] and x['has_force']
    left=x['Force']<threshold
    right=x['ForceZ']<threshold
    rows.append(dict(task=key,threshold_N=threshold,force_xyz_N=x['Force'],Fz_N=x['ForceZ'],
                     actual_force_clause=left,if_using_message_Fz=right,disagree=left!=right))
tab(dest/'force_criterion.tsv',rows)
assert len(rows)==9
print('Force criterion only. R1 diagnostic, no training outcome inferred.')
print('tasks, pass XYZ, pass Fz, different:',len(rows),*[sum(x[k] for x in rows) for k in ('actual_force_clause','if_using_message_Fz','disagree')])
