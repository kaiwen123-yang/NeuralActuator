"""Read-only verification of the W2 periodic pair, archive and inherited statistics."""
from fu_snapshot import *
from history import events
import math
def capture():
    checkcpu()
    v=read(PUB14/'W2-live.json');m=read(STATE/'jobs/W2.json')
    assert v['run_id']==m['run_id'] and m['status']=='training'
    assert Path(psutil.Process(v['pid']).cwd())==ROOT/m['training_path']
    marker=read(PUB14/'payload-archive.json')
    assert not marker['errors'] and marker['active']=={'W2':v['run_id']}
    entry=marker['latest']['W2']
    assert entry['epoch']==100 and entry['run_id']==v['run_id']
    src=ROOT/m['training_path']
    path=BASE14/'periodic'/v['run_id']/'100.pkl'
    folder=ROOT/m['output_path']
    log,=(folder/('logs_'+m['job'])).glob('run_*')
    assert sha(path)==sha(folder/(m['job']+'_params_last.pkl'))==sha(log/'last_params.pkl')==entry['sha256']
    parentsrc=src/v['resume_from']
    assert sha(parentsrc)==v['parent_sha256']==m['parent_checkpoint_sha256']
    obj,parent=[pickle.loads(f.read_bytes()) for f in [path,parentsrc]]
    for key in ['feature_mean','feature_std']:
        np.testing.assert_array_equal(obj[key],parent[key])
        check_arrays(obj[key])
    assert check_arrays(obj['params'])==check_arrays(obj['ema_params'])==1441838
    stream=events(log.parent)
    assert all(math.isfinite(stream[k]['Loss/Train_Total']) for k in range(101))
    info=dict(at=now(),run_id=m['run_id'],checkpoint_sha256=entry['sha256'],parent_sha256=v['parent_sha256'],
        archived_at=entry['at'],epoch=100,finite_training_loss_events=101,train_loss=stream[100]['Loss/Train_Total'],
        val_loss=stream[100].get('Loss/Val_Total'),original_pair_and_private_copy=True,normalization_matches_parent=True,
        raw_and_ema_finite=True,parameters_per_tree=1441838,selection=False,formal_completion=False)
    print(info)
    write(PUB14/'W2-100.json',info)
if __name__=='__main__':capture()
