"""Export verified diagnostic scalars and hashes only. Never write to live run directories."""
from common import *
from s1_policy import SIX
import math,re
base=ROOT/'gradient-audit-20261212'
stage=base/'afternoon1'
dest=PUBLIC/'parallel/status-20261212-pm'
def complete(group,code,filename):
    d=base/group
    assert (d/(code+'.exit')).read_text().strip()=='0'
    return read(d/code/filename)
def export():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not sys.flags.optimize
    rates=read(stage/'rates.json')
    times={r['code']:r for r in rates['tracks']}
    initial={r['code']:r for r in read(stage/'delta.json')}
    refs={r['code']:r for r in read(base/'delta.json')}
    records=[];direct=[]
    for k in ('W1','F1','F2','U1','U2','P1'):
        data=initial[k];saved=refs[k]
        assert data['from_epoch']==saved['from_epoch'] and times[k]['run_id']==SIX[k]
        assert data['ratio_residual']<1.e-11
        correct_start=saved['to_epoch']
        assert data['to_epoch']>correct_start
        assert sha(stage/k/'last.pkl')==data['latest_sha256']
        added=data['estimated_skips']-saved['estimated_skips']
        attempts=data['to_epoch']-correct_start
        assert 0<=added<=attempts
        records.append(dict(code=k,from_exclusive=correct_start,to_inclusive=data['to_epoch'],attempts=attempts,
             accepted_estimate=attempts-added,skipped_estimate=added,skipped_pct=round(100*added/attempts,4),
             epoch_zero_based=data['to_epoch'],total_skips_estimate=data['estimated_skips'],optimizer_guard=k!='P1',
             checkpoint_sha256=data['latest_sha256'],ratio_residual=data['ratio_residual'],
             ema_max_error_when_no_skips=data['ema_max_abs_if_all_accepted']))
        if k=='P1':continue
        row,=complete('recent317',k,'full.json')
        assert row['device']=='cpu' and row['version']=='3.17.0' and row['epoch']==data['to_epoch']+1
        assert row['phase']=='next' and row['batch']==16 and row['x64'] and row['aux_finite']
        assert math.isclose(row['cpu_loss'],row['logged_gpu_loss'],rel_tol=1e-4,abs_tol=1e-5)
        direct.append(row)
    frozen=[]
    for g in ('p317','p310','near317','near310'):
        rows=complete(g,'P1','frozen.json')
        assert [x['epoch'] for x in rows]==([4465,4470,4471] if g.startswith('near') else [4470,4471])
        for v in rows:
            assert v['device']=='cpu' and v['window']==128 and v['batch']==16 and v['diagnostic_only']
        frozen.extend(rows)
    for x in frozen:
        pair=[r for r in frozen if r['frozen_epoch']==x['frozen_epoch'] and r['epoch']==x['epoch']]
        assert len(pair)==2 and pair[0]['id_sha256']==pair[1]['id_sha256'] and pair[0]['weights_sha256']==pair[1]['weights_sha256']
    p=ROOT/'runs'/SIX['P1'];m=read(p/'exit.json')
    txt=(p/'console.log').read_text(errors='ignore')
    assert m['exit_code']==1 and 'FATAL ERROR: Loss is NaN at epoch 4471!' in txt
    assert 'Epoch 4470: Loss=0.8372' in txt and 'Val Loss=nan' in txt
    assert times['P1']['epoch']==4470 and times['P1']['nonfinite_validation_epochs']==[4470]
    assert read(STATE/'jobs/P1.json')['run_id']==SIX['P1']
    incident=dict(run_id=SIX['P1'],original_seed=2,first_nonfinite_validation=4470,training_loss_at_4470=0.8372411727905273,
        fatal_train_epoch=4471,training_exit_code=m['exit_code'],end_time=m['at'],verified_training=False,backend='GPU',
        reason='training loss NaN after non-finite validation',gradient_cause_confirmed=False,
        optimizer_state_available=False,resource_exhausted=False,log_sha256=sha(p/'console.log'),
        training_manifest_sha256=sha(STATE/'jobs/P1.json'),original_raw_status_epoch=read(PUBLIC/'r2/P1/progress.json')['epoch'])
    mirrors=read(stage/'P1/mirrors.json')
    assert all(z['finite'] for z in mirrors)
    assert not dest.exists()
    dest.mkdir()
    tab(dest/'update_intervals.tsv',records)
    tab(dest/'cpu_next_batch.tsv',direct)
    tab(dest/'P1-checkpoints.tsv',mirrors)
    tab(dest/'P1-frozen.tsv',frozen)
    write(dest/'P1-incident.json',incident)
    write(dest/'rates.json',rates)
    write(dest/'evidence.json',dict(at=now(),commit=REV,measurements='D54 original live logs and isolated CPU diagnostics',sha256={f.name:sha(f) for f in sorted(dest.iterdir())}))
if __name__=='__main__':export()
