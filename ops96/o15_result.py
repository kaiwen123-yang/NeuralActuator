"""Validate CPU and GPU receipts. A recovery receipt does not recast skipped updates as accepted."""
from common import *
from o15_guard import validate,accepts,verify_attempt
from o15_cpu import ORIG,PUB
import math
def test():
    expected=read(PUB/'draws.json')
    direct=read(PUB/'path-native.json')
    cpu=read(PUB/'cpu-replay.json')
    assert expected['bad_rows']==[13] and len(cpu['rows'])==3
    assert abs(sum(r['loss_contribution'] for r in read(PUB/'row-replay.json')['samples'])-cpu['rows'][-1]['loss'])<.002
    assert expected['prior_failure_sha256']==sha(ORIG/'updates.json')
    base=read(ORIG/'updates.json')
    assert [r['accepted'] for r in base]==[True,True,False] and [r['finite'] for r in cpu['rows']]==[True,True,False]
    assert all(abs(a['loss']-b['loss'])<.01 for a,b in zip(base,cpu['rows'],strict=True))
    assert [r['bad_leaves'] for r in direct['results']]==[74,0,0] and direct['results'][0]['bad_dtypes']==['float32']
    v,w=direct['results'][1:]
    assert v['peak']['recovered']==w['peak']['recovered'] and v['peak']['recovered']>1e59
    assert len({r['loss_contribution'] for r in direct['results']})==1
    strict=read(PUB/'boundary.json')
    assert strict['status']=='failed' and strict['post_sha256']==strict['input_sha256']
    assert strict['training_credit']==0 and strict['steps'][-1]['max_param_delta']==0
    assert strict['steps'][-1]['total_notfinite']==1 and strict['steps'][-1]['window']==256
    def check_draws(rows,all_required):
        for d in expected['expected']:
            selected=[r for r in rows if r['draw_epoch']==d['epoch']]
            if all_required or selected:
                match,=selected
                assert match['window']==d['window'] and match['batch_sha256']==d['batch_sha256']
    check_draws(strict['steps'],False)
    doc=read(PUB/'guard.json')
    probe=ROOT/'backfill-mjx310/probes/O1-guard-20261215/shape'
    assert doc['actual_formal_epochs']==0 and doc['training_credit']==0
    rows=read(probe/'updates.json')
    check_draws(rows,False)
    for row in rows:verify_attempt(row)
    prior=rows[:3]
    assert len(prior)==3 and not accepts(prior[1:]) and prior[-1]['inner_unchanged'] and prior[-1]['skip_delta']==1
    assert prior[-1]['max_param_delta']==0 and not prior[-1]['effective']
    for a,b in zip(prior,strict['steps'],strict=True):
        assert a['grad_finite']==b['grad_finite'] and abs(a['loss']-b['loss'])<.01
    print('Original failed case retained. Confirmed protection without changes to AdamW state.')
    if doc['status']=='running':
        print('Diagnostic incomplete, no qualification');return
    assert doc['post_sha256']==doc['input_sha256']==strict['post_sha256']
    assert rows==doc['steps'] and doc['console_sha256']==sha(probe/'console.log')
    assert doc['exit_code']==read(probe/'exit.json')['exit_code']
    check_draws(rows,True)
    recovered=validate(rows)
    if recovered:
        assert doc['status']=='measured' and doc['exit_code']==0 and doc['recovery_sha256']==sha(probe/'recovery.json')
        assert all(math.isfinite(x) for x in doc['metrics'].values())
    else:assert doc['status']=='failed' and doc['exit_code']!=0
    durations=read(PUB/'O1-guard-20261215-cache.json')['files']
    groups=[]
    for h in (128,256,320):
        seq=[r for r in rows if r['window']==h]
        peak=doc['peaks'][str(h)]
        cold,=[x['build_s'] for x in durations if x['horizon']==h]
        name,=[x for x in durations if x['horizon']==h]
        assert sha(probe.parent/'cache'/name['cache_key'])==name['sha256']
        groups.append(dict(window=h,attempts=len(seq),nonfinite_skips=sum(x['skip_delta'] for x in seq),
            finite_without_signal=sum(r['grad_finite'] and not r['effective'] for r in seq),
            effective=sum(r['effective'] for r in seq),two_consecutive=accepts(seq),
            min_free_mib=peak['min_free_mib'],gpu_peak_mib=peak['process_mib'],rss_mib=peak['rss_mib'],
            cold_s=cold,compile_or_load_s=seq[0]['xla_compile_s'],first_s=seq[0]['update_s']))
    tab(PUB/'windows.tsv',groups)
    write(PUB/'verdict.json',dict(at=now(),original_strict_passed=False,protected_recovery=recovered,
        formal_updates=0,upstream=REV,diagnostic_hash=sha(PUB/'guard.json'),groups=groups,
        cold_difference_s=sum(r['cold_s']-r['compile_or_load_s'] for r in groups)))
    print(groups)
if __name__=='__main__':test()
