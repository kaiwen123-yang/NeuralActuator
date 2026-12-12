"""Publish hashes and measured scalars only. Never write to a job, queue or run directory."""
from common import *
from s1_policy import SIX
import math
base=ROOT/'gradient-audit-20261212'
out=PUBLIC/'parallel/gradient-audit-20261212'
def read_result(folder,c,name):
    d=base/folder
    assert (d/(c+'.exit')).read_text().strip()=='0'
    return read(d/c/(name+'.json'))
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    rows=[];checks=[]
    assert (base/'intervalcheck/all.exit').read_text().strip()=='0'
    for c in ('W1','F1','F2','P1','U1','U2'):
        d=read_result('counts',c,'decay')
        segment=read(base/'intervals'/(c+'.json'))
        assert d['run_id']==segment['run_id']==SIX[c] and d['epoch']==segment['last_saved_epoch']
        assert d['backend']=='cpu' and d['diagnostic_only'] and all(x['all_finite'] and x['reliable'] for x in d['results'])
        assert d['results'][0]['ema_match'] and segment['ema_residual_outside_bounds']<1e-11
        assert segment['raw_residual']<1e-11 and segment['all_finite_train']
        active=c in ('W1','F2','U1','U2')
        next_batch,=read_result('next317' if active else 'neg317',c,'full')
        assert next_batch['epoch']==d['epoch']+1 and next_batch['version']=='3.17.0'
        assert next_batch['phase']=='next' and next_batch['x64'] and next_batch['device']=='cpu' and next_batch['batch']==16
        assert math.isclose(next_batch['logged_gpu_loss'],next_batch['cpu_loss'],abs_tol=1.e-4,rel_tol=1.e-4)
        case=dict(decay=d,interval=segment,next_batch=next_batch)
        row={k:v for k,v in segment.items() if k not in ('single_skip_fit_epoch','fit_residual','second_residual')}
        row.update(next_batch=next_batch['epoch'],horizon=next_batch['steps'],next_gradient_nan=next_batch['gradient_nan'],
            next_gradient_inf=next_batch['gradient_inf'],next_cpu_loss=next_batch['cpu_loss'],next_log_loss=next_batch['logged_gpu_loss'])
        rows.append(row)
        if active:
            sequence=read_result('early317',c,'full')
            bad=sequence[-1]
            witness=read_result('early317',c,'witness')
            tag={'U1':'u1follow','U2':'u2follow'}.get(c,'follow310')
            control,=read_result(tag,c,'full')
            old=read_result('lines317',c,'line');new=read_result('lines310',c,'line')
            assert old['epoch']==new['epoch']==control['epoch']==bad['epoch']==witness['epoch']
            assert bad['sampler_sha256']==control['sampler_sha256']==witness['sampler_sha256']
            assert old['params_sha256']==new['params_sha256']==witness['params_sha256']
            assert bad['version']==old['version']=='3.17.0' and new['version']==control['version']=='3.10.0'
            assert bad['gradient_nan']>0 and not bad['accepted_by_original_optax']
            assert not control['gradient_nan'] and not control['gradient_inf']
            assert all(v['aux_finite'] and v['device']=='cpu' and v['batch']==16 and v['x64'] and v['steps']==128 for v in sequence+[control])
            assert math.isclose(bad['logged_gpu_loss'],bad['cpu_loss'],rel_tol=1.e-4)
            checks.append(dict(code=c,epoch=bad['epoch'],logged_gpu_loss=bad['logged_gpu_loss'],old_loss=bad['cpu_loss'],
              paired_loss=control['cpu_loss'],old_nan=bad['gradient_nan'],paired_nan=control['gradient_nan'],
              first_substep_invalid_317=len(old['nonfinite_rows']),first_substep_invalid_310=len(new['nonfinite_rows']),
              line_output_equal=old['forward_sha256']==new['forward_sha256'],sqrt_trace='sqrt(rows_0 * rows_2)' in old['trace_hits']))
            case.update(early_cpu=sequence,paired_cpu=control,identity=witness,linesearch_317=old,linesearch_310=new)
        write(out/(c+'.json'),case)
    tab(out/'updates.tsv',rows);tab(out/'paired.tsv',checks)
    follow=read(base/'delta.json')
    assert {r['code'] for r in follow}==set(SIX)
    tab(out/'later.tsv',follow)
    write(out/'summary.json',dict(at=now(),upstream=REV,platform='D54',backend='cpu',diagnostic_only=True,
            snapshot='frozen1',jobs=list(SIX),old_mjx='3.17.0',paired_mjx='3.10.0',formal_training_started_here=False,
            note='The original training job does not log per-update gradient status. Decay counts are inferences. Replays are CPU measurements.',
            sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.name!='summary.json'}))
if __name__=='__main__':run()
