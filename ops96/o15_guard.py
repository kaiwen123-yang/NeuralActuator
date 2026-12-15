"""Bounded O1 recovery diagnostic. Preserve every optax rejection and all state transitions.
The original strict preflight remains a separate, failed result. No formal release by this program.
"""
from common import *
import numpy as np
from o15_boundary import render,BASE
LIMIT=8
def accepts(history):
    return len(history)>=2 and all(r['accepted'] and r['effective'] and r['grad_finite'] and
        r['finite'] and r['notfinite_count']==0 and r['max_param_delta']>0 for r in history[-2:])
def verify_attempt(row):
    assert row['backend']=='gpu' and row['x64'] and row['batch']==16
    assert row['step_after']==row['step_before']+1 and row['finite'] and not row['nan_in_outputs']
    assert row['peak_allocator_bytes']>0 and row['loss'] is not None
    if row['grad_finite']:
        assert row['notfinite_count']==0 and row['skip_delta']==0 and row['adam_delta']==1
    else:
        assert row['notfinite_count']>0 and row['skip_delta']==1 and row['adam_delta']==0
        assert not row['accepted'] and row['max_param_delta']==0.0 and row['inner_unchanged']
def validate(rows):
    assert [r['step_after'] for r in rows]==list(range(1,len(rows)+1))
    count=0;clean=True
    for r in rows:
        verify_attempt(r);count+=r['skip_delta']
        assert r['total_notfinite']==count
    assert all(r['window'] in [128,256,320] for r in rows)
    for h,start in zip((128,256,320),(0,6000,12000)):
        seq=[r for r in rows if r['window']==h]
        assert 2<=len(seq)<=(2 if h==128 else LIMIT)
        assert [r['draw_epoch'] for r in seq]==list(range(start,start+len(seq)))
        clean=clean and accepts(seq)
    return clean
def adam(x):
    if hasattr(x,'mu') and hasattr(x,'nu') and hasattr(x,'count'):return [x]
    if isinstance(x,(list,tuple)):return [a for item in x for a in adam(item)]
    return []
def observe(row,old,opt,jax):
    old=jax.device_get(old)
    a,=adam(old.inner_state);b,=adam(opt.inner_state)
    # AdamW b1 defaults to .9. Reconstruct the norm of the clipped gradient, in float64 for observation only.
    def leaves(x):return jax.tree.leaves(x)
    mu=sum(np.square((y.astype(float)-.9*x.astype(float))*10.).sum()
           for x,y in zip(leaves(a.mu),leaves(b.mu),strict=True))
    mag=float(np.sqrt(mu));ok=bool(np.isfinite(mag) and 1.e-5<mag<1.0001)
    row.update(clipped_grad_norm_estimate=mag if np.isfinite(mag) else None,
       skip_delta=int(opt.total_notfinite)-int(old.total_notfinite),adam_delta=int(b.count)-int(a.count),
       inner_unchanged=all(np.array_equal(x,y) for x,y in zip(leaves(old.inner_state),leaves(opt.inner_state),strict=True)),
       effective=bool(row['accepted'] and ok))
    verify_attempt(row)
def generate():
    text=render()
    def repl(a,b):
        nonlocal text
        assert text.count(a)==1,a
        text=text.replace(a,b)
    repl("    class Windows:", """    sys.path.append(str(ROOT/'o15'))
    from o15_guard import accepts,observe,validate,LIMIT
    class Windows:""")
    repl('assert pending[0]==(6597 if start else 0),pending[0]', 'assert pending[0]==sum(1+(i%10==0) for i in range(self.last+1,first))')
    repl("                for epoch in (first, first+1):","                for epoch in range(first,first+(2 if h==128 else LIMIT)):")
    repl("""                    assert results[-1]['accepted'], 'Synchronized update failed'
                assert len(results) == begin+2""","""                    if accepts(results[begin:]):break
                assert len(results)>=begin+2
                if h==128:assert accepts(results[begin:])""")
    repl("attempts=len(results)-begin, accepted=2, ema_finite=True","attempts=len(results)-begin, effective=sum(x['effective'] for x in results[begin:]), recovered=accepts(results[begin:]), ema_finite=True")
    repl("                results.append(row)","                observe(row,state.opt_state,opt,jax)\n                results.append(row)")
    repl("""                assert grad and row['notfinite_count'] == row['total_notfinite'] == 0, 'Non-finite probe gradient'
                assert row['accepted'] and row['peak_allocator_bytes'] > 0""","""                # Carry the exact author output forward, including AdamW and rejection counters.
                assert row['peak_allocator_bytes']>0""")
    repl("    assert [row['draw_epoch'] for row in results]==[0,1,6000,6001,12000,12001]", """    expected=read(PUBLIC/'parallel/o1-20261215/draws.json')['expected']
    assert all(any(y['draw_epoch']==x['epoch'] and y['batch_sha256']==x['batch_sha256'] for y in results) for x in expected)""")
    repl("    assert [v['window'] for v in results if v['accepted']] == [h for h in windows for _ in range(2)]","    assert validate(results),'Missing two consecutive effective updates'")
    repl("'passed.json', dict(at=now(), process=", "'recovery.json', dict(at=now(), process=")
    repl("log('passed', windows=windows, updates=len(results))","log('recovery_complete', windows=windows, attempts=len(results))")
    compile(text,'slot_probe.py','exec')
    return text
if __name__=='__main__':
    import copy
    valid=dict(backend='gpu',x64=True,batch=16,peak_allocator_bytes=42,loss=1.0,grad_finite=True,finite=True,
       effective=True,nan_in_outputs=False,max_param_delta=.01,skip_delta=0,adam_delta=1,notfinite_count=0,total_notfinite=0,accepted=True)
    skipped=dict(valid,grad_finite=False,accepted=False,effective=False,max_param_delta=0.,skip_delta=1,adam_delta=0,notfinite_count=1,total_notfinite=1,inner_unchanged=True)
    assert not accepts([valid,skipped]) and not accepts([skipped,valid])
    assert not accepts([valid,dict(valid,effective=False)]) and accepts([skipped,valid,valid])
    for bad in [dict(skipped,inner_unchanged=False),dict(skipped,accepted=True),dict(skipped,max_param_delta=.0001),dict(valid,adam_delta=0),dict(valid,skip_delta=1),dict(valid,backend='cpu')]:
        try:verify_attempt(dict(bad,step_before=0,step_after=1))
        except AssertionError:continue
        raise AssertionError('unsafe case')
    body=generate();dst=BASE/'recovery'/'slot_probe.py';dst.parent.mkdir(exist_ok=True)
    if not dst.exists():dst.write_text(body)
    assert dst.read_text()==body
    print(sha(dst))
