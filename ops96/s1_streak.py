"""First-substep VJP for 201 original batches and two adjacent controls on the same healthy 2400 parameters."""
from s1_linesearch import *
from s1_cpu import *
def main():
    s=init();r=batches(s)
    m=s['mjx_model']
    def action(v):
        line,c,w,sm,x,y=trace(m,v)
        output,grad=jax.value_and_grad(line)(c.search)
        return x,y,output,grad
    def step(key,ix,start):
        mapping={2445:(key,ix,start,256)}
        state=build_first(s,mapping,2445)
        return jax.vmap(action)(state)
    fun=jax.jit(step);rows=[]
    for e in range(2244,2447):
        key,ix,st,h=r[e]
        x,y,v,g=[np.asarray(a) for a in fun(key,ix,st)]
        assert np.isfinite(v).all()
        bad=~np.isfinite(g).all(axis=1)
        danger=(x==0)&(y>0)
        rows.append(dict(epoch=e,zero_product=int(danger.sum()),nonfinite_rows=int(bad.sum()),
                      same_bad_set=bool(np.array_equal(danger,bad)),finite_forward=True,batch=32,
                      samples=','.join(map(str,np.flatnonzero(bad))),state_sha256=hashlib.sha256(v.tobytes()).hexdigest()))
    group=rows[1:-1]
    tab(base/'substeps.tsv',rows)
    summary=dict(version=mujoco.__version__,time=now(),first=2245,last=2445,
             batches_with_bad=sum(i['nonfinite_rows']>0 for i in group),
             total_nonfinite_samples=sum(i['nonfinite_rows'] for i in group),total_samples=201*32,
             batches_with_zero=sum(i['zero_product']>0 for i in group),all_same_bad_set=all(i['same_bad_set'] for i in group),
             before_bad_rows=rows[0]['nonfinite_rows'],after_bad_rows=rows[-1]['nonfinite_rows'])
    print(summary,flush=True);write(base/'streak.json',summary)
if __name__=='__main__':main()
