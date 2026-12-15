"""Rebuild author sample windows and JAX keys on CPU. No optimizer or formal writes."""
from common import *
import ast,re,inspect,numpy as np,math
from o15_cpu import PUB,BASE,ORIG
def sample():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    sys.path.insert(0,str(SRC))
    import train_actuator_diffsim_so101 as tr
    import jax
    jax.config.update('jax_enable_x64',True)
    assert jax.default_backend()=='cpu'
    cfg=read(PUBLIC/'r0/jobs.json')['O1']
    assert sha(tr.__file__)==cfg['source_sha256'] and cfg['seed']==1
    g=cfg['settings'];assert g['val_interval']==10 and g['curriculum_epochs']==[6000,12000]
    train,val=[ast.literal_eval(line) for line in re.findall(r'boundaries \(\d+ trajectories\): (\[.*?\])',(ORIG/'console.log').read_text(errors='replace'))[:2]]
    assert len(train)==48 and len(val)==6
    def calculate(correct):
        draws=(0,1,6000,6001,12000,12001) if correct else (1,2,6001)
        rng=np.random.default_rng(seed=1)
        key=jax.random.split(jax.random.PRNGKey(1))[0]
        seen=[]
        for i in (range(12002) if correct else draws):
            h=128 if i<6000 else 256 if i<12000 else 320
            ib,st=tr.sample_valid_indices(train,8,h,16,rng=rng)
            key,sub=jax.random.split(key)
            if i in draws:
                hh=hashlib.sha256(ib.tobytes()+st.tobytes()+np.asarray(sub).tobytes()).hexdigest()
                seen.append(dict(epoch=i,window=h,batch_sha256=hh))
                if not correct and i==6001:
                    for j in [13]:
                        segment,=[(n,b,e) for n,(b,e) in enumerate(train) if b==int(st[j])]
                        assert ib[j]+h<segment[2]
                        seen[-1].update(single_row_index=j,trajectory_index=segment[0],offset=int(ib[j])-segment[1],history=8)
            if i%10==0:
                tr.sample_valid_indices(val,8,320,16,rng=rng)
                key,_=jax.random.split(key)
        return seen
    first=calculate(False);ref=calculate(True)
    baseline=read(PUB/'cpu-replay.json')['rows']
    assert len(baseline)==3 and [r['batch_sha256'] for r in first]==[r['batch_sha256'] for r in baseline]
    assert first[0]['batch_sha256']==ref[0]['batch_sha256'] and first[1]['batch_sha256']!=ref[1]['batch_sha256']
    rows=read(PUB/'row-replay.json')['samples']
    assert len(rows)==16
    total=sum(x['loss_contribution'] for x in rows)
    assert math.isclose(total,baseline[-1]['loss'],rel_tol=.002)
    doc=dict(at=now(),upstream=REV,training_credit=0,seed=1,old=first,expected=ref,rows_total=total,
        prior_failure_sha256=sha(ORIG/'updates.json'),bad_rows=[x['row'] for x in rows if x['bad_leaves']])
    write(PUB/'draws.json',doc);print(doc)
if __name__=='__main__':sample()
