"""O1 isolated diagnostic. Render a separate copy of the pinned outer probe, never the trainer."""
from common import *
BASE=ROOT/'o15'
DIGEST='c0824bde6a875dba0ed3359cb3b9478c643923c510a7fa013ebf0f286a422213'
def render():
    probe=KIT/'ops96/slot_probe.py'
    assert sha(probe)==DIGEST and not sys.flags.optimize
    text=probe.read_text()
    def replace(old,new):
        nonlocal text
        assert text.count(old)==1,old
        text=text.replace(old,new)
    replace('    class Windows:', '''    assert code=='O1' and cfg['seed']==1 and cfg['batch_size']==16
    assert cfg['val_interval']==10 and cfg['eval_interval']==100 and not cfg.get('rollout_choices')
    # Advance only random streams across the omitted interval. No parameter/optimizer
    # interpolation, no discarded updates, no selection of a different training batch.
    import inspect,hashlib
    mapping={}
    pending=[0]
    class SplitProxy:
        def __getattr__(self,name):return getattr(jax.random,name)
        def split(self,key,*args,**kwargs):
            if pending[0] and inspect.currentframe().f_back.f_code is trainer.main.__code__:
                assert not args and not kwargs
                n=pending[0];pending[0]=0
                key=jax.lax.fori_loop(0,n,lambda _,k:jax.random.split(k)[0],key)
            return jax.random.split(key,*args,**kwargs)
    class Windows:''')
    replace("            txt = next((dest/", """            context=inspect.currentframe().f_back.f_locals
            self.generator=context['np_rng']
            self.tb=context['train_boundaries'];self.vb=context['val_boundaries']
            assert self.vb and context['n_val_samples']>0 and context['seed']==1
            self.last=-1
            txt = next((dest/""")
    replace("                first = start if start == test_epoch else start+1", """                first=start
                assert pending[0]==0
                for i in range(self.last+1,first):
                    steps=128 if i<6000 else 256
                    trainer.sample_valid_indices(self.tb,8,steps,16,rng=self.generator)
                    pending[0]+=1
                    if i%10==0:
                        trainer.sample_valid_indices(self.vb,8,320,16,rng=self.generator)
                        pending[0]+=1
                assert pending[0]==(6597 if start else 0),pending[0]
                log('rng_gap',start=start,omitted_epochs=first-self.last-1,discarded_splits=pending[0])""")
    replace('                    yield epoch','''                    self.last=epoch
                    mapping[before]=epoch
                    yield epoch
                    assert pending[0]==0''')
    replace('    class JaxProxy:',"""    class JaxProxy:
        random=SplitProxy()""")
    replace('                if h not in compiled:',"""                assert pending[0]==0
                row['draw_epoch']=mapping[len(results)]
                row['batch_sha256']=hashlib.sha256(b''.join(np.asarray(values[i]).tobytes() for i in [2,3,1])).hexdigest()
                assert all(np.isfinite(np.asarray(x)).all() for x in values[2:])
                if h not in compiled:""")
    replace('    scores = events(dest/',"""    assert [row['draw_epoch'] for row in results]==[0,1,6000,6001,12000,12001]
    scores = events(dest/""")
    replace("    if len(sys.argv) != 2 or sys.argv[1] not in SPECS", "    if len(sys.argv) != 2 or sys.argv[1] != 'O1'")
    compile(text,'slot_probe.py','exec')
    return text
if __name__=='__main__':
    body=render();dst=BASE/'bounds'/'slot_probe.py';dst.parent.mkdir(exist_ok=True)
    if not dst.exists():dst.write_text(body)
    assert dst.read_text()==body
    print(sha(dst))
