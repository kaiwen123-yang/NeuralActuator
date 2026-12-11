"""Replay identical real compiled updates. Only diagnostic model/sampler state exists here."""
from pathlib import Path
import os,time,math,json
from common import *
from signals96 import Changes,MOVED,CLOSE
def replay(code,dest,sources,device):
    import jax,numpy as np
    from wide_safety import safe_boundary,synchronize
    base=Path(os.environ['WIDE_BENCH_DIR'])
    channel=Changes();channel.add(base,MOVED|CLOSE)
    write(base/(code+'.ready.json'),dict(job=code,at=now(),shapes=sorted(sources)))
    n=0
    while True:
        p=base/(code+'-'+str(n)+'.request.json')
        while not p.is_file():
            safe_boundary()
            list(channel.take())
        r=read(p)
        if r.get('end'):return
        h=r['window'];loops=r['loops']
        op,args,ref,delta=sources[h]
        assert loops>0 and delta>0 and args[4].device.platform=='gpu'
        samples=[]
        for i in range(loops):
            safe_boundary()
            t=time.time()
            val=op(*args);jax.block_until_ready(val)
            stop=time.time()
            loss=float(val[1])
            assert math.isfinite(loss) and math.isclose(loss,ref,rel_tol=1e-5,abs_tol=1e-6)
            assert int(val[0].step)==int(args[0].step)+1
            if hasattr(val[0].opt_state,'last_finite'):assert bool(val[0].opt_state.last_finite)
            samples.append(dict(start=t,end=stop,seconds=stop-t,loss=loss))
        write(base/(code+'-'+str(n)+'.done.json'),dict(code=code,window=h,loops=loops,repeat_reference_loss=ref,
             window_kind=r['kind'],round=r['round'],width=r['width'],samples=samples))
        n+=1
