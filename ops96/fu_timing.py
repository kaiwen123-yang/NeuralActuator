"""Count actual training events at matched wall times next to the payload handoff. CPU only."""
from fu_snapshot import PUB14,checkcpu
from common import *
from history import events,window
from datetime import datetime
from statistics import median
import math
def stamp(s):
    return datetime.fromisoformat('2026-12-14T'+s+'+08:00').timestamp()
def capture():
    checkcpu()
    cfg=read(PUBLIC/'r0/jobs.json')
    live=read(PUB14/'W2-live.json')
    hand=read(PUB14/'handover.json')
    peers=set(hand['remaining'])
    old=peers|{'F1','U1'};new=peers|{'W2'}
    phases=[('before','21:54:00',old),('payload','22:16:30',new)]
    rows=[];total={}
    runs={'W2':live['run_id'],**{c:hand[c]['run'] for c in ('F1','U1')},
          **{c:read(STATE/'jobs'/(c+'.json'))['run_id'] for c in peers}}
    for c in sorted(old|new):
        m=read(STATE/'jobs'/(c+'.json')); settings=cfg[c]['settings']
        assert m['run_id']==runs[c] and cfg[c]['config_sha256']==m['config_sha256']
        log=ROOT/'runs'/m['run_id']/'console.log'
        stream=events(ROOT/m['output_path']/('logs_'+m['job']))
        indices=sorted(k for k,v in stream.items() if 'time' in v)
        assert indices==list(range(len(indices)))
        for tag,clock,roster in phases:
            if c not in roster:continue
            t=stamp(clock)
            # The closed F1 and U1 event streams are both captured after the first window.
            assert stream[0]['time']<t and (stream[indices[-1]]['time']>=t+600 or
                (m['status']=='training' and log.stat().st_mtime>=t+600 and
                 indices[-1]%settings['eval_interval']==0 and t<=stream[indices[-1]]['time']<t+600) or
                (c in ('F1','U1') and datetime.fromisoformat(m['training_finished']).timestamp()>=t+600)),(c,tag,indices[-1])
            x=[i for i in indices if t<=stream[i]['time']<t+600]
            assert all(math.isfinite(stream[i]['Loss/Train_Total']) for i in x)
            h,={window(settings,i) for i in x}
            d=[stream[i+1]['time']-stream[i]['time'] for i in x[:-1] if i%settings['val_interval'] and i%settings['eval_interval']]
            u=settings['batch_size']*h*settings['sim_step_size']
            rows.append(dict(phase=tag,start_cst=clock,seconds=600,job=c,run_id=m['run_id'],mode=m['execution'],
              events=len(x),first=x[0],last=x[-1],eval_boundaries=sum(i>0 and i%settings['eval_interval']==0 for i in x),
              horizon=h,work_per_event=u,substeps=len(x)*u,regular_median_s=round(median(d),4) if d else None,regular_n=len(d)))
    for tag,clock,roster in phases:
        w=[r for r in rows if r['phase']==tag]
        assert set(r['job'] for r in w)==roster
        total[tag]=dict(all_substeps=sum(r['substeps'] for r in w),same_four_substeps=sum(r['substeps'] for r in w if r['job'] in peers),
                    execution=[r['mode'] for r in w],events=sum(r['events'] for r in w))
    total.update(at=now(),seconds_per_block=600,unchanged=sorted(peers),caveat='Short wall-clock sample. Different job mix and evaluation boundaries. Logged events do not prove accepted gradients.')
    tab(PUB14/'timing.tsv',rows)
    write(PUB14/'timing.json',total)
    print(total,flush=True)
if __name__=='__main__':capture()
