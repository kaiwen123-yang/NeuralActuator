"""Follow only this W4 transition. Blocks on existing feedback and job receipts, with no timer.
One CPU-only observer. Stop at two fresh 100-update blocks for all six or a cohort change.
"""
from common import *
from signals96 import Changes,MOVED,CLOSE
from mix14_seal import PEERS,HERE14,PUB14,procs,PIPE,servers,clients,SID
from statistics import median
import os,psutil,math,fcntl
KEY='W4-b9452a213882'
DIR=ROOT/'backfill-mjx310'
FB=PUBLIC/'parallel/mixing-20261212/feedback.json'
GROUP=set(PEERS)|{'W4'}
JOB=STATE/'jobs/W4.json'
OUT=PUB14/'W4-series.json'
def summarize(tracks,origin,baselines):
    if set(tracks)!=GROUP or not all(tracks.values()):return None
    counts={c:v['epoch']-origin[c] for c,v in tracks.items()}
    assert min(counts.values())>=0
    ready=[c for c,x in tracks.items() if counts[c]>=200 and all(x['hourly'])]
    spot=all(v>=100 for v in counts.values()) and all(x['hourly'][0] for x in tracks.values())
    result=dict(observed={c:v['epoch'] for c,v in tracks.items()},fresh_events=counts,
        full_double_blocks=sorted(ready),horizons={c:v['horizon'] for c,v in tracks.items()},
        same_peer_horizons=all(tracks[c]['horizon']==q['horizon'] for c,q in baselines.items()),
        comparison='one new worker, pre-existing F2 was attached but idle before release')
    if not spot:return result
    num=2 if len(ready)==6 else 1
    rates={c:num/sum(1/r for r in x['hourly'][:num]) for c,x in tracks.items()}
    assert all(math.isfinite(r) and r>0 for r in rates.values())
    total=sum(rates[c]*x['work'] for c,x in tracks.items())
    peers=total-rates['W4']*tracks['W4']['work']
    base=sum(q['cycle_substeps_hour'] for q in baselines.values())
    result.update(complete_cycle_blocks=num,events_per_hour=rates,total_substeps_per_hour=total,
       peer_substeps_per_hour=peers,before_cycle_substeps_per_hour=base,
       ratio_to_prior=total/base if result['same_peer_horizons'] else None,
       peer_ratio=peers/base if result['same_peer_horizons'] else None)
    return result
def baseline():
    rows={r['code']:dict(horizon=int(r['horizon']),cycle_substeps_hour=float(r['cycle_substeps_hour']),
        run_id=r['run_id']) for r in tsv(PUB14/'by-job.tsv') if r['phase']=='five-P3'}
    assert set(rows)==set(PEERS)
    return rows
def tests():
    from copy import deepcopy
    base=baseline()
    tracks={c:dict(horizon=base[c]['horizon'] if c in base else 128,epoch=301,hourly=[200,200],work=16384) for c in GROUP}
    start={c:101 for c in tracks}
    a=summarize(tracks,start,base)
    assert a['complete_cycle_blocks']==2 and a['total_substeps_per_hour']==6*200*16384
    x=deepcopy(tracks);x['S1']['epoch']=300
    assert summarize(x,start,base)['complete_cycle_blocks']==1
    x['S1']['horizon']=320
    assert summarize(x,start,base)['ratio_to_prior'] is None
    x['S1']['hourly'][0]=None
    assert 'ratio_to_prior' not in summarize(x,start,base)
    del x['W4']
    assert not summarize(x,start,base)
    print('cohort tests OK',flush=True)
def follow():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert read(DIR/'tickets'/(KEY+'.json'))['action']=='W4'
    assert read(PUB14/'F2-owner-exit.json')['training_exit_code']==134
    base=baseline()
    with (HERE14/'cohort.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not OUT.exists()
        ch=Changes()
        for path in [FB.parent,STATE/'jobs',DIR/'events']:ch.add(path,MOVED|CLOSE)
        origin={};previous=None;runids={}
        def emit(state,**kw):
            nonlocal previous
            if state!=previous:print(now(),state,flush=True)
            previous=state
            record=dict(at=now(),state=state,pid=os.getpid(),ticket=KEY,origin=origin,run_ids=runids,
                 gpu_work=False,changes_scheduler=False,trigger='inotify',script_sha256=sha(__file__),**kw)
            write(OUT,record)
        while True:
            w=read(JOB)
            if w['status'] in ('failed','blocked_parent','blocked_diagnostic','evaluation_incomplete') or (DIR/'events'/(KEY+'.exit')).exists():
                emit('worker_exit',job_status=w['status']);return
            if any(read(STATE/'jobs'/(c+'.json')).get('status')!='training' for c in PEERS):
                emit('peer_departed');return
            if w['status'] in ('evaluating','complete'):
                emit('W4_completed_training');return
            if w['status']!='training':emit('waiting_for_verified_W4')
            else:
                assert w['admission']==KEY and w['execution']=='CUDA' and w['mjx']=='3.10.0'
                for c,ref in base.items():
                    assert read(STATE/'jobs'/(c+'.json'))['run_id']==ref['run_id']
                if not runids:runids.update({c:r['run_id'] for c,r in base.items()},W4=w['run_id'])
                assert runids['W4']==w['run_id']
                stream=read(FB);tracks=stream['tracks']
                if set(tracks)==GROUP and all(tracks.values()):
                    assert all(v['run']==runids[c] for c,v in tracks.items())
                    if not origin:
                        os.environ['CUDA_MPS_PIPE_DIRECTORY']=str(PIPE)
                        assert servers()=={SID} and clients(SID)=={68857,70067}
                        live=set(procs())
                        assert set(PEERS.values())|{SID}<=live and len(live)==7
                        target,=live-set(PEERS.values())-{SID}
                        p=psutil.Process(target)
                        assert Path(p.cwd())==ROOT/w['training_path'] and not p.environ().get('CUDA_MPS_PIPE_DIRECTORY')
                        assert all(Path(psutil.Process(pid).cwd())==ROOT/read(STATE/'jobs'/(c+'.json'))['training_path'] for c,pid in PEERS.items())
                        origin.update({c:v['epoch'] for c,v in tracks.items()})
                    result=summarize(tracks,origin,base)
                    complete=result.get('complete_cycle_blocks')==2
                    emit('complete' if complete else 'accumulating',feedback_at=stream['at'],result=result,
                        active_direct=4,active_mps=2)
                    if complete:return
                else:emit('waiting_for_six_series')
            while True:
                batch=list(ch.take())
                if any(wd<0 or n.endswith('.json') or n in (KEY+'.exit',KEY+'.allocated') for wd,mask,n in batch):break
if __name__=='__main__':
    tests()
    if sys.argv[1:]==['follow']:follow()
