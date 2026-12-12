"""CPU-only D54 event study. Preserve failed histories as load observations only."""
from common import *
from history import events,window
from statistics import median,quantiles
from s1_policy import SIX
from bisect import bisect_left
from collections import Counter
out=PUBLIC/'parallel/mixing-20261212'
anchor=['W1','F1','F2','U2']
def slot(t):
    return datetime.fromisoformat('2026-12-12T'+t+'+08:00').timestamp()
def stamp(t):
    return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def study():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    cfg=read(PUBLIC/'r0/jobs.json')
    runs=dict(SIX)
    for c in ('P1','U1'):
        m=read(STATE/'jobs'/(c+'.json'))
        assert m['restart_of']==SIX[c] and m['mjx']=='3.10.0'
        runs[c+'new']=m['run_id']
    rows={};times={}
    for k,run in runs.items():
        c=k[:2]
        e=events(ROOT/'runs'/run/'code/NeuralActuator/outputs'/('logs_'+JOBS[c][0]))
        rows[k]=e
        times[k]=[e[i]['time'] for i in range(max(e)+1) if 'time' in e[i]]
        assert all(j>i for i,j in zip(times[k],times[k][1:]))
        print(k,len(times[k]),stamp(times[k][0]),stamp(times[k][-1]))
    assert times['P1new'][0]>slot('16:46:50') and times['P1new'][1]<slot('16:48:00')
    assert times['U1new'][1]<slot('17:15:00')
    u1=[json.loads(v) for v in (ROOT/'u1-recovery-20261212/probe01/events.jsonl').read_text().splitlines()]
    assert next(v['at'] for v in u1 if v['event']=='compiled')=='2026-12-12T17:02:17+08:00'
    common=anchor
    new=anchor+['P1new','U1new']
    phases=[
      ('old6','13:00:00','14:40:00',1,5,anchor+['P1','U1']),
      ('old5','14:46:00','16:33:00',1,4,anchor+['U1']),
      ('p1_startup','16:43:20','16:46:50',2,4,anchor+['U1']),
      ('p1_6','16:48:00','16:56:45',2,4,anchor+['U1','P1new']),
      ('p1_5','16:57:10','16:59:25',2,3,anchor+['P1new']),
      ('u1_startup','16:59:55','17:01:55',3,3,anchor+['P1new']),
      ('new6','17:15:00','18:10:00',3,3,new)]
    samples=tsv(ROOT/'runs'/runs['F1']/'samples.tsv')
    summary=[];detail=[]
    for name,left,right,d,m,names in phases:
        a,b=slot(left),slot(right)
        xs=[x for x in samples if a<=float(x['unix_s'])<b]
        def med(key):return round(median(float(x[key]) for x in xs),2)
        seconds=b-a
        assert len(xs)>.95*seconds and all(int(x['compute_processes'])==d+m+1 for x in xs)
        data={}
        for k in names:
            c=k[:2];s=cfg[c]['settings'];e=rows[k];ts=times[k]
            i,j=bisect_left(ts,a),bisect_left(ts,b)
            if not(0<i<j<len(ts)):print('edge',name,k,i,j,len(ts))
            assert i<j and j<len(ts)
            h=window(s,i)
            assert h==window(s,j-1)
            pace=[ts[q+1]-ts[q] for q in range(i,j-1)
                  if q%s['val_interval'] and q%s['eval_interval'] and 'Loss/Val_Total' not in e[q] and 'Test/Max_deg' not in e[q]]
            quartiles=quantiles(pace,n=4,method='inclusive') if len(pace)>1 else [None]*3
            substeps=(j-i)*s['batch_size']*h*s['sim_step_size']
            v=dict(phase=name,code=c,run_id=runs[k],first=i,last=j-1,window=h,events=j-i,
                   validations=sum('Loss/Val_Total' in e[r] for r in range(i,j)),tests=sum('Test/Max_deg' in e[r] for r in range(i,j)),
                   regular_n=len(pace),regular_s=round(median(pace),4) if pace else None,
                   regular_q1_s=round(quartiles[0],4) if quartiles[0] else None,
                   regular_q3_s=round(quartiles[2],4) if quartiles[2] else None,
                   substeps=substeps,substeps_per_hour=round(substeps*3600/seconds,2))
            data[c]=v;detail.append(v)
        startup='startup' in name
        v=dict(phase=name,begin=left,end=right,direct=d,mps=m,seconds=int(seconds),
               gpu_pct=med('gpu_pct'),watts=med('watts'),memory_busy_pct=med('mem_busy'),card_mib=med('card_mib'),process_counts=json.dumps(Counter(x['compute_processes'] for x in xs)),
               shared_substeps_per_hour=round(sum(data[c]['substeps_per_hour'] for c in common)),
               total_substeps_per_hour=None if startup else round(sum(x['substeps_per_hour'] for x in data.values())),
               events_per_hour=None if startup else round(sum(x['events'] for x in data.values())*3600/seconds),
               **{c+'_s':data[c]['regular_s'] for c in common})
        summary.append(v);print(name,*(v[c+'_s'] for c in common),v['shared_substeps_per_hour'],v['total_substeps_per_hour'],v['watts'],v['process_counts'])
    return summary,detail
if __name__=='__main__':
    results,detail=study()
    if sys.argv[1:]==['export']:
        out.mkdir(parents=True,exist_ok=True)
        assert not (out/'phases.tsv').exists()
        tab(out/'phases.tsv',results);tab(out/'runs.tsv',detail)
