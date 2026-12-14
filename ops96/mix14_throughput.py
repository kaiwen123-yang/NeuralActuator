"""D54. Read-only comparisons of overlapping job cohorts. No launch, scheduling or signals."""
from common import *
from history import events,window
from statistics import median
from datetime import datetime
import math,bisect,collections,tempfile,os,numpy as np
OUT=PUBLIC/'parallel/mix-20261214'
BASE=ROOT/'mix14'
CODE=('F1','U2','U1','S1','F2','P1','P2','P3')
SHARED=CODE[:4]
CONFIG=read(PUBLIC/'r0/jobs.json')
def instant(t):return datetime.fromisoformat('2026-12-14T'+t+'+08:00').timestamp()
def stamp(t):return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def collect(c):
    m=read(STATE/'jobs'/(c+'.json'));spec=CONFIG[c];r=ROOT/'runs'/m['run_id']
    assert m['config_sha256']==spec['config_sha256']==sha(r/'original.yaml') and m['upstream_commit']==REV
    assert m['dataset_sha256']==spec['dataset_sha256']
    launch=read(r/'launch.json')
    mps=launch['env'].get('CUDA_MPS_PIPE_DIRECTORY')
    assert (mps is not None)==(m['execution']=='MPS')==(c in ('F1','F2','U2'))
    if mps:assert mps==str(ROOT/'wide-services/formal-1797012173/pipe')
    else:assert launch['env']['NA96_EXPECTED_MJX']==m['mjx']=='3.10.0'
    cache=BASE/('times-'+m['run_id']+'.json')
    if cache.exists():return read(cache)
    log=ROOT/m['output_path']/('logs_'+m['job'])
    s=events(log)
    ks=sorted(i for i,v in s.items() if 'time' in v)
    assert ks==list(range(len(ks)))
    ts=[s[i]['time'] for i in ks]
    assert all(a<b for a,b in zip(ts,ts[1:]))
    r=dict(run_id=m['run_id'],launch=launch['at'],solver='3.17.0' if mps else '3.10.0',execution=m['execution'],
           train=ts,tests=[i for i in ks if 'Test/Max_deg' in s[i]],validation=[i for i in ks if 'Loss/Val_Total' in s[i]],
           nonfinite={key:sum(not math.isfinite(s[i][key]) for i in ks if key in s[i]) for key in ('Loss/Train_Total','Loss/Val_Total','Test/Max_deg')})
    write(cache,r)
    print(c,len(ts),stamp(ts[0]),stamp(ts[-1]),r['nonfinite'],flush=True)
    return r
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    d={k:collect(k) for k in CODE}
    assert d['F2']['train'][-1]<instant('07:20:25')<instant('07:25:00')
    assert d['P1']['train'][-1]>instant('06:30:00') and d['P2']['train'][0]<instant('06:55:00')
    prog=ROOT/'runs'/d['F1']['run_id']/'samples.tsv'
    samples=[]
    with prog.open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            t=float(r['unix_s'])
            if instant('03:45:00')<=t<instant('14:56:00'):samples.append(r)
    gpu=np.array([float(r['unix_s']) for r in samples])
    for k,key in (('P2','P2-6d175b43c8c5'),('P3','P3-ffe07386d3e6')):
        e=[json.loads(x) for x in (ROOT/'backfill-mjx310/probes'/key/'shape/events.jsonl').read_text().splitlines()]
        first=next(i for i in e if i['event']=='enter');comp=next(i for i in e if i['event']=='compiled')
        a,b=('06:40:00','06:44:00') if k=='P2' else ('12:49:00','12:53:00')
        assert datetime.fromisoformat(first['at']).timestamp()<=instant(a)<instant(b)<=datetime.fromisoformat(comp['at']).timestamp()
    stages=[
       ('six-P1','04:00:00','06:30:00',('F2','P1')),
       ('P2-compile','06:40:00','06:44:00',('F2',)),
       ('six-P2','06:55:00','07:18:00',('F2','P2')),
       ('five-P2-near','07:25:00','07:48:00',('P2',)),
       ('five-P2-a','07:25:00','09:55:00',('P2',)),
       ('five-P2-b','09:55:00','12:25:00',('P2',)),
       ('five-P2','07:25:00','12:25:00',('P2',)),
       ('P3-compile','12:49:00','12:53:00',()),
       ('five-P3','13:05:00','14:55:00',('P3',))]
    table=[];detail=[]
    for name,begin,end,extra in stages:
        a,b=instant(begin),instant(end);span=b-a
        cohort=SHARED+extra
        stream=samples[bisect.bisect_left(gpu,a):bisect.bisect_left(gpu,b)]
        counts=collections.Counter(int(v['compute_processes']) for v in stream)
        assert len(stream)>.95*span and counts=={7:len(stream)},(name,len(stream),counts)
        cross={}
        for c in CODE:
            st=d[c];times=st['train'];cfg=CONFIG[c]['settings']
            i=bisect.bisect_left(times,a);j=bisect.bisect_left(times,b)
            if c not in cohort:
                assert i==j,(c,name,i,j)
                continue
            assert 0<=i<j<len(times),(name,c,i,j,len(times))
            h=window(cfg,i)
            assert h==window(cfg,j-1)
            w=cfg['batch_size']*cfg['sim_step_size']*h
            plain=[times[k+1]-times[k] for k in range(i,j-1) if k%cfg['val_interval'] and k%cfg['eval_interval']]
            tests=[k for k in st['tests'] if i<=k<j]
            val=[k for k in st['validation'] if i<=k<j]
            # A complete cycle starts just after one periodic test and ends just after another.
            edges=[k+1 for k in tests if k+1<j]
            rate=None
            if len(edges)>1:
                u,v=edges[0],edges[-1]
                rate=(v-u)*3600/(times[v]-times[u])
            entry=dict(phase=name,code=c,run_id=st['run_id'],execution=st['execution'],solver=st['solver'],first_epoch=i,last_epoch=j-1,
                events=j-i,validations=len(val),tests=len(tests),horizon=h,batch=cfg['batch_size'],sim_steps=cfg['sim_step_size'],
                ordinary_count=len(plain),ordinary_s=round(median(plain),5) if plain else None,
                events_hour=round(3600*(j-i)/span,3),substeps_hour=round(3600*(j-i)*w/span),
                cycles=max(0,len(edges)-1),cycle_substeps_hour=round(rate*w) if rate else None)
            detail.append(entry);cross[c]=entry
        full=sum(v['substeps_hour'] for v in cross.values())
        short=sum(cross[c]['substeps_hour'] for c in SHARED)
        periodic=[v['cycle_substeps_hour'] for v in cross.values()]
        calc=lambda key:round(median(float(r[key]) for r in stream),2)
        item=dict(phase=name,from_cst=begin,to_cst=end,seconds=int(span),running=len(cohort),
            active_direct=sum(d[k]['execution']=='CUDA' for k in cohort),active_mps=sum(d[k]['execution']=='MPS' for k in cohort),
            direct_resident=3,mps_attached=3,mps_servers=1,completed_F2_still_attached=int(a>instant('07:20:25')),
            during_compilation='compile' in name,nvml_records=len(stream),gpu_pids=7,gpu_pct=calc('gpu_pct'),
            watts=calc('watts'),mem_used_mib=calc('card_mib'),events_hour=round(sum(x['events'] for x in cross.values())*3600/span,2),
            substeps_hour=full,core4_hour=short,cycle_work_hour=sum(periodic) if all(periodic) else None)
        table.append(item);print(name,item['events_hour'],full,short,item['cycle_work_hour'],flush=True)
    tab(OUT/'periods.tsv',table);tab(OUT/'by-job.tsv',detail)
    by={v['phase']:v for v in table}
    def ratio(x,y):
        return {k:round(by[x][k]/by[y][k]-1,6) if by[x][k] and by[y][k] else None for k in ['events_hour','substeps_hour','core4_hour','cycle_work_hour']}
    write(OUT/'throughput.json',dict(at=now(),tz='Asia/Shanghai',event_basis='Loss/Train_Total wall clock, [start,end), includes validation and test time, not accepted-update counts',
      scope='Historical overlaps, no preflight throughput credited. Same P2 pair limited to 23 min; long windows include different Franka stages.',
      six_P1_vs_five_P2=ratio('six-P1','five-P2'),six_P2_vs_five_P2_near=ratio('six-P2','five-P2-near'),
      six_P1_vs_five_P3=ratio('six-P1','five-P3'),common=list(SHARED),logs={k:{'run_id':v['run_id'],'nonfinite':v['nonfinite'],
      'first_at':stamp(v['train'][0]),'last_at':stamp(v['train'][-1]),'last_epoch':len(v['train'])-1} for k,v in d.items()}))
if __name__=='__main__':run()
