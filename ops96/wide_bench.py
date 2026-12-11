"""Counterbalanced concurrent-vs-waves trial with fixed useful work and live resident quotas."""
from pathlib import Path
import os,sys,threading,time,math,statistics as st,traceback,select
ROOT0=Path(os.environ['NA_ROOT'])
kit=Path(os.environ.get('WIDE_KIT',ROOT0/'project'))
sys.path.insert(0,str(kit/'server96'))
from common import *
from history import events,window
from signals96 import Changes,MOVED,CLOSE
from preflight import attempt
from wide_plan import inventory,INC,ORDER,PUB
from wide_registry import reserve
import psutil
INC=('W1',)
SLOTS=('24-27','28-31','48-51','32-39','40-47')
class Resident:
    def __init__(self):
        self.m={k:read(STATE/'jobs'/(k+'.json')) for k in INC}
        self.ch=Changes()
        for k,m in self.m.items():self.ch.add(ROOT/'runs'/m['run_id'],2|CLOSE|MOVED)
    def snap(self):
        out={}
        for k,m in self.m.items():
            current=read(STATE/'jobs'/(k+'.json'))
            if current['status']!='training' or current['run_id']!=m['run_id']:raise RuntimeError('resident changed '+k)
            ds=events(ROOT/m['output_path']/('logs_'+m['job']))
            ids=[i for i,r in ds.items() if 'time' in r]
            e=max(ids)
            out[k]=dict(epoch=e,event_time=ds[e]['time'],loss=ds[e]['Loss/Train_Total'],
                       tests=max((i for i in ids if 'Test/Max_deg' in ds[i]),default=-1))
            assert math.isfinite(out[k]['loss'])
        return out
    def wait_change(self):
        if not select.select([self.ch.fd],[],[],30)[0]:return
        list(self.ch.take())
    def align(self,n):
        start=time.monotonic()
        while True:
            obs=self.snap()
            if all(1<=r['epoch']%100<=97-n for r in obs.values()) and all(time.time()-r['event_time']<20 for r in obs.values()):return obs
            self.wait_change()
            if time.monotonic()-start>720:raise RuntimeError('No common training-only starting interval')
    def catchup(self,old,n):
        start=time.monotonic()
        while True:
            v=self.snap()
            if all(v[k]['epoch']>=old[k]['epoch']+n for k in INC):return v
            self.wait_change()
            if time.monotonic()-start>460:raise RuntimeError('No formal progress on incumbent during benchmark')
def run(report):
    codes=report['selected']['codes']
    assert len(codes)>=1
    base=attempt(ROOT/'wide','widths')
    print(base,flush=True)
    inc=Resident()
    alloc=report['configs']
    procs={};counts={c:0 for c in codes}
    ch=Changes();ch.add(base,MOVED|CLOSE)
    openlogs=[]
    def check():
        for c,proc in procs.items():
            if proc.poll() is not None:raise RuntimeError('Diagnostic dropped: '+c+' '+str(proc.returncode))
    def tick():
        check()
        if select.select([ch.fd],[],[],4)[0]:list(ch.take())
        check()
    def command(c,doc):
        seq=counts[c];counts[c]+=1
        write(base/(c+'-'+str(seq)+'.request.json'),doc)
        return base/(c+'-'+str(seq)+'.done.json')
    receipt=dict(at=now(),group=base.name,incumbent={c:m['run_id'] for c,m in inc.m.items()},codes=codes,
        cpus=dict(zip(codes,SLOTS)),allocation={c:alloc[c]['fraction'] for c in codes},profiles={c:alloc[c]['case'] for c in codes})
    write(base/'setup.json',receipt)
    sessions=[]
    try:
        for c in codes:
            f=(base/(c+'.worker.log')).open('xb');openlogs.append(f)
            env=dict(os.environ,WIDE_TIMED='1',WIDE_CPUS=receipt['cpus'][c],WIDE_FRACTION=str(alloc[c]['fraction']),
                      WIDE_BENCH_DIR=str(base),WIDE_INCUMBENTS=','.join(str(x['pid']) for x in report['incumbents'].values()),
                      WIDE_DIAGNOSTICS_ONLY='1',PYTHONUNBUFFERED='1',XLA_PYTHON_CLIENT_PREALLOCATE='true')
            procs[c]=sp.Popen([sys.executable,'-B',str(Path(__file__).with_name('wide_probe.py')),c],cwd=ROOT,env=env,stdout=f,stderr=sp.STDOUT)
        while not all((base/(c+'.ready.json')).is_file() for c in codes):tick()
        print(now(),'all candidates warm, entering timed comparison',flush=True)
        n=len(codes)
        widths=list(range(3,n+1))
        assert widths==[3,4,5]
        orders=[('short',widths),('max',widths[::-1]),('short',widths[::-1]),('max',widths)]
        for rnd,(kind,order) in enumerate(orders,1):
            loops=10 if kind=='short' else 5
            target=loops
            # Same new-job work and minimum progress of each resident at every width.
            for width in order:
                start_counts=inc.align(target)
                t=time.time()
                waiting=list(codes if rnd in (1,2) else reversed(codes))
                active={};finished={}
                while waiting or active:
                    while waiting and len(active)<width:
                        c=waiting.pop(0);hs=read(base/(c+'.ready.json'))['shapes']
                        active[c]=command(c,dict(window=min(hs) if kind=='short' else max(hs),loops=loops,kind=kind,round=rnd,width=width))
                    for c,f in list(active.items()):
                        if f.exists():
                            finished[c]=read(f)
                            del active[c]
                    if active and (not waiting or len(active)==width):tick()
                finish=time.time();at_candidates=inc.snap()
                after=inc.catchup(start_counts,target)
                end=time.time()
                res=dict(round=rnd,horizon=kind,new_slots=width,parallel_jobs=len(INC)+width,loops_each=loops,minimum_incumbent_epochs=target,
                         new_work_seconds=finish-t,matched_packet_seconds=end-t,catchup_seconds=end-finish,start_time=t,end_time=end,
                         before=start_counts,at_candidates=at_candidates,after=after,
                         new_windows={c:r['window'] for c,r in finished.items()},
                         median_new_step_s={c:st.median(x['seconds'] for x in r['samples']) for c,r in finished.items()})
                assert all(r['loops']==loops for r in finished.values())
                sessions.append(res);write(base/'rounds.json',sessions)
                print(now(),kind,rnd,width,'elapsed',round(end-t,2),'candidate',round(finish-t,2),flush=True)
        for c in codes:command(c,dict(end=True))
        rc={c:proc.wait() for c,proc in procs.items()}
        assert not any(rc.values()),rc
        write(base/'complete.json',dict(at=now(),workers=rc,records=len(sessions)))
    except BaseException as ex:
        write(base/'abort.json',dict(at=now(),reason=str(ex)))
        # A peer in a diagnostic condition exits on this event. Training is never signalled.
        for proc in procs.values():proc.wait()
        raise
    finally:
        for f in openlogs:f.close()
    return base
def assess(base):
    s=read(base/'setup.json');r=read(base/'rounds.json');done=read(base/'complete.json')
    n=len(s['codes'])
    widths=sorted({v['new_slots'] for v in r})
    assert widths==[3,4,5] and len(r)==4*len(widths) and not any(done['workers'].values())
    agg=[];details=[]
    for width in widths:
        rows=[v for v in r if v['new_slots']==width]
        assert len(rows)==4
        for v in rows:
            assert all(v['after'][c]['epoch']-v['before'][c]['epoch']>=v['minimum_incumbent_epochs'] for c in INC)
            assert all(1<=v['before'][c]['epoch']%100<=97-v['minimum_incumbent_epochs'] for c in INC)
            details.append(dict(round=v['round'],horizon=v['horizon'],jobs=len(INC)+width,
                 new_steps_each=v['loops_each'],required_existing_each=v['minimum_incumbent_epochs'],
                 candidate_s=v['new_work_seconds'],matched_wall_s=v['matched_packet_seconds'],
                 **{c+'_actual_events':v['after'][c]['epoch']-v['before'][c]['epoch'] for c in INC},
                 **{c+'_tests_crossed':v['after'][c]['tests']-v['before'][c]['tests'] for c in INC}))
        agg.append(dict(jobs=len(INC)+width,slots=width,
            short_s=sum(x['matched_packet_seconds'] for x in rows if x['horizon']=='short'),
            long_s=sum(x['matched_packet_seconds'] for x in rows if x['horizon']=='max'),
            total_matched_s=sum(x['matched_packet_seconds'] for x in rows),total_candidate_s=sum(x['new_work_seconds'] for x in rows),
            **{c+'_actual_events':sum(x['after'][c]['epoch']-x['before'][c]['epoch'] for x in rows) for c in INC}))
    base_t=agg[0]['total_matched_s']
    for a in agg:a['speed_vs_four_on_packet']=base_t/a['total_matched_s']
    # Prefer the lower width within 2% of the fastest matched portfolio;
    # document ties rather than claiming benefits below measurement noise.
    fastest=min(a['total_matched_s'] for a in agg)
    chosen=next(a for a in agg if a['total_matched_s']<=1.02*fastest)
    dest=PUB/'isolated-replay';dest.mkdir(parents=True,exist_ok=True)
    tab(dest/'widths.tsv',agg);tab(dest/'rounds.tsv',details)
    report=dict(at=now(),group=base.name,selected_width=chosen['jobs'],codes=s['codes'],additional_slots=chosen['slots'],formal_admission=False,
                setup=s,totals=agg,definition='Same candidate updates and same minimum epochs per incumbent, two orders, short and longest windows. Excess resident progress is included in the table, not called equal work.',
                run_sha256=sha(base/'rounds.json'))
    write(dest/'decision.json',report)
    return report
if __name__=='__main__':
    if len(sys.argv)>1:print(assess(Path(sys.argv[1]))['totals'])
    else:
        from wide_resume import isolated_spec
        result=isolated_spec()
        base=run(result)
        print(assess(base)['totals'])
