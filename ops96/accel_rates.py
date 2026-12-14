"""Snapshot the first 100 updates per task after the W4 admission. No launch or reservation changes."""
from common import *
import psutil,os,time,math,statistics
from signals96 import Changes,MOVED
from accel_driver import BASE,OUT,LIVE
from measure import procs
from wide_safety import control,servers,clients
from fill_runtime import PIPE
from mix_policy import block
from history import events,window
from statistics import median
m14=PUBLIC/'parallel/mix-20261214'
fb=PUBLIC/'parallel/mixing-20261212/feedback.json'
def wait_ready():
    ch=Changes();ch.add(fb.parent,MOVED);ch.add(STATE/'jobs',MOVED)
    while True:
        s=read(fb);rows=s['tracks']
        assert all(read(STATE/'jobs'/(c+'.json'))['status']=='training' for c in LIVE)
        if set(rows)==set(LIVE) and all(r and r['hourly'][0] for r in rows.values()):return s
        if any(w<0 for w,_,_ in ch.take()):raise RuntimeError('feedback events lost')
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and not sys.flags.optimize
    s=wait_ready()
    origin=read(m14/'W4-series.json')['origin']
    rows=s['tracks'];items=read(PUBLIC/'r0/jobs.json');v={};conditions={}
    previous={r['code']:r for r in tsv(m14/'by-job.tsv') if r['phase']=='five-P3'}
    assert set(previous)==set(LIVE)-{'W4'}
    for k,n in LIVE.items():
        t=rows[k];m=read(STATE/'jobs'/(k+'.json'))
        assert n in procs() and Path(psutil.Process(n).cwd())==ROOT/m['training_path']
        assert m['run_id']==t['run'] and m['status']=='training'
        p=ROOT/m['output_path']/('logs_'+m['job'])
        stream=events(p)
        cfg=items[k]['settings'];b=t['epoch'];a=b-100
        assert b-origin[k]>=100 and window(cfg,a)==window(cfg,b)==t['horizon']
        assert block(stream,b,cfg,0)==t['hourly'][0]
        if k in previous:
            assert previous[k]['run_id']==m['run_id'] and int(previous[k]['horizon'])==t['horizon']
        delta=stream[b]['time']-stream[a]['time']
        ordinary=[stream[i+1]['time']-stream[i]['time'] for i in range(a,b) if i%cfg['val_interval'] and i%cfg['eval_interval']]
        test=[i for i in range(a,b) if i%cfg['eval_interval']==0]
        assert len(test)==100//cfg['eval_interval'] and all('Test/Max_deg' in stream[i] for i in test)
        v[k]=dict(pid=n,run_id=m['run_id'],mode=m['execution'],epoch=b,from_epoch=a,horizon=t['horizon'],
                 test_epochs=test,seconds=round(delta,3),ordinary_median_s=median(ordinary),events_h=t['hourly'][0],
                 substeps_h=t['work']*t['hourly'][0],test_interval_s=sum(stream[i+1]['time']-stream[i]['time'] for i in test))
        print(k,b,t['hourly'][0],flush=True)
    os.environ['CUDA_MPS_PIPE_DIRECTORY']=str(PIPE)
    assert servers()=={68876} and clients(68876)=={68857,70067} and control('get_server_status 68876')=='ACTIVE'
    base=sum(float(r['cycle_substeps_hour']) for r in previous.values())
    new=sum(r['substeps_h'] for r in v.values())
    old_peers=new-v['W4']['substeps_h']
    r=dict(at=now(),sample=s['at'],independent=4,mps=2,tasks=v,original_five_cycle_work_h=base,
        current_six_cycle_work_h=new,current_five_peers_cycle_work_h=old_peers,ratio=new/base,
        previous_window='13:05-14:55 CST, P3 and four unchanged peers, F2 attached but idle',
        caveat='Single 100-event cycle per job, including own tests. Benchmark, compilation and test boundaries overlap. Event throughput, not accepted gradients.',
        formal_dispatch_changed=False)
    write(OUT/'six-first-cycle.json',r)
    print(now(),base,new,new/base,flush=True)
if __name__=='__main__':main()
