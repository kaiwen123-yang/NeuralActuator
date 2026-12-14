"""D54: distinguish a resident fourth direct probe while compiling from sustained evaluation.
Do not include this probe in formal throughput. No manipulation of the running jobs.
"""
from common import *
from history import events,window
from statistics import median
import math,os,psutil,collections
from mix14_seal import HERE14,PUB14,PEERS,control,servers,clients,SID,PIPE
from mix14_throughput import instant,stamp
from measure import procs
KEY='W4-b9452a213882'
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    root=ROOT/'backfill-mjx310/probes'/KEY/'shape'
    evt=[json.loads(r) for r in (root/'events.jsonl').read_text().splitlines()]
    logs=next((root/'diagnostic-logs').glob('run_*/log.txt')).read_text(errors='replace')
    assert 'Running test set evaluation (MJX)' in logs and 'Warming up JIT... done' in logs and '[8/8]' in logs
    # Only use the first pass of test trajectories. All times are local CST.
    spans=[]
    for h in (128,192,256):
        lo,hi=[datetime.fromisoformat(r['at']).timestamp() for r in evt if r['event'] in ('enter','compiled') and r['window']==h]
        assert hi-lo>=135
        spans.append((lo+10,hi-8))
    testing=[(instant('15:14:00'),instant('15:18:30'))]
    phases=[('compile',spans),('test',testing)]
    config=read(PUBLIC/'r0/jobs.json')
    proof={}
    telemetry=tsv(root/'samples.tsv')
    for phase,ranges in phases:
        selected=[r for r in telemetry if any(l<=float(r['unix_s'])<h for l,h in ranges)]
        assert len(selected)>4*sum(h-l for l,h in ranges) and all(int(r['compute_processes'])==7 for r in selected)
        proof[phase]=dict(records=len(selected),memory_median_mib=median(float(r['process_mib']) for r in selected),
            segments=[(stamp(l),stamp(h)) for l,h in ranges])
    b={v['code']:v for v in tsv(PUB14/'by-job.tsv') if v['phase']=='five-P3'}
    table=[]
    for k,pid in PEERS.items():
        m=read(STATE/'jobs'/(k+'.json'));cfg=config[k]['settings']
        assert m['run_id']==b[k]['run_id'] and Path(psutil.Process(pid).cwd())==ROOT/m['training_path']
        ds=events(ROOT/m['output_path']/('logs_'+m['job']))
        times=[v['time'] for i,v in sorted(ds.items()) if 'time' in v]
        assert all(a<b for a,b in zip(times,times[1:])) and len(times)==max(i for i,v in ds.items() if 'time' in v)+1
        t=dict(code=k,run_id=m['run_id'],warm_reference_s=float(b[k]['ordinary_s']))
        for name,ranges in phases:
            durations=[v-u for e,(u,v) in enumerate(zip(times,times[1:])) if e%cfg['eval_interval'] and e%cfg['val_interval']
               and any(l<=u<v<h for l,h in ranges) and window(cfg,e)==int(b[k]['horizon'])]
            t[name+'_n']=len(durations)
            t[name+'_s']=round(median(durations),5) if len(durations)>=4 else None
        t['ratio']=round(t['test_s']/t['compile_s'],5) if t['test_s'] and t['compile_s'] else None
        table.append(t)
        print(k,t['warm_reference_s'],t['compile_n'],t['compile_s'],t['test_n'],t['test_s'],t['ratio'],flush=True)
    os.environ['CUDA_MPS_PIPE_DIRECTORY']=str(PIPE)
    assert servers()=={SID} and clients(SID)=={68857,70067}
    proof.update(diagnostic_only=True,at=now(),exposed_PEERS=PEERS,
        formal_mps_clients=[68857,70067],direct_training=3,direct_diagnostic=1,
        peer_windows_unchanged=True,training_work_credited_to_probe=0,
        caveat='Short conditional observation. No causal speedup estimate. Omit medians with fewer than four complete ordinary intervals.')
    tab(PUB14/'fourth-activity.tsv',table)
    write(PUB14/'fourth-activity.json',proof)
if __name__=='__main__':main()
