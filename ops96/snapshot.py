"""On demand only. Verify real runs and measure event intervals in a common wall-time slice."""
from pathlib import Path
import sys,time,os,math,statistics as st
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server96'))
from common import *
from history import events
from measure import check_free,procs
import psutil
def snapshot():
    seen=procs()
    cases={}
    starts=[]
    for code in ('W1','S1','F1','F2'):
        m=read(STATE/'jobs'/(code+'.json'))
        assert m['status']=='training' and not m['parent'] and m['training_exit_code'] is None
        cwd=ROOT/m['training_path']
        source_ok(cwd)
        p,=[psutil.Process(k) for k in seen if Path(psutil.Process(k).cwd())==cwd]
        assert 'train_actuator_diffsim.py' in p.cmdline()
        actual=p.environ()
        assert actual.get('JAX_PLATFORMS')=='cuda' and actual.get('CUDA_VISIBLE_DEVICES')=='0'
        if code!='W1':assert actual['CUDA_MPS_PIPE_DIRECTORY']==str(ROOT/'mps/pipe')
        assert sha(cwd/'configs'/(m['job']+'.yaml'))==m['config_sha256']
        d=events(ROOT/m['output_path']/('logs_'+m['job']))
        rows={e:r for e,r in d.items() if 'time' in r}
        assert set(rows)==set(range(len(rows))) and all(math.isfinite(v['Loss/Train_Total']) for v in rows.values())
        vals=[i for i,r in rows.items() if 'Loss/Val_Total' in r]
        assert vals and all(math.isfinite(rows[i]['Loss/Val_Total']) for i in vals)
        if len(rows)<4:raise ValueError('Waiting for additional formal events in '+code)
        starts.append(rows[2]['time'])
        cases[code]=(m,p,rows,vals[-1])
    right=min(ds[max(ds)]['time'] for _,_,ds,_ in cases.values())
    left=max(starts)
    data=[]
    stamp=now()
    for c,(m,p,ds,v) in cases.items():
        steps=[i for i,r in ds.items() if left<=r['time']<=right]
        intervals=[ds[b]['time']-ds[a]['time'] for a,b in zip(steps,steps[1:]) if a%10 and b==a+1]
        if not intervals:raise ValueError('No common ordinary interval in '+c)
        data.append(dict(at=stamp,code=c,job=m['job'],run_id=m['run_id'],last_epoch=max(ds),events=len(ds),
            train_loss=ds[max(ds)]['Loss/Train_Total'],last_val_epoch=v,val_loss=ds[v]['Loss/Val_Total'],
            test_count=sum('Test/Max_deg' in r for r in ds.values()),process_mib=seen[p.pid]/2**20,
            slice_start=left,slice_end=right,slice_events=len(steps),ordinary_intervals=len(intervals),
            median_ordinary_s=st.median(intervals),finite_training_and_validation=True))
    out=PUBLIC/'parallel'/'formal'
    out.mkdir(parents=True,exist_ok=True)
    tab(out/'common_window.tsv',data)
    info=check_free()
    write(out/'resources.json',info)
    print(stamp,'common seconds',round(right-left,2))
    for row in data:print(row['code'],row['last_epoch'],row['last_val_epoch'],row['test_count'],row['process_mib'],row['ordinary_intervals'],row['median_ordinary_s'])
if __name__=='__main__':snapshot()
