"""Read original W2 scalar times and report bounded scheduling scenarios, without changing any training."""
from common import *
from history import events,window
from statistics import median,mean
from datetime import timedelta
import psutil,math,re,yaml
DEST=PUBLIC/'parallel/evening-20261215'
def report():
    assert not sys.flags.optimize and os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
    configs=read(PUBLIC/'r0/jobs.json')
    def cfg(c):
        f=SRC/('configs/'+JOBS[c][0]+'.yaml')
        assert sha(f)==configs[c]['config_sha256']
        return yaml.safe_load(f.read_text())
    a,b=cfg('W2'),cfg('W3')
    for k in ('batch_size','test_datasets','train_eval_datasets','val_interval','rollout_steps','eval_ema_params'):
        assert a[k]==b[k],k
    assert (a['eval_interval'],b['eval_interval'],a['val_interval'])==(100,50,10)
    assert a['epochs']==30000 and b['epochs']==15000 and b['resume_from']=='outputs/weight_all_ft1_params_best_test.pkl'
    assert read(STATE/'jobs/W3.json')['status']=='pending'
    m=read(STATE/'jobs/W2.json')
    assert m['status']=='training' and m['upstream_commit']==REV
    d=ROOT/'runs'/m['run_id']
    ds=events(ROOT/m['output_path']/('logs_'+m['job']))
    ids=sorted(i for i,r in ds.items() if 'time' in r)
    assert ids==list(range(len(ids))) and ids[-1]>5025
    end=ids[-1]
    def gap(i):return ds[i+1]['time']-ds[i]['time']
    def stamp(t):return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    assert window(a,4999)==256 and all(window(a,i)==320 for i in range(5000,end+1))
    assert all(math.isfinite(ds[i]['Loss/Train_Total']) for i in ids)
    assert all(math.isfinite(ds[5000][k]) for k in ['Loss/Val_Total','Test/Max_deg','Test/Max_deg_ema'])
    records=[dict(epoch=i,at=stamp(ds[i]['time']),window=window(a,i),train=ds[i]['Loss/Train_Total'],
                  validation=ds[i].get('Loss/Val_Total'),raw_max=ds[i].get('Test/Max_deg'),ema_max=ds[i].get('Test/Max_deg_ema'),
                  delta_seconds=gap(i-1)) for i in (4900,4999,5000,5001,end)]
    tab(DEST/'W2-transition.tsv',records)
    text=(d/'console.log').read_text(errors='replace').split('[Epoch 5000] Running test set evaluation (MJX)...')[-1]
    tasks=re.findall(r'\[\s*(\d+)/9\]\s+(\S+?)\.\.\.\s+@\d+:',text)
    assert [int(x[0]) for x in tasks[:18]]==list(range(1,10))*2 and tasks[:9]==tasks[9:18]
    others=read(PUBLIC/'parallel/o1-20261215/admission.json')
    proc=psutil.Process(others['pid'])
    assert others['mode']=='waiting' and proc.cmdline()[-2:]==[str(ROOT/'o15/o15_lane.py'),'arm'] and not proc.children()
    assert read(STATE/'jobs/O1.json')['status']=='pending'
    metrics={}
    for c in ['W2','S1','W4','U2']:
        tests=tsv(PUBLIC/'r2'/c/'tests.tsv')
        row=tests[-1]
        info=dict(epoch=int(row['epoch']),raw=float(row['Test/Max_deg']),finger=float(row['Test/Grip_mm']))
        for tag,key in [('joint','Test/Max_deg'),('finger','Test/Grip_mm')]:
            info[tag+'_prior5']=mean(float(r[key]) for r in tests[-10:-5])
            info[tag+'_last5']=mean(float(r[key]) for r in tests[-5:])
        info['best']=min(float(t['Test/Max_deg']) for t in tests)
        if c in ('W2','S1'):
            data=tsv(PUBLIC/'parallel/cpu-20261212/training'/c/'latest_tasks.tsv')
            assert all(int(x['epoch'])==info['epoch'] for x in data)
            for w in ('100','300','600' if c=='W2' else '500'):
                v=[float(r['Force']) for r in data if r['test_window']==w and not r['task'].endswith(('_ref','_no_force'))]
                assert len(v)==(7 if c=='W2' else 6)
                info['force_N_'+w]=mean(v)
        metrics[c]=info
    write(DEST/'metrics.json',dict(at=now(),periodic_only=True,checks=metrics,waiting_O1_pid=proc.pid))
    ordinary=[gap(i) for i in range(5001,end) if i%10]
    usual=median(ordinary)
    extra=median([gap(i) for i in range(5010,end,10) if i%100])-usual
    costs=[]
    for j in range(4600,5001,100):
        norm=median(gap(i) for i in range(j-90,j) if i%10)
        costs.append(gap(j)-(norm if j!=5000 else usual)-extra)
    evaluation=median(costs)
    rates=[3600/(usual+extra/cfg['val_interval']+evaluation/cfg['eval_interval']) for cfg in [a,b]]
    t=ds[end]['time'];remain=(datetime.fromisoformat('2026-12-17T22:00:00+08:00').timestamp()-t)/3600
    def scenario(w2,w3):
        h=(w2-end-1)/rates[0];h3=w3/rates[1]
        return dict(w2_total=w2,w3_total=w3,w2_hours=h,w3_hours=h3,w2_training_end=stamp(t+h*3600),
            chain_with_one_hour_overhead=stamp(t+(h+h3+1)*3600))
    doc=dict(at=now(),epoch=end,sample_time=stamp(t),ordinary_events=len(ordinary),median_ordinary_s=usual,
         validation_extra_s=extra,eval_extra_s=evaluation,latest_5_test_extras_s=costs,
         w2_full_320_cycle_observed=(end>=5100),w2_estimated_events_h=rates[0],w3_estimated_events_h=rates[1],
         w3_measured=False,assumptions='Four active jobs; same ordinary cost and same task sets, W3 tests every 50; one hour total for qualification, two final raw and EMA passes, handoff and publication. No estimate of early-stop probability.',
         scenarios=[scenario(x,y) for x,y in [(10000,5000),(15000,7500),(30000,15000)]],
         w3_max_steps_by_dec17_if_w2_10000=int(max(0,(remain-1-(10000-end-1)/rates[0])*rates[1])))
    write(DEST/'eta.json',doc);print(doc)
if __name__=='__main__':report()
