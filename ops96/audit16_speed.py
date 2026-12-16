"""CPU accounting of complete update intervals, using concurrent GPU process telemetry and real training logs."""
from audit16_capture import *
from history import events,window
from statistics import mean,median
import math,psutil,time
def details(c,start,stop,stream=None):
    m=getread(c);cfg=read(PUBLIC/'r0/jobs.json')[c]['settings']
    run=ROOT/'runs'/m['run_id']
    z=stream or events(ROOT/m['output_path']/('logs_'+m['job']))
    assert all(i in z and math.isfinite(z[i]['Loss/Train_Total']) for i in range(start,stop+1))
    hz,={window(cfg,i) for i in range(start,stop+1)}
    iv=[i for i in range(start,stop) if i%cfg['val_interval']==0]
    it=[i for i in range(start,stop) if i>0 and i%cfg['eval_interval']==0]
    assert all('Loss/Val_Total' in z[i] for i in iv) and all('Test/Max_deg' in z[i] for i in it)
    assert start>0 and stop-start>=100 and (stop-start)%100==0
    dt=lambda i:z[i+1]['time']-z[i]['time']
    a=z[start]['time'];b=z[stop]['time']
    valid=mean(dt(i) for i in iv if i not in it)
    base=mean(dt(i) for i in range(start,stop) if i not in iv)
    val_s=(valid-base)*len(iv)
    test_s=sum(dt(i)-valid for i in it)
    assert abs(val_s+test_s+base*(stop-start)-(b-a))<.01
    stamp=lambda x:datetime.fromtimestamp(x,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    counts=[];dates=[];cpu=[];pwr=[];gpu=[];bw=[];ram=[]
    with (run/'samples.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            u=float(row['unix_s'])
            if u<a:continue
            if u>b:break
            dates.append(u);counts.append(int(row['compute_processes']));cpu.append(float(row['cpu_pct']))
            gpu.append(float(row['gpu_pct']));ram.append(float(row['process_mib']))
            if row.get('watts'):pwr.append(float(row['watts']))
            if row.get('mem_busy'):bw.append(float(row['mem_busy']))
    assert dates
    diffs=np.diff([a,*dates,b])
    return dict(code=c,run=m['run_id'],mjx=m.get('mjx') or '3.17.0',first=start,last=stop,
        from_cst=stamp(a),to_cst=stamp(b),events=stop-start,horizon=hz,batch=cfg['batch_size'],
        wall_s=b-a,events_h=3600*(stop-start)/(b-a),ordinary_step_s=base,
        evals=len(it),eval_extra_per_cycle_s=test_s/len(it),validation_extra_per_100_s=100*val_s/(stop-start),
        ordinary_share=base*(stop-start)/(b-a),validation_share=val_s/(b-a),test_share=test_s/(b-a),
        telemetry_samples=len(counts),largest_gap_s=float(max(diffs)),gpu_process_count_min=min(counts),gpu_process_count_max=max(counts),
        standalone=bool(max(counts)==min(counts)==1 and max(diffs)<2.5 and min(ram)>0),
        gpu_pct=mean(gpu),process_cpu_pct=mean(cpu),process_mib=max(ram),
        mean_power_w=mean(pwr) if pwr else None,mean_memory_busy_pct=mean(bw) if bw else None)
def main():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    data=[]
    for c,i,j in [('W1',100,200),('W1',200,300),('W1',300,400),('W1',1000,1200),
        ('W2',3200,3800),('W2',3900,4400),('W2',6000,8000),
        ('S1',7800,8300),('S1',8400,8800),('S1',10200,12200),('W4',6900,8900),('U2',21200,23200)]:
        row=details(c,i,j);data.append(row)
        print(c,i,j,*(round(row[k],4) for k in ['events_h','ordinary_step_s','eval_extra_per_cycle_s','ordinary_share','test_share']),row['standalone'],flush=True)
    assert all(r['standalone'] for r in data[:3])
    tab(OUT/'timings.tsv',data)
    diag=[]
    for name in ['weight_all-vr5__hso','force_sensor-iwdqqwrb']:
        d=ROOT/'diagnostics'/name
        rows=read(d/'passed.json')['updates'];samples=tsv(d/'samples.tsv')
        assert all(int(r['compute_processes'])<=1 for r in samples)
        for h in [128,256,320]:
            good=[r for r in rows if r['window']==h and r['accepted'] and r['grad_finite'] and r['x64']]
            assert len(good)>=2 and all(r['max_param_delta']>0 for r in good)
            diag.append(dict(config=name.split('-')[0],window=h,batch=good[0]['batch'],updates=len(good),
                successful_sync_median_s=median(r['update_s'] for r in good),pids_max=max(int(r['compute_processes'])for r in samples),
                complete_cycle=False,tag=name,boot_version='3.17.0',launch_sha256=sha(d/'launch.json'),updates_sha256=sha(d/'passed.json')))
    tab(OUT/'solo-diagnostic.tsv',diag)
    w2=data[6];w3cfg=read(PUBLIC/'r0/jobs.json')['W3']['settings']
    assert w3cfg['eval_interval']==50
    w3speed=3600/(3600/w2['events_h']+w2['eval_extra_per_cycle_s']/100)
    write(OUT/'speed.json',dict(at=now(),w1_solo_steady_rate=720000/sum(x['wall_s'] for x in data[1:3]),
        w2_rate=w2['events_h'],w3_estimated_rate=w3speed,
        w2_four_to_five_ratio=data[5]['events_h']/data[4]['events_h'],s1_four_to_five_ratio=data[8]['events_h']/data[7]['events_h'],
        current_four=['W2','W4','S1','U2'],note='NVML compute count includes an MPS service. Different windows, builds and jobs must not be treated as a matched speed ratio.'))
if __name__=='__main__':main()
