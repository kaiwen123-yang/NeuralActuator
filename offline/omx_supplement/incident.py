"""Read-only WSL incident reconstruction. Never call the training program."""
import os,sys,re,hashlib,json,subprocess,datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from force_only_21 import REV,sha
X,T,Q,S,A,R=[Path(os.environ[k]) for k in ('X','T','Q','S','A','R1')]
E=A/'evidence';O=A/'tables'
for p in (E,O):p.mkdir(exist_ok=True,parents=True)
CN=dt.timezone(dt.timedelta(hours=8))
def clock(t):return dt.datetime.fromtimestamp(t,CN).isoformat(timespec='milliseconds')
def save(name,d):(E/name).write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def logcheck(file):
    lines=file.read_text(errors='replace').splitlines()
    pattern=r'ran out of memory|RESOURCE_EXHAUSTED|KeyboardInterrupt|Killed process|oom.kill|Traceback \(most recent|FATAL ERROR|NaN loss at|segmentation fault|No space left'
    hits=[(n,x) for n,x in enumerate(lines,1) if re.search(pattern,x,re.I)]
    nr,line=hits[0];assert 'GPU_0_bfc' in line and '7001059328' in line
    assert any('XlaRuntimeError' in x and '7001059224' in x for _,x in hits)
    assert not any(re.search('KeyboardInterrupt|Killed process|NaN loss at|No space left',x,re.I) for _,x in hits)
    assert '2000/100000' in line
    trace='\n'.join(lines[nr-3:]).replace(str(T),'$R2').replace(str(R),'$R1')
    assert 'line 1786, in main' in trace
    trace='\n'.join(x.rstrip() for x in trace.splitlines())
    return dict(sha256=sha(file),first_line_after_cr_split=nr,first_oom=line[line.index('2026-12-10 21:03:34'):].strip()),trace
def main():
    root=T/'code/NeuralActuator';out=root/'outputs'
    exp,=(out/'logs_weight_all').glob('run_*')
    checks={}
    for fn in [T/'train.log',Q/'weight.log']:
        checks[fn.name],trace=logcheck(fn)
    (E/'first_error.txt').write_text(trace.strip()+'\n')
    assert (T/'train.log').read_bytes() in (Q/'weight.log').read_bytes()
    ev=EventAccumulator(str(exp),size_guidance={'scalars':0}).Reload()
    tags=ev.Tags()['scalars']
    events={k:ev.Scalars(k) for k in tags}
    bad=[k for k,v in events.items() if any(not np.isfinite(o.value) for o in v)]
    assert not bad
    keys=['Loss/Train_Total','Loss/Val_Total','Metric/Train_MAE_Force','Metric/Val_MAE_Force',
          'Test/J1_deg','Test/J2_deg','Test/J3_deg','Test/J4_deg','Test/Grip_mm','Test/Max_deg']
    snapshots={}
    for key in keys:
        v=events[key]; best=min(v,key=lambda s:s.value)
        snapshots[key]=dict(n=len(v),step=v[-1].step,value=v[-1].value,wall=clock(v[-1].wall_time),min_step=best.step,min_value=best.value)
    tr=events[keys[0]];assert [o.step for o in tr]==list(range(2000))
    assert events[keys[1]][-1].step==1990 and events['Test/Max_deg'][-1].step==1900
    tb=pd.DataFrame(dict(step=[z.step for z in tr],timestamp=[clock(z.wall_time) for z in tr])).set_index('step')
    for key in keys:tb[key]=pd.Series({o.step:o.value for o in events[key]})
    tb.to_csv(O/'r2_training.tsv',sep='\t',na_rep='NA')
    gpu=pd.read_csv(Q/'weight-gpu.csv',skipinitialspace=True);gpu.columns=['time','util_pct','used_MiB','free_MiB','power_W','temp_C']
    for col in gpu.columns[1:]:
        gpu[col]=pd.to_numeric(gpu[col],errors='coerce')
    missing=gpu[gpu.util_pct.isna()].time.tolist()
    gpu['time']=pd.to_datetime(gpu['time'],format='%Y/%m/%d %H:%M:%S.%f')
    gpu[gpu.time>='2026-12-10 20:55:00'].to_csv(O/'r2_gpu_tail.tsv',sep='\t',index=False)
    oom=pd.Timestamp('2026-12-10 21:03:34.757509')
    near=gpu[gpu.time<oom].iloc[-1];after=gpu[gpu.time>oom].iloc[0]
    def sample(z):return dict(time=str(z.time),used_MiB=int(z.used_MiB),free_MiB=int(z.free_MiB),gpu_pct=int(z.util_pct))
    qrows=(Q/'events.tsv').read_text().splitlines()
    assert qrows[-2].endswith('\tweight\ttrain_failure=1') and qrows[-1].endswith('\tqueue\texit=1')
    syslog=subprocess.check_output(['journalctl','-k','--since','2026-12-10 19:26:16','--until','2026-12-10 21:03:50','-o','short-iso-precise','--no-pager'],text=True)
    dxg=[re.sub(r'^(\S+) \S+ ',r'\1 ',s) for s in syslog.splitlines() if 'create_allocation' in s]
    host=[s for s in syslog.splitlines() if re.search('oom.kill|Out of memory|Killed process|segfault|NVRM: Xid|I/O error|EXT4-fs error',s,re.I)]
    if dxg:(E/'kernel_dxg.txt').write_text('\n'.join(dxg)+'\n')
    slices={}
    for name in ['system.slice','user.slice']:
        p=Path('/sys/fs/cgroup')/name/'memory.events'
        if p.exists():slices[name]={k:int(v) for k,v in (l.split() for l in p.read_text().splitlines())}
    cfg=root/'configs/weight_all.yaml';doc=yaml.safe_load(cfg.read_text())
    assert doc['curriculum_steps']==[128,256] and doc['curriculum_epochs']==[2000,5000]
    for p in (root,S):
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=p,text=True).strip()==REV
        subprocess.run(['git','diff','--exit-code','HEAD','--','.'],cwd=p,check=True)
    assert sha(cfg)==sha(S/'configs/weight_all.yaml')
    # Recalculate CSV checks without writing into the original audit tree.
    kit=Path(os.environ['KIT'])
    manifest={p:h for h,p in [line.split('  ',1) for line in (kit/'csv_git_blobs.txt').read_text().splitlines()]}
    for src in [root,S]:
        for p,h in manifest.items():
            raw=(src/p).read_bytes()
            assert hashlib.sha1(('blob '+str(len(raw))).encode()+b'\0'+raw).hexdigest()==h
    fields=[f'{s}{i}' for s in ('goal_pos','pos','current','vel','volts','temp') for i in range(1,6)]+['timestamp','goal_aperture','aperture','force_x','force_y','force_z']
    n=0
    for f in doc['datasets']:
        df=pd.read_csv(root/f);assert np.isfinite(df[fields].to_numpy()).all() and (np.diff(df.timestamp)>0).all();n+=len(df)
    ckpt={}
    for name in ('last','best_test','best_train','best_val'):
        f=out/('weight_all_params_'+name+'.pkl')
        assert sha(f)==sha(exp/(name+'_params.pkl'))
        ckpt[name]=dict(bytes=f.stat().st_size,sha256=sha(f),mtime=clock(f.stat().st_mtime))
    traintext=(exp/'log.txt').read_text()
    last_saved=int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',traintext)[-1])
    assert last_saved==1900 and not (T/'produced.sha256').exists()
    fileids={p.name:sha(p) for p in [Q/'events.tsv',Q/'weight-gpu.csv',Q/'runtime.txt',exp/'log.txt',R/'serial.log',cfg,root/'train_actuator_diffsim.py']}
    fileids['TensorBoard_events']=sha(next(exp.glob('events.out.tfevents.*')))
    evidence=dict(training=T.name,queue=Q.name,r1=R.name,upstream=REV,queue_events=qrows,logs=checks,source_sha256=fileids,
      training_data=dict(csv_blobs_per_tree=len(manifest),train_files=len(doc['datasets']),train_rows=n,finite_selected_fields=True,monotonic_timestamps=True),
      tensorboard=dict(tags=len(tags),nonfinite_tags=bad,scalars=snapshots),checkpoint=ckpt,last_periodic_step=last_saved,
      failure=dict(zero_based_epoch=2000,window_before=128,window_attempted=256,batch=16,allocation_bytes=7001059224,rounded_bytes=7001059328,
      trace='GPU_0_bfc / XlaRuntimeError RESOURCE_EXHAUSTED at train_actuator_diffsim.py:1786',
      last_loss_to_oom_s=round(oom.tz_localize(CN).timestamp()-tr[-1].wall_time,6),compile_time_measured=False),
      gpu=dict(samples=len(gpu),unavailable_util_samples=missing,peak_used_MiB=int(gpu.used_MiB.max()),max_util_pct=int(gpu.util_pct.max()),min_free_MiB=int(gpu.free_MiB.min()),
      before_error=sample(near),after_error=sample(after),end=sample(gpu.iloc[-1]),preallocate=False),
      wsl=dict(kernel=os.uname().release,window='2026-12-10 19:26:16 to 21:03:50 +08',dxg_create_failed=sum('send_create_allocation failed' in s for s in dxg),dxg_ioctl_minus75=sum('Ioctl failed: -75' in s for s in dxg),
      first=dxg[0].split()[0] if dxg else None,last=dxg[-1].split()[0] if dxg else None,host_failure_matches=len(host),current_cgroup_counters=slices))
    save('r2_incident.json',evidence)
    print(json.dumps({k:evidence[k] for k in ['failure','gpu','wsl','training_data']},indent=2))
if __name__=='__main__':main()
