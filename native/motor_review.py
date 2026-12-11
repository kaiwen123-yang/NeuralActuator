"""Bounded read of original events and full tests. No training, SDK or device commands."""
from pathlib import Path
import re, subprocess, sys, csv, json, math
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from motor_xi_cpu import sha, stamp, save, CFG, REV
from motor_capture import when

def table(p, rows):
    with p.open('x') as f:
        w=csv.DictWriter(f, rows[0].keys(), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def run(*args):
    return subprocess.check_output(args,text=True).strip()

def telemetry(q):
    unit='na-r2-motor-original.service'
    props='ActiveState SubState Result MainPID NRestarts Restart RuntimeMaxUSec ExecMainStatus ExecMainStartTimestamp MemoryCurrent MemoryPeak MemoryHigh MemoryMax MemorySwapCurrent MemorySwapMax ControlGroup'
    s=dict(x.split('=',1) for x in run('systemctl','--user','show',unit,'--property='+','.join(props.split())).splitlines())
    cg_name=s.pop('ControlGroup','')
    if not cg_name or not cg_name.endswith('/'+unit):return dict(service=s)
    cg=Path('/sys/fs/cgroup'+cg_name)
    if not (cg/'cgroup.procs').exists():return dict(service=s)
    pids=(cg/'cgroup.procs').read_text().split()
    jobs={}
    for pid in pids:
        proc=Path('/proc')/pid
        args=(proc/'cmdline').read_bytes().split(b'\0')
        for role,name in dict(trainer='train_actuator_diffsim.py',monitor='monitor.py',observer='motor_follow.py',
                              serial='serial.sh',gpu='nvidia-smi',launcher='launch_motor.sh').items():
            if role in jobs or not any(Path(x.decode()).name==name for x in args[:4]):continue
            status=run('ps','-p',pid,'-o','etimes=,stat=,pcpu=,rss=,lstart=').split(maxsplit=4)
            jobs[role]=dict(pid=int(pid),elapsed_s=int(status[0]),stat=status[1],cpu_pct_lifetime=float(status[2]),rss_KiB=int(status[3]),start_local=status[4])
    counters={k:int((cg/k).read_text()) for k in ['memory.current','memory.peak','memory.swap.current'] if (cg/k).is_file()}
    return dict(service=s,processes=jobs,cgroup_bytes=counters,cgroup_events={k:int(v) for k,v in (x.split() for x in (cg/'memory.events').read_text().splitlines())},
                total_KiB={k[:-1]:int(v) for k,v,*_ in (l.split() for l in Path('/proc/meminfo').read_text().splitlines()) if k in ['MemTotal:','MemAvailable:','SwapTotal:','SwapFree:']},
                last_board=(q/'motor-gpu.csv').read_text().splitlines()[-1],
                last_process=(q/'native-process.tsv').read_text().splitlines()[-1])

def collect(root, dest):
    job,=root.glob('NA-R2-motor-*')
    q,=root.glob('motor-queue-*')
    src=job/'code/NeuralActuator'
    cfg=src/'configs/motor_condition.yaml'
    assert sha(cfg)==CFG and run('git','-C',src,'rev-parse','HEAD')==REV
    assert not run('git','-C',src,'diff','--name-only','HEAD','--','.')
    folder,=(src/'outputs/logs_motor_condition').glob('run_*')
    tb,=folder.glob('events.out.tfevents*')
    dest.mkdir(parents=True,exist_ok=False)
    fields=['Loss/Train_Total','Loss/Val_Total','Tau/MaxRange_Arm','Condition/Test_Accuracy_J3','Condition/Test_AUC_J3',
            'Test/J1_deg','Test/J2_deg','Test/J3_deg','Test/J4_deg','Test/Grip_mm']
    vals={k:{} for k in fields}
    buf=tuple(k.encode() for k in fields)
    for data in RawEventFileLoader(str(tb)).Load():
        if not any(k in data for k in buf):continue
        ev=Event.FromString(data)
        for v in ev.summary.value:
            if v.tag in vals:
                assert ev.step not in vals[v.tag],(ev.step,v.tag)
                vals[v.tag][ev.step]=(v.simple_value,ev.wall_time)
    train=vals[fields[0]]
    steps=list(train)
    assert steps==sorted(steps)
    log=(job/'train.log').read_text(errors='replace')
    alerts={k:len(re.findall(v,log,re.I)) for k,v in dict(nan=r'\bnan\b',skipped=r'update skipped',oom=r'out of memory|RESOURCE_EXHAUSTED|oom.kill',error=r'traceback|fatal error|segmentation fault').items()}
    rows=[]
    blocks=re.split(r'\[Epoch (\d+)\] Running test set evaluation \(MJX\)\.\.\.',log)
    targets=['pick_place_empty','pick_place_object_200g','pick_place_empty_degrade','pick_place_object_200g_degrade']
    for k,b in zip(blocks[1::2],blocks[2::2]):
        i=int(k)
        if any(i not in vals[tag] for tag in fields):continue
        b=b.split('Training:',1)[0]
        a=re.search(r'Acc=([\d.]+)% Prec=([\d.]+)% Rec=([\d.]+)% AUC=([\d.]+)',b)
        tasks={n:(float(f),s=='PASS') for n,f,s in re.findall(r'^\s*(pick_place_\w+)\s+\|.*?\|\s*([\d.]+)N\(FALL\).*? (PASS|FAIL)',b,re.M)}
        if not a or len(tasks)!=4:continue
        acc=vals[fields[3]][i][0]
        assert abs(float(a[1])-100*acc)<.0501
        pos=all(t[1] for t in tasks.values())
        # At 0.25 (rounded) use the original failure list. Do not round into a pass.
        failed=re.findall(r'^\s*-\s+(pick_place_\w+) @Full:\s*([^(]+)\(',b,re.M)
        force_fail=any('force=' in reason.lower() for n,reason in failed)
        f=max(t[0] for t in tasks.values())
        count=re.search(r'\[Per-task check\] (\d+) tasks still failing',b)
        complete=count and len(failed)==int(count[1])
        force_ok=False if f>.25 or force_fail else True if f<.25 or 'EARLY STOPPING:' in b or complete else None
        exact=re.search(r'pick_place_object_200g_degrade @Full:.*?Force=([\d.]+)N',b)
        r=dict(step=i,wall=when(vals[fields[3]][i][1]),train=train[i][0],val=vals[fields[1]][i][0],accuracy=acc,
               console_precision_pct=a[2],console_recall_pct=a[3],auc=vals[fields[4]][i][0],
               **{k.split('/')[1]:vals[k][i][0] for k in fields[5:]},
               **{k+'_N_2dp':tasks[k][0] for k in targets},restricted200_N_3dp=exact[1] if exact else 'NA',
               position_pass=pos,class_pass=acc>=.999,force_pass=force_ok,all_pass=bool(pos and acc>=.999 and force_ok))
        rows.append(r)
    assert len(rows)>=154 and all(r['step']==100*(j+1) for j,r in enumerate(rows))
    def totals(rs):
        return dict(tests=len(rs),position=sum(r['position_pass'] for r in rs),classification=sum(r['class_pass'] for r in rs),
                    both=sum(r['class_pass'] and r['position_pass'] for r in rs),force=sum(r['force_pass'] is True for r in rs),
                    unknown_force=sum(r['force_pass'] is None for r in rs),all_pass=sum(r['all_pass'] for r in rs),
                    min_restricted200_N_display=min(r[targets[-1]+'_N_2dp'] for r in rs))
    assert list(totals(rows[:154]).values())[:5]==[154,21,61,10,0]
    table(dest/'tests.tsv',rows)
    sampled=[dict(step=i,time=when(train[i][1]),loss=train[i][0],val=vals[fields[1]].get(i,('NA',))[0]) for i in steps if i%10==0 or i==steps[-1]]
    table(dest/'loss.tsv',sampled)
    fs=[(job/'train.log','train.log'),(folder/'log.txt','log.txt'),(tb,'TensorBoard'),(q/'motor.log','motor.log'),(q/'events.tsv','events.tsv')]
    fs.extend((f,f.name) for f in sorted((src/'outputs').glob('*.pkl')))
    files={}
    for f,label in fs:
        st=f.stat()
        files[label]=dict(bytes=st.st_size,modified=when(st.st_mtime))
        if f.suffix=='.pkl':files[label]['sha256']=sha(f)
    t=steps[-1]
    doc=dict(asof=stamp(),revision=REV,config=CFG,run=job.name,queue=q.name,events=(q/'events.tsv').read_text().splitlines(),
             exit_code=int((q/'queue.exit').read_text()) if (q/'queue.exit').exists() else None,
             produced=(job/'produced.sha256').exists(),evaluation_logs=(q/'motor-eval.log').exists(),completed_evaluations=len(list(job.glob('evaluated-*/complete.json'))),
             train_events=len(train),last_step=t,first_time=when(train[steps[0]][1]),last_time=when(train[t][1]),last_loss=train[t][0],
             last_tau_step=max(vals[fields[2]]),missing_train=t+1-len(steps),nonfinite_train=sum(not math.isfinite(x[0]) for x in train.values()),
             latest_complete_test=rows[-1],counts=totals(rows),first154=totals(rows[:154]),alerts=alerts,files=files,**telemetry(q))
    save(dest/'status.json',doc)
    print(json.dumps({k:v for k,v in doc.items() if k not in ['files','service','processes']}))
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11.5,6.4),layout='constrained')
    x=[r['step'] for r in rows]
    for ax,(tag,title,cut) in zip(axes.flat,[('train','Training loss',None),('val','Validation loss',None),('accuracy','J3 accuracy (%)',99.9),(targets[-1]+'_N_2dp','Restricted 200 g  |  Force MAE (N)',.25)]):
        if cut:
            ax.plot(x,[r[tag]*(100 if tag=='accuracy' else 1) for r in rows],color='#046D72',lw=1.3)
            ax.axhline(cut,c='#CC562F',ls='--',lw=1,label=f'Original threshold {cut}')
            ax.legend(frameon=False,loc='lower right',fontsize=9)
        else:
            evs=vals[fields[0 if tag=='train' else 1]]
            ax.semilogy(list(evs),[v[0] for v in evs.values()],lw=.55,c='#245788')
        ax.set_title(title,loc='left',fontsize=12)
        ax.grid(alpha=.17)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('Epoch (zero-based)')
    fig.suptitle('R2-M    /    {:,} training events    /    {} complete tests'.format(len(steps),len(rows)),fontsize=15)
    fig.savefig(dest/'training.png',dpi=155)
    plt.close(fig)
    return doc

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    collect(*map(Path,sys.argv[1:]))
