"""D54 closure audit and learning-rate timeline, without edits to original status or logs."""
from fu_snapshot import *
from history import events,window
from statistics import median
import math
def main():
    checkcpu()
    ledgers={}
    for c in CASES:
        folder,v=frozen(c);r=ROOT/'runs'/v['run_id'];m=read(STATE/'jobs'/(c+'.json'))
        assert m['run_id']==CASES[c] and m['status']=='failed' and m['training_exit_code']==read(r/'exit.json')['exit_code']==(139 if c=='F1' else 143)
        src=ROOT/m['training_path'];source_ok(src)
        logs=src/'outputs'/('logs_'+m['job']);ds=events(logs)
        train=sorted(e for e,row in ds.items() if 'time' in row)
        assert train==list(range(len(train)))
        tests=sorted(e for e in train if 'Test/Max_deg' in ds[e]);assert tests[-1]==v['last_epoch']
        assert min(tests,key=lambda k:ds[k]['Test/Max_deg'])==v['best_test_epoch']
        assert all(math.isfinite(ds[e]['Loss/Train_Total']) for e in train)
        log=next(logs.glob('run_*/log.txt')).read_text(errors='replace')
        stats={int(i):[float(z) for z in values.split(',')] for i,values in re.findall(r'\[DEBUG Epoch (\d+)\] Torque Statistics \(Nm\):\s+Mean: \[([^\]]+)\]',log)}
        cfg=read(PUBLIC/'r0/jobs.json')[c]['settings']
        assert cfg['epochs']==100000 and 'lr_decay_epochs' not in cfg and cfg['lr_schedule']=='cosine' and cfg['lr_warmup_epochs']==1000
        rates=[]
        def lr(k):
            a=float(cfg['lr']);w=cfg['lr_warmup_epochs']
            return a*((.01+.99*k/w) if k<w else (.1+.45*(1.+math.cos(math.pi*min((k-w)/(cfg['epochs']-w),1.)))))
        for i in tests:
            row=ds[i]
            vals=stats[i]
            rates.append(dict(epoch=i,wall_time=datetime.fromtimestamp(row['time'],timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                horizon=window(cfg,i),lr_if_no_skips=lr(i),
                train_loss=row['Loss/Train_Total'],validation_loss=row['Loss/Val_Total'],
                previous100_train_median=median(ds[q]['Loss/Train_Total'] for q in range(i-99,i+1)),
                test_max_deg=row['Test/Max_deg'],grip_mm=row['Test/Grip_mm'],**{f'tau{j+1}_mean':v for j,v in enumerate(vals)}))
        tab(PUB14/(c+'-timeline.tsv'),rates)
        z=Path(tempfile.mkdtemp(dir=BASE14,prefix=c+'-after-'))
        for f in [r/'console.log',r/'launch.json',r/'exit.json',r/'samples.tsv',r/'original.yaml',r/'dependencies.txt',next(logs.glob('run_*/log.txt')),next(logs.glob('run_*/events.out.*')),STATE/'jobs'/(c+'.json')]:
            shutil.copyfile(f,z/f.name);assert sha(f)==sha(z/f.name)
        for role,x in v['hashes'].items():assert sha(src/'outputs'/(m['job']+'_params_'+role+'.pkl'))==x['sha256']
        cursor=read(PUBLIC/'r2'/c/'progress.json')
        ledgers[c]=dict(job=m['job'],run_id=m['run_id'],source=REV,status='operator_interrupted',formal_completion=False,
            exit_code=m['training_exit_code'],ended_at=m['training_finished'],last_logged_epoch=train[-1],events=len(train),
            earlier_observer_epoch=cursor['epoch'],tests=len(tests),periodic_weight_epoch=tests[-1],best_epoch=v['best_test_epoch'],
            original_manifest_sha256=sha(STATE/'jobs'/(c+'.json')),test_table_sha256=sha(PUB14/(c+'-timeline.tsv')),
            closed_log_sha256=sha(r/'console.log'),training_events_sha256=sha(next(logs.glob('run_*/events.out.*'))),
            loss_nonfinite=sum(not math.isfinite(ds[i]['Loss/Train_Total']) for i in train),no_equivalent_resume=True)
        print(c,ledgers[c],flush=True)
    write(PUB14/'closed.json',dict(at=now(),platform='D54',jobs=ledgers))
if __name__=='__main__':main()
