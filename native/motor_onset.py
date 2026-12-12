"""R2-M read-only retrospective. Isolate the NumPy sampler. Never call train_step."""
from pathlib import Path
import ast, re, sys
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from motor_compare import inputs, BEST
from motor_xi_cpu import sha, save, stamp
from motor_capture import when
from motor_review import table, telemetry

def sample(u, cfg, raw):
    # Reproduce the exact sequence of NumPy sampling calls, including validation.
    scope={'np':np}
    code=(u/'train_actuator_diffsim.py').read_text()
    node,=[n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='sample_valid_indices']
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<pinned sampler>','exec'),scope)
    rng=np.random.default_rng(seed=0)
    def bounds(lengths):
        v=np.cumsum([0]+lengths).tolist()
        return list(zip(v[:-1],v[1:]))
    cols=['force_x','force_y','force_z','current3','vel1','vel2','vel3','vel4']
    frames=[pd.read_csv(u/f,usecols=cols) for f in cfg['datasets']]
    data=pd.concat(frames)
    assert np.isfinite(data.values).all()
    train=bounds(list(map(len,frames)))
    val=bounds([len(pd.read_csv(u/f)) for f in cfg['val_datasets']])
    assert (len(train),len(val),cfg['batch_size'],cfg['rollout_steps'],cfg['val_interval'])==(32,4,16,128,10)
    force=np.linalg.norm(data[cols[:3]].replace(-999,0).values,axis=1)>.01
    current=np.abs(data.current3.to_numpy())
    speed=np.abs(data[cols[-4:]].values).max(axis=1)
    counts=np.r_[0,force.astype(int).cumsum()]
    flags={a:int('degrade' in p) for (a,b),p in zip(train,cfg['datasets'])}
    ratios={int(i):float(v) for i,v in re.findall(r'Epoch (\d+): Loss=[^\n]+\n[^\n]*HasForceRatio=([\d.]+)%',raw)}
    checks=0
    rows={}
    for i in range(34701):
        start,t=scope['sample_valid_indices'](train,8,128,16,rng=rng)
        if not i%10:
            scope['sample_valid_indices'](val,8,128,16,rng=rng)
            rate=(counts[start+129]-counts[start+1]).mean()*100/128
            assert abs(rate-ratios[i])<=.005001,(i,rate,ratios[i])
            checks+=1
        if i>=33000:
            ix=start[:,None]+np.arange(128)
            rows[i]=dict(restricted_sequences=sum(flags[x] for x in t),distinct_trajs=len(set(t)),
                         padded_histories=int((start-t<8).sum()),max_abs_current3_mA=float(current[ix].max()),
                         max_abs_arm_velocity=float(speed[ix].max()))
    return rows,checks

def main(d,c,out):
    u,_,cfg,_=inputs(d,c)
    job,=d.parent.glob('NA-R2-motor-*')
    q,=d.parent.glob('motor-queue-*')
    src=job/'code/NeuralActuator'
    for p in ['configs/motor_condition.yaml','train_actuator_diffsim.py','evaluate_actuator.py','models/transformer.py']:
        assert sha(src/p)==sha(u/p)
    out.mkdir()
    events,=(src/'outputs').rglob('events.out*')
    time={}
    batch={}
    test={}
    scalars={'Loss/Train_Total':'total','Loss/Train_Arm':'arm','Loss/Train_Grip':'grip',
             'Loss/Train_Cond':'cond','Condition/Train_Accuracy':'train_acc',
             **{f'Tau/Std_J{x}':f'std{x}' for x in range(1,5)},
             **{f'MAE_Joints/train_j{x}_deg':f'j{x}' for x in range(1,5)}}
    fields={**{f'Test_Window/Max@{x}':f'max{x}' for x in [10,100,300,500,600]},
            **{f'Test/J{x}_deg':f'J{x}' for x in range(1,5)},
            'Test/Max_deg':'maxFull','Test/Grip_mm':'grip_mm','Condition/Test_Accuracy_J3':'accuracy',
            'Condition/Test_AUC_J3':'auc','Loss/Val_Total':'val','Loss/Val_Cond':'val_cond'}
    tasks=list(cfg['test_datasets'])
    tags=tuple(s.encode() for s in (*scalars,*fields,'Test_Task/'))
    for data in RawEventFileLoader(str(events)).Load():
        if not any(k in data for k in tags): continue
        e=Event.FromString(data)
        i=e.step
        for v in e.summary.value:
            tag=v.tag
            if tag=='Loss/Train_Total':
                assert i==len(time) and np.isfinite(v.simple_value)
                time[i]=(e.wall_time,v.simple_value)
            if tag in scalars and i>=33000:
                batch.setdefault(i,{})[scalars[tag]]=v.simple_value
            if i and i%100==0 and tag in fields:
                test.setdefault(i,{})[fields[tag]]=v.simple_value
                if tag=='Test/Max_deg':
                    test[i]['wall']=when(e.wall_time)
            if tag.startswith('Test_Task/') and tag.endswith('@100') and tag.split('/')[-1][0]=='J':
                k=tag.split('/')[1]
                test[i][k]=max(test[i].get(k,0),v.simple_value)
    capture=(d/'before.stat').read_text().splitlines()
    times=[pd.Timestamp(' '.join(line.split()[2:5])).timestamp() for line in capture]
    winner=min((i for i in time if time[i][0]<=min(times)),key=lambda i:time[i][1])
    assert winner==31165 and max(abs(x-time[winner][0]) for x in times)<1
    # Freeze the review at the last complete test in the 10:06 audit.
    full=[dict(step=i,**r) for i,r in test.items() if i<=46000 and set(fields.values()).union(tasks)<=set(r)]
    assert full[-1]['step']==46000
    assert [a['step'] for a in full]==list(range(100,full[-1]['step']+1,100))
    raw=(job/'train.log').read_text(errors='replace')
    samples,checks=sample(u,cfg,raw)
    blocks=re.split(r'\[Epoch (\d+)\] Running test set evaluation \(MJX\)\.\.\.',raw)
    txt={int(i):s.split('Training:',1)[0] for i,s in zip(blocks[1::2],blocks[2::2])}
    for a in full:
        i=a['step']
        a['train']=time[i][1]
        b=txt[i]
        flags=re.findall(r'^\s*pick_place_\w+\s+\|.*?N\(FALL\).*? (PASS|FAIL)',b,re.M)
        assert len(flags)==4
        a['position_ok']=all(z=='PASS' for z in flags)
        a['classification_ok']=a['accuracy']>=.999
        f=re.search(r'pick_place_object_200g_degrade @Full:.*?Force=([\d.]+)N',b)
        a['restricted200_N_3dp']=f[1] if f else 'NA'
        a['restricted200_N_2dp']=float(re.search(r'pick_place_object_200g_degrade\s+\|.*?\|\s*([\d.]+)N\(FALL\)',b)[1])
        # Conservative failure evidence. Do not infer a pass from rounded values.
        a['fails_force']=a['restricted200_N_2dp']>cfg['target_force_threshold']
        assert a['fails_force'],('Inspect unrounded per-task values',i)
    table(out/'curve.tsv',full)
    records=[]
    for i in range(33000,34701):
        b=batch[i]
        rec=dict(step=i,wall=when(time[i][0]),loss=b['total'],arm100=100*b['arm'],grip2=2*b['grip'],
                 cond100=100*b['cond'],batch_accuracy=b['train_acc'],
                 tau_std_mean=np.mean([b['std'+str(j)] for j in range(1,5)]),
                 **{f'J{j}_deg':b.get('j'+str(j),'NA') for j in range(1,5)},**samples[i])
        assert np.isclose(rec['loss'],rec['arm100']+rec['grip2']+rec['cond100'],rtol=1e-5)
        records.append(rec)
    table(out/'batches.tsv',records)
    df=pd.DataFrame(records).set_index('step')
    periods=[]
    for a,b in [(33000,34499),(34500,34554),(34555,34574),(34575,34593),(34594,34600),(34601,34699)]:
        block=df.loc[a:b].drop(columns='wall').apply(pd.to_numeric,errors='coerce')
        periods.append(dict(first=a,last=b,n=len(block),**block.median().to_dict(),
                          peak_cond100=block.cond100.max(),peak_current3=block.max_abs_current3_mA.max(),
                          peak_abs_speed=block.max_abs_arm_velocity.max()))
    table(out/'periods.tsv',periods)
    perf=pd.read_csv(q/'native-process.tsv',sep='\t')
    gpu=pd.read_csv(q/'motor-gpu.csv',skipinitialspace=True)
    lo,hi=time[34400][0],time[34700][0]
    def ranges(frame,t):
        z=frame.iloc[np.where((t>=lo)&(t<=hi))].select_dtypes(include='number')
        return dict(n=len(z),minimum=z.min().to_dict(),maximum=z.max().to_dict())
    resource={'process':ranges(perf,pd.to_datetime(perf.time).map(lambda t:t.timestamp())),
              'board':ranges(gpu,pd.to_datetime(gpu.timestamp).dt.tz_localize('Asia/Shanghai').map(lambda t:t.timestamp()))}
    assert min(a['n'] for a in resource.values())>0
    save(out/'evidence.json',dict(at=stamp(),snapshot=d.name,reference=c.name,sha256=sha(d/'weights'/BEST),
         best_train_inferred=winner,training_loss=time[winner][1],event_time=when(time[winner][0]),
         source_mtimes=list(map(when,times)),previous_loss=time[26500][1],event_count=len(time),
         tests=len(full),final_recorded_test=full[-1]['step'],force_failures=sum(r['fails_force'] for r in full),
         pass_class_and_position=sum(r['position_ok'] and r['classification_ok'] for r in full),
         sampling_checks=checks,resource_interval=[34400,34700],resource_times=[when(lo),when(hi)],resources=resource,
         alerts={k:len(re.findall(v,raw,re.I)) for k,v in dict(nan=r'\bnan\b',skipped=r'update skipped',
                   oom=r'out of memory|RESOURCE_EXHAUSTED|oom.kill',error=r'traceback|fatal error|segmentation fault').items()},
         live=telemetry(q)))
if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
