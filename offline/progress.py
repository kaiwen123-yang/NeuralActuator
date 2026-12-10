"""Export a bounded training snapshot. TensorBoard, console and device samples stay in the local run."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json, sys, os, hashlib, re, csv
import numpy as np
import pandas as pd
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from inventory import save,tab,KIT
from figures import plot_set,export,TEAL,SLATE,ORANGE,BLUE
CN=timezone(timedelta(hours=8))
def device(path):
    df=pd.read_csv(path,skipinitialspace=True,on_bad_lines='skip')
    df.columns=['time','gpu_pct','used_MiB','free_MiB','power_W','temp_C']
    df['time']=pd.to_datetime(df.time,format='%Y/%m/%d %H:%M:%S.%f',errors='coerce')
    for col in list(df)[1:]:df[col]=pd.to_numeric(df[col],errors='coerce')
    df=df.dropna(subset=['time','used_MiB','gpu_pct']).reset_index(drop=True)
    return df
def devstats(df):
    return dict(n=len(df),first=df.time.iloc[0].isoformat(),last=df.time.iloc[-1].isoformat(),
                initial_MiB=int(df.used_MiB.iloc[0]),peak_MiB=int(df.used_MiB.max()),
                min_free_MiB=int(df.free_MiB.min()),mean_util=float(df.gpu_pct.mean()),
                peak_util=float(df.gpu_pct.max()),peak_temp_C=int(df.temp_C.max()),
                peak_power_W=float(df.power_W.max()))
def events(path):
    acc=EventAccumulator(str(path),size_guidance={'scalars':0}).Reload()
    scalars=acc.Tags()['scalars']
    x={}
    for tag in scalars:
        if tag.startswith(('Loss/Train_','Loss/Val_','Metric/Train_','Metric/Val_','Test/','Condition/Test_','MAE_Joints/val_')):
            for v in acc.Scalars(tag):
                r=x.setdefault(v.step,dict(step=v.step))
                r[tag]=v.value
                if tag=='Loss/Train_Total':r['time']=v.wall_time
    df=pd.DataFrame(list(x.values())).sort_values('step')
    return df.dropna(subset=['time','Loss/Train_Total']).reset_index(drop=True)
def checksum(path):
    before=path.stat()
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    after=path.stat()
    if not before.st_size or before.st_mtime_ns!=after.st_mtime_ns:return None
    return h
def snapshot(q,chain,job,dest):
    dest.mkdir(parents=True,exist_ok=True)
    r1=q.parent
    runs=list(r1.glob('NA-R2-'+chain+'-*'))
    assert len(runs)==1
    run=runs[0];src=run/'code/NeuralActuator';out=src/'outputs'
    logs=sorted((out/('logs_'+job)).glob('run_*'))
    assert len(logs)==1,logs
    df=events(logs[0])
    info=device(q/(chain+'-gpu.csv'))
    cfg=src/'configs'/(job+'.yaml')
    config=yaml.safe_load(cfg.read_text())
    when=lambda t:datetime.fromtimestamp(float(t),CN).isoformat(timespec='seconds')
    now=datetime.now(CN)
    gap=np.diff(df.time)/np.diff(df.step)
    st=df.iloc[-1];val=df.dropna(subset=['Loss/Val_Total'])
    start=pd.Timestamp(datetime.fromtimestamp(float(df.time.iloc[0]),CN).replace(tzinfo=None))
    active=info[info.time>=start]
    details=dict(queue=q.name,chain=chain,run=run.name,job=job,asof=now.isoformat(timespec='seconds'),
        last_zero_based_step=int(st.step),observed_updates=len(df),epoch_limit=config['epochs'],
        first_train_event=when(df.time.iloc[0]),last_train_event=when(st.time),
        first_train_loss=float(df['Loss/Train_Total'].iloc[0]),latest_train_loss=float(st['Loss/Train_Total']),
        latest_val_step=int(val.step.iloc[-1]),latest_val_loss=float(val['Loss/Val_Total'].iloc[-1]),
        min_observed_val_loss=float(val['Loss/Val_Total'].min()),
        median_seconds_per_step=float(np.median(gap)),wall_seconds_per_step=float((st.time-df.time.iloc[0])/(st.step-df.step.iloc[0])),
        finite_train_loss=bool(np.isfinite(df['Loss/Train_Total']).all()),gpu_board=devstats(info),
        after_first_train_event=devstats(active) if len(active) else None,config_sha256=checksum(cfg),
        checkpoints={f.name:checksum(f) for f in sorted(out.glob(job+'_params*.pkl')) if f.name.startswith(job+'_params')})
    if 'Test/Max_deg' in df and df['Test/Max_deg'].notna().any():
        d=df.dropna(subset=['Test/Max_deg']).iloc[-1]
        details['latest_original_test']={k:float(v) for k,v in d.items() if k.startswith('Test/') and np.isfinite(v)}
        details['latest_original_test']['step']=int(d.step)
    # Keep exact event values. No rescaling, interpolation or smoothing.
    step=max(1,int(np.ceil(len(df)/2500)))
    sampled=df[(df.index%step==0) | df.index.isin([df.index[-1]]) | df.get('Test/Max_deg',pd.Series(np.nan,index=df.index)).notna()].copy()
    sampled['time']=sampled.time.map(when)
    sampled.to_csv(dest/'scalars.tsv',sep='\t',index=False,na_rep='NA')
    first_csv=r1.parent/'records/gpu-all.csv'
    r1samples=device(first_csv)
    details['r1_gpu_board']=devstats(r1samples)
    for name,x in [('r1_gpu',r1samples),('training_gpu',info)]:
        x.iloc[::max(1,int(np.ceil(len(x)/3000)))].to_csv(dest/(name+'.tsv'),sep='\t',index=False,na_rep='NA')
    save(dest/'progress.json',details)
    fig,ax=plot_set(2,1,'R2  ·  训练与验证损失',f'{job}    /    已记录 {len(df):,} 个训练值，横轴沿用作者从 0 开始的轮次。不同批次的损失会波动。',h=5.35,share=True)
    ax[0,0].plot(df.step,df['Loss/Train_Total'],c=BLUE,lw=.85);ax[0,0].set_ylabel('训练总损失')
    ax[1,0].plot(val.step,val['Loss/Val_Total'],c=ORANGE,marker='o' if len(val)<100 else None,ms=3)
    ax[1,0].set_ylabel('验证总损失');ax[1,0].set_xlabel('轮次')
    export(fig,dest,'loss')
    fig,ax=plot_set(2,1,'R2  ·  单卡资源占用',f'{chain}    /    NVIDIA 整卡采样，包含桌面和其他进程。竖虚线为首个训练损失写出时刻。',h=5.35,share=True)
    x=(info.time-info.time.iloc[0]).dt.total_seconds()/60
    for a,k,col,title in zip(ax.flat,['used_MiB','gpu_pct'],[TEAL,BLUE],['显存用量 (GiB)','GPU 利用率 (%)']):
        a.plot(x,info[k]/(1024 if k=='used_MiB' else 1),color=col,lw=1)
        a.axvline((start-info.time.iloc[0]).total_seconds()/60,c=SLATE,ls='--',lw=.9)
        a.set_ylim(0,16 if k=='used_MiB' else 102);a.set_ylabel(title)
    ax[1,0].set_xlabel('自本链启动起 (min)');export(fig,dest,'resources')
    print(json.dumps(details,indent=2))
if __name__=='__main__':snapshot(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],Path(sys.argv[4]).resolve())
