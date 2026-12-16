"""Generate a reproducible public snapshot without camera frames or device logs."""
import csv,datetime,os,json,shutil,sys
from pathlib import Path
import numpy as np
from recordings import HERE,ROOT,CONFIG,require,sha,dump,MANIFEST,REV
BASE=HERE.parent/'reports/piper5080-r2'
LABEL=dict(fixed="固定夹爪",moving="活动夹爪")
NAMES=dict(hold="保持起点",target="理想目标跟踪",nominal_pd="名义 PD · MJX",
           current_linear="线性电流 · MJX",neural="NeuralActuator · RAW")

def read(path):
    return json.loads(path.read_text())
def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def report(root,epochs,out):
    out.mkdir(exist_ok=True,parents=True)
    totals=[];trends=[];episodes=[];tracks={};joint=[];video=[]
    for name,epoch in epochs.items():
        folder=root/name
        test=read(folder/f'test_{epoch:06d}.json')
        require(test['epoch']==epoch and epoch%100==0,'test log')
        tag=f'at_{epoch:06d}'
        if not (folder/(tag+'.npz')).exists():
            info=read(folder/'best_test.json')
            tag='best_test' if info['epoch']==epoch else 'no_retained_prediction'
        data=read(BASE/(name+'_baselines.json'))['method']
        data.update(read(BASE/(name+'_gpu_mjx.json')))
        data['neural']=test['scores']
        raw=folder/(tag+'.npz')
        model=folder/(tag+'.pkl')
        trace=[json.loads(l) for l in (folder/'steps.jsonl').open() if l.endswith('\n')]
        require(len(trace)>epoch and all(i==row['epoch'] for i,row in enumerate(trace[:epoch+1])),'incomplete steps')
        trace=trace[:epoch+1]
        tracks[name]=dict(epoch=epoch,updates=len(trace),horizon=trace[-1]['h'],loss=trace[-1]['loss'],
                          grad_nonfinite=sum(not np.isfinite(z['grad_norm']) for z in trace),
                          bad_states=sum(z['fallbacks'] for z in trace),
                          passed=test['pass_all'],snapshot_sha256=sha(model) if model.exists() else None,prediction_sha256=sha(raw) if raw.exists() else None,
                          first_update=trace[0]['stamp'],last_update=trace[-1]['stamp'],
                          last50_median_update_s=round(float(np.median([r['seconds'] for r in trace[-50:]])),6))
        for i in range(0,len(trace),10):
            t=trace[i]
            trends.append(dict(group=name,epoch=i,steps=t['h'],loss=t['loss'],gradient_norm=t['grad_norm'],
                    validation=t.get('val','NA'),max_mean_axis=t.get('test','NA'),worst_axis=t.get('test_worst','NA'),
                    worst_finger=t.get('grip_worst','NA')))
        for alg,bywindow in data.items():
            for window,score in bywindow.items():
                if not score:continue
                ref=test['scores'][window]
                require(list(score['tasks'])==list(ref['tasks']) and score['steps']==ref['steps'],'mismatched set')
                fields=dict(group=name,method=alg,epoch=epoch if alg=='neural' else 'NA',window=window)
                totals.append(dict(**fields,files=score['files'],steps=score['steps'],arm_deg=score['mean_arm_deg'],
                       finger_mm=score['mae'][6],worst_arm_deg=score['worst_arm_deg'],worst_finger_mm=score['worst_slide_mm']))
                for key,values in score['tasks'].items():
                    require(values['n']==ref['tasks'][key]['n'],'unequal length')
                    episodes.append(dict(**fields,recording=key,steps=values['n'],
                        **{f'J{i+1}_deg':v for i,v in enumerate(values['mae'][:6])},slide_mm=values['mae'][6],
                        peak_joint_deg=max(values['peak'][:6])))
        if raw.exists():
            with np.load(raw,allow_pickle=False) as z:
                u=np.concatenate([z[k] for k in z.files if k.endswith('_u')])
                u=u[np.isfinite(u).all(1)]
                require(len(u)==test['scores']['segmented']['steps'],'prediction count')
                tracks[name]['clip_fraction']=(np.abs(u)>=np.array([5.]*6+[1.5])).mean(0).tolist()
        dump(out/(name+'_scores.json'),test)
        for file in sorted((ROOT.parent/'deliverables02').glob('*_'+tag+f'_e{epoch:06d}.json')):
            rec=read(file)
            if rec['source_predictions_sha256']!=sha(raw):continue
            require(sha(file.with_suffix('.mp4'))==rec['sha256'],'movie mismatch')
            video.append(rec)
    table(out/'by_method.tsv',totals); table(out/'by_trial.tsv',episodes);table(out/'history.tsv',trends)
    dump(out/'checkpoint.json',dict(source=REV,manifest=MANIFEST,tracks=tracks,local_video_receipts=video))
    text=['# 个人 RTX 5080 · 测试快照','',
          '以下为同一批测试文件的分段滚动，两个物理对照和网络均用个人 RTX 5080 的 MJX。各文件对有效预测步求平均，再对文件等权。断段重新用真实起姿初始化。单指使用毫米，六轴平均使用度。早停按每条轨迹的最差单轴和单指分别判断。原版用测试数据监控和选模，分数不能解释为独立盲测。','',
          '[分窗口](by_method.tsv) · [逐轨迹与各轴](by_trial.tsv) · [训练和梯度](history.tsv) · [检查点和本机视频校验](checkpoint.json)','']
    for name,row in tracks.items():
        text.extend([f'## {LABEL[name]} · 零基第 {row["epoch"]} 轮','',
          f'已进行 {row["updates"]} 次更新，窗口 {row["horizon"]}，当前检查点{"达到" if row["passed"] else "未达到"}分段早停条件。','',
          '| 方法 | 分段六轴 MAE（°） | 分段单指 MAE（mm） | 100 步六轴（°） | 300 步六轴（°） | 600 步六轴（°） |',
          '|---|---:|---:|---:|---:|---:|'])
        for key,title in NAMES.items():
            vals={r['window']:r for r in totals if r['group']==name and r['method']==key}
            full=vals['segmented']
            text.append(f"| {title} | {full['arm_deg']:.5f} | {full['finger_mm']:.5f} | "+
                        ' | '.join(f"{vals[k]['arm_deg']:.5f}" for k in ('100','300','600'))+' |')
        text.extend(['',f"分段评估覆盖 {full['files']} 条、{full['steps']:,} 个有效步。600 步仅 {vals['600']['files']} 条。",''])
    text.extend(['线性电流组没有夹爪电流，夹爪为被动响应。理想跟踪直接读取每步已记录目标。所有组均不代表未知未来命令的预测或实机策略性能。原始视频与模型参数只在本地保存。',''])
    if all(v['prediction_sha256'] for v in tracks.values()) and all(v['epoch'] in (100,500,1000,2000,5000,10000,20000,30000) for v in tracks.values()):
        text.extend(['[按作者七个时间窗口评估](windows.md) · 从各文件的首段和最长连续段分别计算，各窗口沿用同一段的起点。',''])
    (out/'README.md').write_text('\n'.join(text))
    print(json.dumps(tracks,indent=2))
if __name__=='__main__':
    run=ROOT/sys.argv[1]; ep=int(sys.argv[2])
    report(run,{k:ep for k in CONFIG},BASE/f'e{ep:06d}')
