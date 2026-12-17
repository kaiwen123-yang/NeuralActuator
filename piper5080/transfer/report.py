"""Point-in-time aggregate for A (previous scratch) and B on matched PiPER recordings."""
from pathlib import Path
import argparse, csv, json
import numpy as np
from recordings import ROOT,HERE,Split,sha,dump,require,CONFIG
from snapshot import table,read
from evaluate import SCALE

R2=HERE.parent/'reports/piper5080-r2'
REPORT=HERE.parent/'reports/piper5080-b'
RUN=ROOT/'routeB01'
OLD=ROOT.parent/'private02/primary02'
GR={'fixed':'固定夹爪','moving':'活动夹爪'}
LABELS={'A':'A 从头训练','B0':'B 迁移初值','B':'B 微调','PD':'名义 PD','target':'直接读取目标'}
TIME=[1,10,30,100,200,300,400,500,600]

def row_numbers(v):
    return dict(arm_deg=float(np.mean(v[:6])),finger_mm=float(v[6]),
                **{f'J{i+1}_deg':float(v[i]) for i in range(6)})

def method_files(mode,step):
    root=ROOT.parent/'private02'
    return {'A':OLD/mode/'at_000500.npz','B0':RUN/mode/'at_000000.npz',
            'B':RUN/mode/f'at_{step:06d}.npz','PD':root/f'{mode}_gpu_mjx_nominal_pd.npz',
            'target':root/f'{mode}_target.npz'}

def archived(mode,step):
    return {'A':read(OLD/mode/'test_000500.json')['scores']['segmented'],
            'B0':read(RUN/mode/'test_000000.json')['scores']['segmented'],
            'B':read(RUN/mode/f'test_{step:06d}.json')['scores']['segmented'],
            'PD':read(R2/f'{mode}_gpu_mjx.json')['nominal_pd']['segmented'],
            'target':read(R2/f'{mode}_baselines.json')['method']['target']['segmented']}

def horizon(mode,step,aggs,detail):
    ds=Split(mode,'test')
    task=archived(mode,step)
    # Pick the longest valid continuous segment by length, never by error.
    starts={r['id']:max(r['segs'],key=lambda z:z[1]-z[0]) for r in ds.items}
    ref={}
    for alg,path in method_files(mode,step).items():
        with np.load(path,allow_pickle=False) as data:
            for tr in ds.items:
                key=tr['id'];q=data[key+'_q'];sig=data[key+'_start']
                a,b=starts[key];n=b-a-1
                require(sig[a] and sig[a:b].sum()==1 and np.array_equal(q[a],tr['state'][a]),'initial states')
                diff=np.abs(q[a+1:b]-tr['state'][a+1:b])*SCALE
                require(np.isfinite(diff).all(),'unexpected internal gap')
                expose=np.isfinite(q).all(axis=1)&~sig
                expected=task[alg]['tasks'][key]
                require(expose.sum()==expected['n'] and np.allclose((np.abs(q[expose]-tr['state'][expose])*SCALE).mean(0),
                    expected['mae'],rtol=1e-8,atol=1e-8),'whole result mismatch')
                for h in TIME:
                    if h<=n:
                        detail.append(dict(group=mode,method=alg,trial=key,h=h,ms=h*17,start=a,**row_numbers(diff[:h].mean(0))))
        for h in TIME:
            rows=[v for v in detail if (v['group'],v['method'],v['h'])==(mode,alg,h)]
            keys=[(v['trial'],v['start']) for v in rows]
            require(keys==ref.setdefault(h,keys),'window comparison mismatch')
            aggs.append(dict(group=mode,method=alg,h=h,ms=h*17,files=len(rows),
               **{k:np.mean([v[k] for v in rows]) for k in row_numbers(np.ones(7))}))

def logs(mode,step,updates,history):
    old=[json.loads(s) for s in (OLD/mode/'steps.jsonl').read_text().splitlines()][:step]
    cur=[json.loads(s) for s in (RUN/mode/'steps.jsonl').read_text().splitlines()[:step]]
    require(len(old)==len(cur)==step,'partial step logs')
    for j,(a,b) in enumerate(zip(old,cur)):
        require(a['epoch']==j and b['step']==j+1 and a['h']==b['h']==128 and ('val'in a)==('val'in b),'step IDs')
        updates.append(dict(group=mode,updates=j+1,A_loss=a['loss'],B_loss=b['loss'],A_val=a.get('val',''),
                 B_val=b.get('val',''),A_grad=a['grad_norm'],B_grad=b['grad_norm'],B_frozen=int(b['frozen']),
                 B_lr=b['lr'],B_seconds=b['seconds']))
    for k in range(0,step+1,100):
        for method,folder,count in [('A',OLD,k+1),('B',RUN,k)]:
            if k==0 and method=='A':continue
            item=read(folder/mode/f'test_{k:06d}.json')
            scores=item['scores']['segmented']
            history.append(dict(group=mode,method=method,checkpoint=k,actual_updates=count,
                                **row_numbers(scores['mae']),worst_arm_deg=scores['worst_arm_deg'],
                                worst_single_finger_mm=scores['worst_slide_mm'],pass_all=item['pass_all'],
                                files=scores['files'],scored_steps=scores['steps']))

def compare(mode,step,details,means):
    data=archived(mode,step)
    for alg,s in data.items():
        require(list(s['tasks'])==list(data['A']['tasks']),'order')
        means.append(dict(group=mode,method=alg,files=s['files'],steps=s['steps'],
                          **row_numbers(s['mae']),max_mean_axis_deg=s['max_mean_arm_deg'],
                          worst_task_arm_deg=s['worst_arm_deg'],worst_task_finger_mm=s['worst_slide_mm']))
    for k,v in data['A']['tasks'].items():
        require(all(t['tasks'][k]['n']==v['n'] for t in data.values()),'mismatched test length')
        row=dict(group=mode,recording=k,steps=v['n'])
        for alg,s in data.items():
            vals=row_numbers(s['tasks'][k]['mae'])
            row.update({alg+'_'+key:x for key,x in vals.items()})
        for ref in ('A','B0'):
            for key in ('arm_deg','finger_mm'):
                row[f'B_minus_{ref}_{key}']=row['B_'+key]-row[ref+'_'+key]
        details.append(row)
    sel=[z for z in details if z['group']==mode]
    comparison={}
    for ref in ('A','B0'):
        for key in ('arm_deg','finger_mm'):
            change=[x[f'B_minus_{ref}_{key}'] for x in sel]
            comparison[ref+'_'+key]=dict(lower=sum(bool(x<0) for x in change),higher=sum(bool(x>0) for x in change),
                avg_difference=float(np.mean(change)),reduction_percent=float(-100*np.mean(change)/np.mean([x[ref+'_'+key] for x in sel])))
    return comparison

def make(step):
    out=REPORT/f'at_{step:03d}';out.mkdir(exist_ok=True)
    details=[];means=[];temporal=[];temporal_tasks=[];history=[];updates=[];changes={}
    for g in GR:
        logs(g,step,updates,history)
        changes[g]=compare(g,step,details,means)
        if step in (100,500):horizon(g,step,temporal,temporal_tasks)
    for fname,v in [('by_method',means),('by_trial',details),('tested',history),('matched_updates',updates),
                    ('windows',temporal),('windows_by_file',temporal_tasks)]:
        if v:table(out/(fname+'.tsv'),v)
    dump(out/'differences.json',changes)
    title=f'PiPER H · 路线 B 完成 {step} 次更新时的对照'
    md=['# '+title,'','[各轴与方法](by_method.tsv) · [逐条记录对照](by_trial.tsv) · [变化和胜负数](differences.json) · [历次测试](tested.tsv) · [等次数的训练与验证记录](matched_updates.tsv)','',
        f'所有数字来自个人 5080 的离线分段滚动。A 为之前从 0 开始编号的第 500 轮，共 501 次更新。B0 是两个发布模型刚完成通道映射时的结果，B 是各完成 {step} 次微调的原始权重。主表的 A 保持原终点，历次检查的数值按实际更新次数另列。','',
        '均以实测起点、零速度和空历史初始化。目标指令、电流、温度和电压来自实录。先按每条文件内有效步数平均，再在组内按文件等权。单指误差按半开度计，视频下方的误差也按单指计。越小越好。','']
    for g,title in GR.items():
        rows={r['method']:r for r in means if r['group']==g}
        b=rows['B']
        md.extend([f"## {title} · {b['files']} 条轨迹，共 {b['steps']:,} 步",'',
                   '| 方法 | 六轴平均（°） | 单指（mm） | 最差任务的单轴（°） | 最差任务的单指（mm） |',
                   '|---|---:|---:|---:|---:|'])
        for k in LABELS:
            r=rows[k]
            md.append(f"| {LABELS[k]} | {r['arm_deg']:.5f} | {r['finger_mm']:.5f} | {r['worst_task_arm_deg']:.5f} | {r['worst_task_finger_mm']:.5f} |")
        md.append('')
        for ref in ('A','B0'):
            arm,finger=[changes[g][ref+'_'+k] for k in ('arm_deg','finger_mm')]
            md.extend([f"相对 {LABELS[ref]}，B 的六轴均值变化 {arm['avg_difference']:+.5f}°，在 {arm['lower']}/{b['files']} 条记录上降低。单指变化 {finger['avg_difference']:+.5f} mm，在 {finger['lower']}/{b['files']} 条上降低。",''])
    if temporal:
        md.extend(['## 同一连续段上的前缀误差','',
           '[各窗口分组结果](windows.tsv) · [各文件起点与逐轴结果](windows_by_file.tsv)','',
           '每条记录只取最长连续段，长度相同时取较早的段。起点由数据有效性确定，与模型输出无关。短段不足的窗口省略。包含原程序的 10、100、200、300、400、500、600 步，另列 1、30 步。只有 3 条固定、1 条活动记录能持续 600 步。不同长度覆盖的测试文件可能不同。',''])
    md.extend(['测试集已用于先前实验的模型选择，本次固定预算，按预定终点报告。只有一个随机种子，活动组只有两个测试文件。无法从这组结果单独识别预训练、学习率、冻结方式的各自贡献。',''])
    (out/'README.md').write_text('\n'.join(md))
    print(json.dumps(changes,ensure_ascii=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('step',type=int,choices=range(100,501,100))
    make(ap.parse_args().step)
