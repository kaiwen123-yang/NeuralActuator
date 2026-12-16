"""Evaluate all seven upstream windows on continuous, zero-history PiPER H segments."""
import argparse, csv, json, ast
from pathlib import Path
import numpy as np
from recordings import ROOT, HERE, UP, Split, CONFIG, require, sha, config
from evaluate import SCALE
from snapshot import table, read, NAMES, LABEL, BASE
WINDOWS=(10,100,200,300,400,500,600)

def check_upstream():
    # Cross-check the source, do not execute its CLI.
    src=UP/'evaluate_actuator.py'
    nodes=[tuple(ast.literal_eval(z.value)) for z in ast.walk(ast.parse(src.read_text()))
           if isinstance(z,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='window_sizes' for t in z.targets)]
    require(nodes and all(x==WINDOWS for x in nodes),'upstream horizons')
    return sha(src)

def method_rows(mode,folder,ep):
    config(mode)
    test=Split(mode,'test')
    src=folder/mode
    if ep=='best':
        snapshot=read(src/'best_test.json')
        net=src/'best_test.npz'
    else:
        snapshot=read(src/f'test_{int(ep):06d}.json')
        net=src/f'at_{int(ep):06d}.npz'
        require(sha(net)==read(BASE/f'e{int(ep):06d}'/'checkpoint.json')['tracks'][mode]['prediction_sha256'],'archive hash')
    files=dict(hold=ROOT/f'{mode}_hold.npz',target=ROOT/f'{mode}_target.npz',
               nominal_pd=ROOT/f'{mode}_gpu_mjx_nominal_pd.npz',
               current_linear=ROOT/f'{mode}_gpu_mjx_current_linear.npz',neural=net)
    refs=read(BASE/f'{mode}_baselines.json')['method']
    refs.update(read(BASE/f'{mode}_gpu_mjx.json'))
    refs['neural']=snapshot['scores']
    records=[]
    for key,path in files.items():
        with np.load(path,allow_pickle=False) as z:
            for tr in test.items:
                rid=tr['id']
                q=z[rid+'_q']
                start=z[rid+'_start']
                segments=[(a,b)for a,b in tr['segs'] if b-a>=2]
                require(np.array_equal(np.flatnonzero(start),[a for a,b in segments]),'starts')
                errs=[]
                for a,b in segments:
                    require(np.array_equal(q[a],tr['state'][a]),'anchor')
                    errs.append(np.abs(q[a+1:b]-tr['state'][a+1:b])*SCALE)
                all_err=np.vstack(errs)
                chk=refs[key]['segmented']['tasks'][rid]
                require(len(all_err)==chk['n'] and np.allclose(all_err.mean(0),chk['mae'],rtol=1e-9,atol=1e-9),'score checksum')
                longest=max(range(len(errs)),key=lambda j:len(errs[j]))
                for origin,idx in [('longest',longest),('first',0)]:
                    e=errs[idx]
                    for h in (*WINDOWS,'segment'):
                        if h!='segment' and h>len(e):continue
                        n=h if h!='segment' else len(e)
                        mae=e[:n].mean(0)
                        records.append(dict(group=mode,method=key,epoch=snapshot['epoch'] if key=='neural' else 'NA',
                          origin=origin,window=h,trial=rid,segment=idx+1,steps=n,arm_deg=mae[:6].mean(),finger_mm=mae[6],
                          **{f'J{i+1}_deg':x for i,x in enumerate(mae[:6])}))
    return records

def prefix(folder,ep,out):
    source=check_upstream()
    rows=[r for m in CONFIG for r in method_rows(m,folder,ep)]
    aggregates=[]
    metrics=['arm_deg','finger_mm',*[f'J{i+1}_deg' for i in range(6)]]
    for mode in CONFIG:
        for origin in ('longest','first'):
            for h in (*WINDOWS,'segment'):
                members=None
                for k in NAMES:
                    subset=[r for r in rows if (r['group'],r['method'],r['origin'],r['window'])==(mode,k,origin,h)]
                    ids=[r['trial'] for r in subset]
                    if members is None:members=ids
                    require(ids==members and len(set(ids))==len(ids),'membership')
                    if not subset:continue
                    aggregates.append(dict(group=mode,origin=origin,window=h,method=k,epoch=subset[0]['epoch'],
                                           files=len(ids),steps=sum(x['steps'] for x in subset),
                                           **{v:float(np.mean([x[v] for x in subset])) for v in metrics}))
    out.mkdir(exist_ok=True,parents=True)
    table(out/'windows.tsv',aggregates)
    table(out/'windows_by_trial.tsv',rows)
    md=['# 七个时间窗口的分组对照','',
        '按[作者的评估程序](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L657-L681)使用前 10、100、200、300、400、500 和 600 个预测步的累计绝对误差，均以第一个真实姿态、零速度和零历史开始，第一步对应下一时刻。每个窗口内逐轴求平均，各测试文件等权。','',
        'PiPER H 记录存在间断。下表用每条测试轨迹的最长连续段，长度相同时取最早段。选段只依据信号连续性。同一文件的所有长度从同一点开始。另在表格中给出首个连续段的结果，短段不足的窗口留空。segment 表示所选连续段全长，均不等同于从头到尾不断开的原文件。各时长覆盖不同文件时，不直接比较难度。','',
        '[各轴与文件数](windows.tsv) · [逐条结果](windows_by_trial.tsv) · [对照程序](../../../piper5080/prefix_eval.py)','',
        '每格依次为六轴平均绝对误差（°）和单指平均绝对误差（mm）。线性电流模型没有夹爪电流，单指按被动状态传播。','']
    for m in CONFIG:
        pool=[r for r in aggregates if r['group']==m and r['origin']=='longest']
        md+=[f"## {LABEL[m]} · 第 {next(r['epoch'] for r in pool if r['method']=='neural')} 轮",'',
             '| 时长 | 条数 | '+' | '.join(NAMES.values())+' |','|---|---:|'+'---:|'*len(NAMES)]
        for h in (*WINDOWS,'segment'):
            subset=[s for s in pool if s['window']==h]
            if not subset:continue
            title='所选段全长' if h=='segment' else f'{h} 步 · {h*.017:.2f} s'
            md.append(f"| {title} | {subset[0]['files']} | "+' | '.join(f"{s['arm_deg']:.4f} / {s['finger_mm']:.4f}" for s in subset)+' |')
        md+=['']
    md+=['以上数字由本机 5080 的既有预测文件重算，未调整训练和选模。保留全部测试段的主表与此处的固定起点分析分开列示。','',
         '上游评估源码 SHA-256 为 `'+source+'`。','']
    (out/'windows.md').write_text('\n'.join(md))
    print('verified',len(rows),'per-trial records and',len(aggregates),'averages for',ep,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('epoch',help='snapshot number or best')
    args=p.parse_args()
    out=BASE/('final' if args.epoch=='best' else f'e{int(args.epoch):06d}')
    prefix(ROOT/args.run,args.epoch,out)
