"""Read-only metrics and videos for the linked laptop training run. No model state writes."""
import shutil,os,sys,json,math,html,statistics,csv,datetime
from pathlib import Path
from collections import defaultdict
from recordings import HERE,ROOT,dump,require,sha,CONFIG,MANIFEST,REV
from snapshot import BASE,LABEL,NAMES,table,read
import numpy as np

def progress(root,out):
    out.mkdir(parents=True,exist_ok=True)
    data={};testrows=[];scalars=[]
    for n in CONFIG:
        p=root/n
        rows=[json.loads(t) for t in (p/'steps.jsonl').open() if t.endswith('\n')]
        require(len(rows)>0 and all(r['epoch']==j for j,r in enumerate(rows)),'training gap')
        sampled=[r for r in rows if 'test' in r]
        val=min((r['val'],r['epoch']) for r in rows if 'val'in r)
        best=min((r['test'],r['epoch']) for r in sampled)
        for r in sampled:
            file=p/f"test_{r['epoch']:06d}.json"
            receipt=read(file)
            require(receipt['epoch']==r['epoch'],'wrong epoch')
            z=receipt['scores']['segmented']
            testrows.append(dict(mode=n,epoch=r['epoch'],horizon=r['h'],arm_deg=z['mean_arm_deg'],
                            slide_mm=z['mae'][6],max_mean_axis=z['max_mean_arm_deg'],
                            worst_deg=z['worst_arm_deg'],worst_slide_mm=z['worst_slide_mm'],
                            pass_all=receipt['pass_all'],steps=z['steps'],files=z['files']))
        for j in range(0,len(rows),100):
            section=rows[j:j+100]
            vals=np.array([x['loss'] for x in section])
            scalars.append(dict(mode=n,epoch_start=j,epoch_end=section[-1]['epoch'],loss_mean=round(float(vals.mean()),6),
                            validation_median=round(float(np.median([x['val'] for x in section if 'val' in x])),6),
                            median_update_s=round(statistics.median(x['seconds'] for x in section),5),
                            median_gradient=round(statistics.median(x['grad_norm'] for x in section),4)))
        final=read(p/'finish.json') if (p/'finish.json').exists() else None
        recent=rows[-1]
        elapsed=(datetime.datetime.fromisoformat(recent['stamp'])-datetime.datetime.fromisoformat(rows[0]['stamp'])).total_seconds()
        data[n]=dict(epoch=recent['epoch'],updates=len(rows),date=recent['stamp'],horizon=recent['h'],
                     finish=final,elapsed_s=elapsed,last_test=testrows[-1],best_test_criterion_epoch=best[1],
                     best_validation_epoch=val[1],best_validation_loss=val[0],
                     max_unclipped_grad=max(r['grad_norm'] for r in rows),nonfinite_replacements=sum(r['fallbacks'] for r in rows),
                     clipped_updates=sum(r['grad_norm']>1. for r in rows),zero_norm_updates=sum(r['update_norm']==0 for r in rows),
                     median_s=round(statistics.median(r['seconds'] for r in rows[-50:]),4))
    table(out/'tests.tsv',testrows)
    table(out/'loss.tsv',scalars)
    data['input_manifest']=MANIFEST
    data['source_commit']=REV
    data['checkpoints']=sorted(int(p.name[1:]) for p in BASE.glob('e[0-9]*') if p.name[1:].isdigit() and (p/'checkpoint.json').exists())
    data['recorded_videos']=[]
    for q in sorted((ROOT.parent/'deliverables02').glob('*.json')):
        v=read(q)
        if 'source_predictions_sha256' in v and q.with_suffix('.mp4').exists():
            require(sha(q.with_suffix('.mp4'))==v['sha256'],'video checksum')
            data['recorded_videos'].append(v)
    verified_pause=None
    if (root/'PAUSE').is_file() and (BASE/'pause.json').is_file():
        rec=read(BASE/'pause.json')
        if rec.get('paused') and all(data[n]['epoch']==rec['groups'][n]['last_epoch']
                         and not data[n]['finish'] and sha(root/n/'resume.pkl')==rec['groups'][n]['hash_sha256']['resume.pkl'] for n in CONFIG):
            verified_pause=rec['requested_epoch']
    data['verified_pause_epoch']=verified_pause
    dump(out/'status.json',data)
    title='个人 RTX 5080 · PiPER H 空载实验进度 · 第二轮'
    md=[f'# {title}','',
        '本页是训练日志的时间快照。所有轮号从 0 开始。两组共用一张卡，各自用固定随机种子独立训练。没有使用云训练服务器。','',
        '| 组别 | 记录时间 | 已更新 | 当前窗口 | 最近测试轮 | 六轴平均 MAE | 单指 MAE | 最差任务单轴 | 最近测试达标 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|']
    if verified_pause is not None:
        md[2:2]=[f"**两组均已按用户要求暂停在第 {verified_pause} 轮。** 已核验原始权重、EMA、优化器、随机状态和最后评估。[暂停记录](../pause.json) · [当前轮结果](../e{verified_pause:06d}/) · [七个时间窗口](../e{verified_pause:06d}/windows.md)。没有安排自动续训。",""]
    for name in CONFIG:
        item=data[name];r=item['last_test']
        md.append(f"| {LABEL[name]} | {item['date']} | {item['updates']:,} | {item['horizon']} | {r['epoch']} | {r['arm_deg']:.5f}° | {r['slide_mm']:.5f} mm | {r['worst_deg']:.5f}° | {'是' if r['pass_all'] else '否'} |")
    md+=['','[测试趋势](tests.tsv) · [损失和梯度](loss.tsv) · [状态及视频回执](status.json) · [方法和限制](../README.md)','']
    md+=[' · '.join(f'[第 {e} 轮五项对照](../e{e:06d}/)' for e in data['checkpoints']),'']
    if all(data[n]['finish'] for n in CONFIG) and (BASE/'final/README.md').exists():
        md+=['[训练终点与选模结果](../final/) · [终点七窗口对照](../final/windows.md)','']
    for name in CONFIG:
        x=data[name]; f=x['finish']
        md+=[f"**{LABEL[name]}**　"+(f"已结束，退出条件 {f['reason']}。" if f else ('已暂停。' if verified_pause is not None else '记录时尚无训练终点。'))+
             f"释放前的最近 50 次更新中位数为 {x['median_s']:.3f} 秒，非有限状态回填 {x['nonfinite_replacements']} 次，裁剪前全局梯度范数超过 1 的有 {x['clipped_updates']} 次。", '']
    md+=['采用真实日志中的目标和电机遥测，并从分段初值滚动模拟。固定组 10 条测试、活动组 2 条。上游使用测试集选模，独立验证集权重另存。全任务每轴需小于 0.8°，单指小于 0.15 mm。样本断点处重启计算，分段结果不能当作不间断完整轨迹分数。没有接触、估力或实机闭环结论。','']
    (out/'README.md').write_text('\n'.join(md).replace('释放前的最近','最近'))
    return data,testrows,scalars

def charts(out,tests,loss):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import fontManager,FontProperties
    p=Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if p.is_file():
        fontManager.addfont(str(p));plt.rcParams['font.family']=FontProperties(fname=str(p)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,ax=plt.subplots(2,2,figsize=(13,7.7),dpi=135)
    fig.subplots_adjust(left=.08,right=.965,top=.81,bottom=.1,hspace=.48,wspace=.25)
    deep='#123042'
    fig.text(.052,.933,'PiPER H    /    NeuralActuator 训练与分段滚动',fontsize=19,color=deep,weight='bold')
    fig.text(.052,.875,'测试每 100 轮记录一次。灰色虚线为课程切换点，原始参数按作者测试口径选模。',fontsize=10.5,color='#536a7b')
    for a,t,y in zip(ax.flat,['训练损失 · 每百轮平均','六轴测试平均绝对误差','最差测试任务的单轴误差','测试单指位置平均绝对误差'],['加权 Smooth L1','角度 (°)','角度 (°)','单指位移 (mm)']):
        a.set_title(t,loc='left',color=deep,fontsize=12.5)
        a.set_xlabel('训练轮号',color='#496071',fontsize=9);a.set_ylabel(y,color='#496071',fontsize=9)
        a.set_axisbelow(True);a.grid(color='#e2eaef');a.tick_params(length=0,labelsize=9,pad=6)
        for s in a.spines.values():s.set_visible(False)
        for x in (2000,5000):
            if max(r['epoch'] for r in tests)>=x:a.axvline(x,color='#84919d',linestyle='--',lw=1.)
    for n,col in zip(CONFIG,('#007e82','#cd5820')):
        group=[r for r in loss if r['mode']==n]
        ax[0,0].plot([r['epoch_end'] for r in group],[r['loss_mean'] for r in group],marker='o',lw=2,ms=3,color=col,label=LABEL[n])
        g=[r for r in tests if r['mode']==n]
        for a,k in zip(list(ax.flat)[1:],['arm_deg','worst_deg','slide_mm']):
            a.plot([r['epoch'] for r in g],[r[k] for r in g],marker='o',lw=2,ms=4,color=col)
    handles,labels=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.963,.95),ncol=2,frameon=False,fontsize=12)
    fig.savefig(out/'learning.png',facecolor='white')
    plt.close(fig)

def local(data,out):
    def e(v):return html.escape(str(v))
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
          '<title>PiPER H 训练与回放</title><style>body{font:16px/1.75 "Microsoft Yahei",sans-serif;background:#eff4f7;color:#183546;margin:2% auto;padding:0 3%;max-width:1350px}h1{font-size:32px;letter-spacing:-1px}h2{font-size:20px}h3{font-size:17px}section{padding:16px 24px;background:#fff;border-radius:14px;margin:15px 0}b{color:#027a7a}a{color:#006b81}small{color:#486573}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:8px;border-bottom:1px solid #e5ecf0;text-align:left}video,img{width:100%;height:auto}article{display:grid;grid-template-columns:1fr 1fr;gap:12px}article section{min-width:0}@media(max-width:850px){article{display:block}section{overflow:auto}}</style>',
          '<h1>PiPER H　空载模型训练与回放　/　第二轮</h1><p>个人 RTX 5080 Laptop　｜　仿真关节余量已核验　｜　固定夹爪 80 / 10 / 10　｜　活动夹爪 16 / 2 / 2</p>']
    ep=data.get('verified_pause_epoch')
    if ep is not None:
        page+=[f'<section style="border-left:6px solid #007e82"><h2>训练已暂停　·　第 {ep:,} 轮</h2><p>固定和活动夹爪均已保存原始权重、EMA、优化器与随机状态。轮号从 0 开始，日志共 {ep+1:,} 次更新。训练进程已退出，没有安排自动续训。</p><p>按用户指定轮次暂停。下表列出各模型在该轮的实际测试结果。</p></section>']
    page+=['<section><h2>最近训练记录</h2><table><tr><th>组别</th><th>记录时间</th><th>更新次数</th><th>窗口</th><th>测试轮</th><th>六轴平均</th><th>单指</th><th>早停</th></tr>']
    for name in CONFIG:
        a=data[name];r=a['last_test']
        page+=[f"<tr><td><b>{LABEL[name]}</b></td><td>{e(a['date'][:19])}</td><td>{a['updates']:,}</td><td>{a['horizon']}</td><td>{r['epoch']:,}</td><td>{r['arm_deg']:.4f}°</td><td>{r['slide_mm']:.4f} mm</td><td>{'达标' if r['pass_all'] else '未达标'}</td></tr>"]
    page+=['</table><p>测试每 100 轮进行。上表记录生成时的数据，测试集参与作者的早停与选模。每条轨迹的连续段分别初始化，按有效预测步汇总。</p><img src="learning.png" alt="训练及测试曲线"></section>']
    if all(data[n]['finish'] for n in CONFIG):
        page+=['<section><h2>两组训练已结束</h2><p>训练达到预算上限也会结束。下表为按原程序测试准则选出的参数，和上面的最近测试记录可能不同。</p><table><tr><th>模型</th><th>结束原因</th><th>选模轮号</th><th>六轴平均</th><th>单指平均</th><th>选中记录达标</th></tr>']
        for n in CONFIG:
            sel=read(ROOT/data['run']/n/'best_test.json')
            u=sel['scores']['segmented']
            why='达到更新上限' if data[n]['finish']['reason']=='budget' else '通过逐任务早停'
            passed=read(ROOT/data['run']/n/('test_%06d.json'%sel['epoch']))['pass_all']
            page+=[f"<tr><td>{LABEL[n]}</td><td>{why}</td><td>{sel['epoch']}</td><td>{u['mean_arm_deg']:.4f}°</td><td>{u['mae'][6]:.4f} mm</td><td>{'通过' if passed else '未通过'}</td></tr>"]
        page+=['</table></section>']
    # Local-only supplemental videos stay out of the public progress metadata.
    dest=ROOT.parent/'deliverables02'
    for q in sorted(dest.glob('comparison_*/receipt.json'),reverse=True):
        v=read(q)
        clip=q.parent/v['file']
        if ep and ep!=v['epoch']:
            continue
        if clip.is_file() and sha(clip)==v['sha256']:
            movie=e(clip.relative_to(dest).as_posix())
            pic=e((q.parent/'circle_cw_05.png').relative_to(dest).as_posix())
            movie_label='暂停点四画面对照' if ep==v['epoch'] else '较早的四画面对照' if ep else '四画面阶段对照'
            page+=[f"<section><h2>{movie_label} · 第 {v['epoch']:,} 轮</h2><p>依次为实机腕部相机、实测角度回放、名义 PD 与 NeuralActuator。前 28 秒为固定夹爪，后 46 秒为活动夹爪。下方为对数坐标上的逐时刻误差。</p><video controls preload='none' poster='{pic}' src='{movie}'></video><p><a href='{movie}'>打开四画面合辑</a></p></section>"]
    for name in CONFIG:
        scores=read(ROOT/data['run']/name/('test_%06d.json'%data[name]['last_test']['epoch']))['scores']
        bas=read(BASE/(name+'_baselines.json'))['method']
        bas.update(read(BASE/(name+'_gpu_mjx.json')))
        bas['neural']=scores
        page+=[f'<section><h2>{LABEL[name]} · 最近测试的五项同片段对照</h2><table><tr><th>方法</th><th>分段六轴平均</th><th>分段单指</th><th>100 步</th><th>300 步</th><th>600 步</th></tr>']
        for method,title in NAMES.items():
            d=bas[method]
            page+=[f"<tr><td>{title}</td><td>{d['segmented']['mean_arm_deg']:.4f}°</td><td>{d['segmented']['mae'][6]:.4f} mm</td>"+
                   ''.join(f"<td>{d[k]['mean_arm_deg']:.4f}°</td>" for k in ('100','300','600'))+'</tr>']
        page+=[f"<p>600 步仅覆盖 {scores['600']['files']} 条测试记录。线性电流组的夹爪无电流观测，仅按被动状态传播。理想目标跟踪直接使用逐步记录目标。</p></section>"]
    page+=['<h2>本地视频</h2><p>左侧为腕部相机裁切实拍，中间为实测关节角重建，右侧为模型分段预测。相机和状态按各自实际到达时间对应。模拟越过基面只反映模型偏差，未给硬件下发动作。</p><article>']
    for v in sorted(data['recorded_videos'],key=lambda v:(v['track']=='best_test',v['epoch_zero_based']),reverse=True):
        which='终点按测试准则选出的模型' if v['track']=='best_test' else '暂停点' if ep==v['epoch_zero_based'] else '训练快照'
        src=e(v['file']);pic=e(Path(src).with_suffix('.png').name)
        label='活动夹爪' if v['trial'].startswith(('jaw_','pick_')) else '固定夹爪'
        page+=[f"<section><h3>{label}　{e(v['trial'])}　·　{which}　第 {v['epoch_zero_based']} 轮</h3><video controls preload='none' poster='{pic}' src='{src}'></video><small>{v['probe']['nb_read_frames']} 帧 · {v['restart_count']} 段 · 相机缺帧 {v['missing_camera_frames']}　<a href='{src}'>打开原片</a></small></section>"]
    page+=['</article><p>模型使用实录电流、目标、电压与温度。数值对照不代表实际抓取成功率或在新命令下的独立预测。</p></html>']
    dest=ROOT.parent/'deliverables02'
    shutil.copyfile(out/'learning.png',dest/'learning.png')
    temp=dest/'dashboard.writing'
    temp.write_text('\n'.join(page))
    temp.replace(dest/'index.html')

if __name__=='__main__':
    where=BASE/'progress'
    data,tests,loss=progress(ROOT/sys.argv[1],where)
    charts(where,tests,loss)
    data['run']=sys.argv[1]
    local(data,where)
    print([(name,data[name]['epoch'],data[name]['last_test']['arm_deg']) for name in CONFIG])
