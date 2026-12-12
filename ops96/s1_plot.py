"""Draw only measured CPU comparisons from sanitized TSV and JSON files."""
from pathlib import Path
import csv,json,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
import numpy as np
out=Path(__file__).resolve().parents[1]/'reports/server96/parallel/s1-20261212'
folder=out/'cpu'
path=Path('C:/Windows/Fonts/msyh.ttc')
if path.exists():font_manager.fontManager.addfont(path)
plt.rcParams.update({'font.family':['Microsoft YaHei' if path.exists() else 'Noto Sans CJK SC','DejaVu Sans'],
                     'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#b4c8d6','xtick.color':'#425e73',
                     'ytick.color':'#425e73','text.color':'#132f48','axes.labelcolor':'#425e73'})
fig,ax=plt.subplots(figsize=(11.3,4.5))
fig.subplots_adjust(left=.085,right=.97,top=.70,bottom=.24)
fig.text(.04,.9,'S1   |   201 个连续批次中的首子步梯度异常',fontsize=17)
fig.text(.04,.815,'固定第 2400 轮原始参数，逐批重建采样和随机键。每个批次 32 条轨迹，纵轴为线搜索梯度非有限的样本数。',color='#425e73',fontsize=10.5)
for tag in ['317','310']:
    with (folder/(tag+'-substeps.tsv')).open(encoding='utf-8') as f:
        data=list(csv.DictReader(f,delimiter='\t'))[1:-1]
    x=np.array([int(r['epoch']) for r in data]); y=np.array([int(r['nonfinite_rows']) for r in data])
    assert list(x)==list(range(2245,2446))
    if tag=='317':
        assert y.sum()==718 and min(y)>0
        ax.bar(x,y,width=.91,color='#c9613e',label='3.17.0   有异常的批次 201 / 201，样本 718 / 6,432')
    else:
        assert y.sum()==0
        ax.plot(x,y,color='#027c83',lw=3,label='3.10.0   有异常的批次 0 / 201，样本 0 / 6,432')
ax.grid(axis='y',color='#dbe6ec',linewidth=.7);ax.set_axisbelow(True)
ax.set_xticks([2245,2270,2295,2320,2345,2370,2395,2420,2445]);ax.set_xlim(2243,2447)
ax.set_ylim(bottom=-.38);ax.set_ylabel('样本数');ax.set_xlabel('原训练零基轮次')
handles,labels=ax.get_legend_handles_labels()
fig.legend(handles[::-1],labels[::-1],ncol=2,frameon=False,loc='upper left',bbox_to_anchor=(.075,.79))
fig.text(.04,.045,'D54  ·  CPU 诊断   /   仅检查每条轨迹第一个动力学子步的局部导数。完整窗口的梯度复算另列。',fontsize=9,color='#425e73')
fig.savefig(out/'s1-first-substep.png',dpi=165,facecolor='white')
