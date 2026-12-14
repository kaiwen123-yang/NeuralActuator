"""Render the dated event comparison from public TSV files only."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager
import numpy as np

BASE=Path(__file__).resolve().parents[1]/'reports/server96/parallel/mix-20261214'
def rows(file):
    with (BASE/file).open(encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))
CN=Path('C:/Windows/Fonts/msyh.ttc')
if CN.is_file():font_manager.fontManager.addfont(str(CN))
plt.rcParams.update({'font.family':['Microsoft YaHei' if CN.is_file() else 'Noto Sans CJK SC','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':11,'text.color':'#203342','xtick.color':'#445b6d','ytick.color':'#203342'})
dark='#183044';blue='#23629d';teal='#00847b';orange='#ba5a29';grey='#62798b'
def decorate(ax,axis):
    for s in ax.spines.values():s.set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis=axis,color='#dfE7ec',lw=.8);ax.tick_params(length=0,pad=7)
def main():
    p={r['phase']:r for r in rows('periods.tsv')};q=rows('by-job.tsv')
    fig=plt.figure(figsize=(13.4,7.6),facecolor='white')
    fig.text(.05,.925,'D54 训练实测    六路总吞吐较高，单项提速取决于执行方式',fontsize=20,color=dark,weight='bold')
    fig.text(.05,.868,'2026 年 12 月 14 日   /   北京时间      ·      仅计算正式训练事件，按批量、滚动窗口、仿真子步数加权',fontsize=11.5,color=grey)
    ax=fig.add_axes([.174,.238,.34,.47])
    fig.text(.05,.776,'01    相同墙钟口径的总训练量',fontsize=14,weight='bold')
    labels=['六路  P1','五路  P2','五路  P3','六路  P2','五路  P2']
    names=['six-P1','five-P2','five-P3','six-P2','five-P2-near']
    y=np.array([4.6,3.6,2.6,1,0]);lbl=[]
    for yi,name,label in zip(y,names,labels):
        r=p[name];v=float(r['substeps_hour'])/1.e4
        col=blue if r['running']=='6' else teal
        ax.barh(yi,v,height=.53,color=col)
        ax.text(v+41,yi,f'{v:,.1f}',ha='left',va='center',fontsize=10,color=col,weight='bold')
        lbl.append(label+'\n'+r['from_cst'][:5]+'–'+r['to_cst'][:5])
    ax.axhline(1.8,color='#a9b7c3',linestyle='--',lw=1)
    ax.set_yticks(y,lbl,fontsize=10);ax.set_xlim(0,3050);ax.set_xticks([0,1000,2000,3000]);ax.set_ylim(-.6,5.2)
    ax.set_xlabel('万仿真子步 / 小时',labelpad=8)
    decorate(ax,'x')
    fig.text(.57,.776,'02    活跃独立 CUDA 进程与普通轮耗时',fontsize=14,weight='bold')
    ax=fig.add_axes([.616,.238,.328,.47])
    codes=['U2','F1','U1','S1']
    for i,(name,col,what) in enumerate([('P3-compile',teal,'2 路独立 CUDA，P3 编译中'),('five-P3',orange,'3 路独立 CUDA，P3 训练中')]):
        v=[float(next(r['ordinary_s'] for r in q if r['phase']==name and r['code']==c)) for c in codes]
        yy=np.arange(4)+(.16 if i==0 else -.16)
        ax.barh(yy,v,height=.285,color=col,label=what)
        for a,b in zip(yy,v):ax.text(b+.24,a,f'{b:.2f}',va='center',fontsize=10,color=col)
    ax.legend(loc='upper left',bbox_to_anchor=(-.025,1.06),frameon=False,fontsize=10)
    ax.set_xlim(0,20.8);ax.set_ylim(-.6,4.16);ax.set_xticks([0,5,10,15,20]);ax.set_yticks(np.arange(4),codes)
    ax.set_xlabel('中位秒数 / 普通训练轮',labelpad=8)
    decorate(ax,'x')
    fig.text(.05,.084,'左图虚线下为同一 P2 进程在 F2 早停前后的两个 23 分钟短段。五路样本中，停止更新的 F2 仍占用显存。',color=grey,fontsize=10)
    fig.text(.05,.043,'右图两段均有两路活跃 MPS 训练。编译段仅 4 分钟，排除各任务自身验证和测试轮，仅能说明局部变化。',color=grey,fontsize=10)
    fig.savefig(BASE/'throughput.png',dpi=154)
    plt.close(fig)
if __name__=='__main__':main()
