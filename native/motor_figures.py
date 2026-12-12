"""Plot validated CPU assessments separately from original periodic training tests."""
from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm

def figures(d,onset,dest):
    font=os.environ['NA_FONT']
    fm.fontManager.addfont(font)
    plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':10.5,
        'text.color':'#152e45','axes.labelcolor':'#395671','xtick.color':'#395671','ytick.color':'#395671',
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
        'axes.unicode_minus':False,'legend.frameon':False,'legend.fontsize':9.5})
    train=pd.read_csv(onset/'batches.tsv',sep='\t').set_index('step').loc[34500:34660]
    curve=pd.read_csv(onset/'curve.tsv',sep='\t').set_index('step').loc[33000:]
    scores=pd.read_csv(d/'verified/summary.tsv',sep='\t').set_index('case')
    fig=plt.figure(figsize=(13.2,8.1))
    gs=fig.add_gridspec(2,2,top=.84,bottom=.105,left=.075,right=.962,hspace=.48,wspace=.20,height_ratios=[1.17,1])
    ax=fig.add_subplot(gs[0,:])
    a,b=[fig.add_subplot(gs[1,i]) for i in range(2)]
    navy,red,teal,orange,muted='#235487','#c44631','#007e77','#c57815','#667f9b'
    def init(ax,t):
        ax.set_title(t,loc='left',pad=10,fontweight='bold',fontsize=12)
        ax.grid(axis='y',color='#dce4ed',linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    def head(title,subtitle):
        fig.text(.07,.94,title,fontsize=19,fontweight='bold')
        fig.text(.07,.898,subtitle,color='#436079',fontsize=11.5)
    head('R2-M   /   训练中途的动力学退化与恢复','原始 raw 周期测试每 100 轮进行一次。关节误差先对四条轨迹等权平均，再取 J1–J4 中的最大值。')
    init(ax,'关节预测误差  ·  度，对数轴')
    for key,color,label,lw in [('max10',muted,'前 10 步',1.25),('max100',teal,'前 100 步',1.4),('maxFull',navy,'全程',2.1)]:
        ax.semilogy(curve.index,curve[key],label=label,c=color,lw=lw)
    ax.set_yticks([.1,.3,1,3,10,30,100],labels=['0.1','0.3','1','3','10','30','100'])
    ax.set_xlim(32900,curve.index.max()+150)
    ax.set_ylim(.08,120)
    ax.minorticks_off()
    ax.legend(ncol=3,loc='upper right')
    for i,xy in [(34500,(33200,.69)),(34600,(33150,8)),(36600,(37300,55)),(45800,(44100,.14))]:
        v=curve.at[i,'maxFull']
        ax.scatter([i],[v],color=red,s=24,zorder=5)
        ax.annotate(f'{i}  /  {v:.3f}°',(i,v),xytext=xy,arrowprops=dict(arrowstyle='-',color=red),color=red,fontsize=10)
    init(a,'转折附近的加权训练损失  ·  对数轴')
    a.semilogy(train.index,train.cond100,c=orange,label='J3 工况',lw=1.05)
    a.semilogy(train.index,train.arm100+train.grip2,c=navy,label='手臂与夹爪',lw=1.85)
    a.legend(loc='lower right',ncol=2)
    init(b,'手臂力矩波动  ·  裁剪前，N·m')
    b.plot(train.index,train.tau_std_mean,c=teal,lw=1.4)
    for w in (a,b):
        w.axvspan(34594,34600,alpha=.13,color=red)
        w.set_xticks([34500,34540,34580,34620,34660])
        w.set_xlim(34500,34660)
        w.set_xlabel('零基轮次')
    fig.text(.07,.023,'浅红区间为 34594–34600。力矩波动取每条 128 步滚动内标准差，再对批次与四轴求均值。',color=muted)
    fig.savefig(dest/'onset.png',dpi=150)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13.2,5.6))
    fig.subplots_adjust(left=.15,right=.965,top=.77,bottom=.20,wspace=.25)
    head('R2-M   /   六组冻结参数的 CPU 复算','同一套原始 MJX 评估，共四条测试轨迹。分类按 5,062 帧统计，位置按四条轨迹与四个关节等权平均。')
    ax,b=axs
    init(ax,'全轨迹四轴平均 MAE  ·  度，越小越好')
    order=['31165-ema','31165-raw','26500-raw','26500-ema','official-raw','official-ema']
    colors=[teal,red,navy,muted,'#696b78',orange]
    labels=['31165 EMA','31165 raw','26500 raw','26500 EMA','官方 raw','官方 EMA']
    for y,(k,c) in enumerate(zip(order,colors)):
        val=scores.at[k,'arm_deg']
        ax.barh(y,val,color=c,height=.55)
        ax.text(val+.025,y,f'{val:.4f}°',va='center',fontsize=10.5)
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis='x',color='#dce4ed',linewidth=.7)
    ax.set_xlim(0,1.84)
    ax.set_yticks(range(6),labels)
    ax.invert_yaxis()
    init(b,'正常 200 g 抓放片段  ·  J3 正常概率')
    for i in [5,1,2,0]:
        f=d/'eval'/order[i]/'motor_condition_rollouts/pick_place_object_200g_rollout.npz'
        with np.load(f) as z:
            p=z['cond'][:,2]
        b.plot(np.arange(1130,1221),p[1130:1221],label=labels[i],color=colors[i],lw=1.7,linestyle='--' if i==0 else '-')
    b.axhline(.5,color='#818b99',ls=':',lw=1.2)
    b.text(1131,.53,'0.5',color=muted)
    b.set_ylim(-.07,1.09)
    b.set_xlim(1130,1220)
    b.set_yticks([0,.25,.5,.75,1],labels=['0','0.25','0.5','0.75','1'])
    b.set_xlabel('预测帧索引（从 0 开始）')
    b.legend(loc='lower center',bbox_to_anchor=(.5,-.37),ncol=4,columnspacing=.85,handlelength=1.6,fontsize=9)
    fig.text(.07,.049,'31165 raw 误报 36 帧，官方 EMA 误报 42 帧。\n31165 EMA 与 26500 raw 在右图接近 1，曲线重合。',color=muted)
    fig.savefig(dest/'compare.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    figures(*(Path(p).resolve() for p in sys.argv[1:]))
