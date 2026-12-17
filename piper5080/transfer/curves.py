"""Publication-safe aggregates and a local-only readout. Contains no camera frames."""
import argparse, csv, json, shutil, math, html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from report import GR, REPORT, ROOT, RUN, OLD
from recordings import require
from snapshot import read

OUT=ROOT.parent/'deliverablesB'
FONT=Path('/mnt/c/Windows/Fonts/msyh.ttc')
fontManager.addfont(str(FONT))
plt.rcParams.update({'font.family':FontProperties(fname=str(FONT)).get_name(),
 'axes.unicode_minus':False,'font.size':10,'axes.labelsize':10})
A='#bd491c';B='#007c76';C='#4361a5';M='#50677a';INK='#142f43';LINE='#dbe5ea'
TRIAL={'circle_cw_05':'顺时针画圆','circle_ccw_10':'逆时针画圆','extend_03':'整臂前伸收回',
      'pick_empty_08':'空中模拟抓放','lift_08':'抬升保持','jaw_03':'夹爪独立开合'}
def task(s):return TRIAL.get(s,s.split('_')[0].upper()+' 单轴运动')
def rows(f):
    with f.open(encoding='utf-8') as stream:return list(csv.DictReader(stream,delimiter='\t'))

def axis(a):
    for s in a.spines.values():s.set_visible(False)
    a.tick_params(length=0,pad=6,colors=M,labelsize=9)
    a.set_axisbelow(True)

def legend(fig,items):
    handles=[Line2D([0],[0],color=color,marker=s,markersize=6,lw=width,label=label) for color,s,label,width in items]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.035,.889),
               ncol=4,frameon=False,fontsize=11,handlelength=2.1,columnspacing=2.7)

def trends(path,n):
    hist=rows(path/'tested.tsv')
    fig,axs=plt.subplots(2,2,figsize=(12.8,8.5),dpi=138)
    fig.subplots_adjust(left=.075,right=.922,top=.766,bottom=.144,hspace=.43,wspace=.26)
    fig.text(.044,.936,'PiPER H   /   从头训练与迁移微调的分段误差',color=INK,fontsize=19,weight='bold')
    fig.text(.044,.895,'按记录等权，越低越好。迁移初值单列于 0 次。灰色竖线标记输入与输出适配完成的时刻。',color=M,fontsize=10.5)
    legend(fig,[(A,'o','A  从头训练',2.2),(B,'o','B  迁移微调',2.2),(C,'D','B0  未微调的迁移初值',0)])
    for i,(g,title) in enumerate(GR.items()):
        for j,(key,unit,desc) in enumerate([('arm_deg','°','六轴平均绝对误差'),('finger_mm','mm','单指位置平均绝对误差')]):
            a=axs[i,j];axis(a)
            a.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            a.set_title(f"{title}    /    {desc}（{unit}）",loc='left',fontsize=12.5,pad=10,color=INK)
            a.yaxis.grid(color=LINE,lw=.9)
            a.axvline(100,ls='--',color='#91a6b4',lw=1.1)
            ymax=max(float(x[key]) for x in hist if x['group']==g)
            a.set_ylim(0,ymax*1.19)
            a.set_xticks(range(0,n+1,100))
            a.set_xlim(-n*.025,n*1.11)
            for key0,col in [('A',A),('B',B)]:
                items=[v for v in hist if v['group']==g and v['method']==key0]
                x=[int(r['actual_updates']) for r in items]
                y=[float(r[key]) for r in items]
                a.plot(x,y,c=col,marker='o',lw=2.2,markersize=5)
                if key0=='B':a.scatter([0],[y[0]],s=50,c=C,marker='D',zorder=5)
                a.annotate(f'{y[-1]:.2f}',(x[-1],y[-1]),xytext=(7,0),textcoords='offset points',
                      ha='left',va='center',color=col,fontsize=10,weight='bold')
            a.set_xlabel('实际参数更新次数',color=M)
    fig.text(.044,.043,'A 的轮号从 0 开始，第一次记录 100 轮测试时已经更新 101 次。B 从 1 开始计数，两个方案的学习率与冻结安排不同。',color=M,fontsize=10)
    fig.savefig(path/'trend.png',facecolor='white');plt.close(fig)

def paired(path,n):
    ids=rows(path/'by_trial.tsv')
    require(len(ids)==12,'12 tests')
    ids.sort(key=lambda x:(x['group'], x['recording'].startswith(('j1','j2','j3','j4','j5','j6'))==False,x['recording']))
    fig,axs=plt.subplots(1,2,figsize=(13.2,8.5),dpi=142)
    fig.subplots_adjust(left=.212,right=.951,top=.76,bottom=.118,wspace=.16)
    fig.text(.035,.937,f'同一条实机记录上，迁移微调 {n} 次后的表现',color=INK,fontsize=19,weight='bold')
    fig.text(.035,.896,'每一行只比较同一文件的同一批有效预测步。横坐标越小，仿真和实测越接近。',color=M,fontsize=10.5)
    legend(fig,[(A,'o','A  从头训练 501 次',0),(C,'D','B0  迁移初值',0),(B,'o',f'B  微调 {n} 次',0)])
    y=np.arange(12)[::-1]
    for j,(k,title) in enumerate([('arm_deg','六轴平均绝对误差（°）'),('finger_mm','单指平均绝对误差（mm）')]):
        a=axs[j];axis(a)
        a.set_title(title,loc='left',pad=12,color=INK,fontsize=12.5)
        a.set_ylim(-.55,11.55)
        a.set_yticks(y,[task(x['recording'])+'   '+x['recording'] for x in ids] if not j else ['']*len(y))
        a.set_xlim(left=0,right=1.07*max(float(item[m+'_'+k]) for item in ids for m in ('A','B0','B')))
        a.xaxis.set_major_locator(MaxNLocator(nbins=6))
        a.xaxis.grid(c=LINE)
        a.axhspan(-.55,1.5,color='#e9f5f1',zorder=-1)
        for y0,r in zip(y,ids):
            a.plot([float(r['A_'+k]),float(r['B_'+k])],[y0+.09,y0-.09],lw=1.1,c='#bdcdd6',zorder=1)
        for method,marker,col,jit in [('A','o',A,.09),('B0','D',C,0),('B','o',B,-.09)]:
            a.scatter([float(x[method+'_'+k]) for x in ids],y+jit,s=54 if method!='B0' else 32,marker=marker,
                      facecolor=col,edgecolors='white',linewidths=.65,zorder=4)
    fig.text(.035,.038,'白底为固定夹爪组的 10 条记录，浅绿色为活动夹爪组的 2 条记录。单指位移是夹爪总开度的一半。',color=M,fontsize=10)
    fig.savefig(path/'trials.png',facecolor='white');plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int,choices=(100,300,500))
    n=parser.parse_args().step
    path=REPORT/f'at_{n:03d}'
    trends(path,n);paired(path,n)
    for name in ['trend.png','trials.png']:
        shutil.copyfile(path/name,OUT/name)
    print(path.name,'two charts')
