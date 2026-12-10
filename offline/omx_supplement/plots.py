"""Source-backed plots for OMX paired experiments. No smoothing of traces."""
import os,sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator,PercentFormatter,FuncFormatter
from analyze import A,T,D,S,X,pair,MODES
font=Path(os.environ.get('NA_FONT','/mnt/c/Windows/Fonts/msyh.ttc'))
fontManager.addfont(str(font));mpl.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
R='#BE5010';M='#006B98';K='#162D40';G='#00836C';SIL='#516979';GG='#E5ECF0';PALE='#E2F2E9';EDGE='#F9EADB';DX='#784189'
mpl.rcParams.update({'axes.unicode_minus':False,'font.size':9.3,'axes.labelsize':9.7,'axes.edgecolor':'#A5B9C2','axes.labelcolor':K,'text.color':K,'axes.titlecolor':K,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.color':SIL,'ytick.color':SIL,
 'xtick.labelsize':8.4,'ytick.labelsize':8.4,'legend.frameon':False,'grid.color':GG,'grid.linewidth':.65,
 'axes.axisbelow':True,'figure.dpi':125,'savefig.facecolor':'white'})
def get(key):return pd.read_csv(T/(key+'.tsv'),sep='\t')
db={r['task']:pair(r) for r in json.loads((D/'paired.json').read_text())['results']}
def legend(n,c,ls='-',marker=None):return Line2D([],[],label=n,c=c,ls=ls,marker=marker,lw=1.65,ms=5)
rlegend=legend('MJX 滚动',R,'--');mlegend=legend('实测状态前向',M);zero=legend('名义载荷标签',K,':')
def layout(n,m,title,desc,labels,h=6,w=10,share=False,xleft=.094,top=1.28,gap=.48,bottom=.6,space=.27):
    fig,ax=plt.subplots(n,m,squeeze=False,figsize=(w,h),sharex=share)
    fig.subplots_adjust(top=1-top/h,bottom=bottom/h,left=xleft,right=.97,wspace=space,hspace=gap)
    fig.text(.034,1-.26/h,title,weight='bold',size=15,va='center')
    fig.text(.035,1-.57/h,desc,color=SIL,fontsize=9.15,va='center')
    if labels:fig.legend(handles=labels,loc='center left',bbox_to_anchor=(.024,1-.88/h),ncol=len(labels),columnspacing=1.65,fontsize=9.1)
    for a in ax.flat:
        a.grid(axis='y');a.margins(x=.005,y=.16);a.yaxis.set_major_locator(MaxNLocator(nbins=4))
    return fig,ax
def out(fig,name):
    if os.getenv('NA_QA_DIR'):
        sys.path.insert(0,os.environ['NA_QA_DIR'])
        from visual_qa import audit_layout
        check=audit_layout(fig);print(name,check)
        if any(x[0]=='FAIL' for x in check):raise RuntimeError(check)
    if os.getenv('NA_PREVIEW'):fig.savefig(Path(os.environ['NA_PREVIEW'])/(name+'.png'),dpi=100)
    fig.savefig(A/'figures'/(name+'.png'),dpi=300)
    plt.close(fig)
def traces(ax,t,r,m,ref=None):
    if ref is not None:ax.plot(t,ref,c=K,lw=1.6,ls=':',zorder=4)
    ax.plot(t,m,c=M,lw=1.23);ax.plot(t,r,c=R,lw=1,ls=(0,(4,2)))
def shade(ax,t,mask,c):
    ax.fill_between(t,0,1,where=mask,transform=ax.get_xaxis_transform(),color=c,zorder=-2,lw=0)
def show_gate(ax,t,d):
    traces(ax,t,*[d[k]['gate'] for k in MODES]);ax.set_ylim(-.07,1.07);ax.set_yticks([0,.5,1]);ax.axhline(.5,lw=.65,c=SIL,ls=':')
def force(ax,t,ref,d,i=2):traces(ax,t,*[d[k]['force_pred'][:,i] for k in MODES],ref[:,i])
def draw_cases():
    y,t,ref,pos,b,edges,d=db['go_up_stay_400g']
    fig,ax=layout(3,1,'400 g 举持时，门控始终开启，力值仍有偏差','795 步全程标载。浅绿表示四个臂轴持续低速，竖线标出两种推理给出不同力值的时刻。',[zero,rlegend,mlegend],h=6.5,share=True,gap=.18,top=1.15)
    for a in ax.flat:
        shade(a,t,b['quiet'],PALE)
        for xx in (12.04536,13.30634):a.axvline(xx,color=DX,lw=.85,ls=':')
    force(ax[0,0],t,ref,d);ax[0,0].set_ylabel('Fz  (N)')
    z=d['rollout'];err=np.abs(np.rad2deg(z['sim_q'][:,:4]-z['gt_q'][:,:4]))
    ax[1,0].plot(t,err.mean(1),c=G,lw=1.05);ax[1,0].set_ylabel('臂角平均绝对误差 (°)')
    ax[2,0].plot(t,abs(y[[f'vel{i}' for i in range(1,5)]]).max(axis=1),color=SIL,lw=.95)
    ax[2,0].set(xlabel='记录时间 (s)',ylabel='最大臂速 (rad/s)')
    out(fig,'hold400')
    y,t,ref,pos,b,edges,d=db['pick_place_500g']
    fig,ax=layout(4,1,'500 g 抓放的“低速”窗口包含夹爪闭合','只看标载开始附近。绿色为第 312–363 行，灰线为第 307 行的名义标签起点。事件偏差按记录时间计算。',[zero,rlegend,mlegend],h=7.45,share=True,gap=.19,top=1.15)
    for a in ax.flat:
        shade(a,t,b['quiet'],PALE);a.axvline(t[edges[0]],lw=.85,ls=':',color=K)
        a.set_xlim(4.85,6.56)
        for loc,c in [(t[324],M),(t[335],R)]:a.axvline(loc,color=c,ls=':',lw=.75)
    force(ax[0,0],t,ref,d);ax[0,0].set_ylabel('Fz  (N)')
    show_gate(ax[1,0],t,d);ax[1,0].set_ylabel('接触概率')
    ax[1,0].text(5.535,.62,'前向 +307 ms',ha='right',va='center',color=M,fontsize=9)
    ax[1,0].text(5.785,.33,'滚动 +498 ms',ha='left',va='center',color=R,fontsize=9)
    ax[2,0].plot(t,y.aperture,c=G,lw=1.5);ax[2,0].set(ylabel='单指位置 (mm)',ylim=(6.7,12))
    ax[3,0].plot(t,y.current5,c=DX,lw=1.2);ax[3,0].set(xlabel='记录时间 (s)',ylabel='夹爪电流 (mA)')
    out(fig,'pick500')
    fig,ax=layout(3,2,'200 g 与 400 g 抓放的未标载门控','橙色底纹为名义标签起止前后各 0.5 秒。200 g 的开启集中于标载前，400 g 还延续到标载结束后。',
        [zero,rlegend,mlegend,Patch(facecolor=PALE,label='远离切换的标载段')],h=6.65,gap=.26,top=1.38,share='col')
    for j,mass in enumerate([200,400]):
        y,t,ref,pos,b,edges,d=db[f'pick_place_{mass}g']
        for a in ax[:,j]:
            shade(a,t,b['tagged_far'],PALE);shade(a,t,b['near'],EDGE)
            for i in edges:a.axvline(t[i],lw=.8,c=K,ls=':')
        ax[0,j].set_title(f'{mass} g   ·   未标载开启 {int((d["rollout"]["gate"][~pos]>.5).sum())} → {int((d["force_only"]["gate"][~pos]>.5).sum())} 帧',loc='left',fontsize=10)
        force(ax[0,j],t,ref,d);ax[0,j].set_ylabel('Fz  (N)');ax[0,j].set_ylim(-5.1,.6)
        show_gate(ax[1,j],t,d);ax[1,j].set_ylabel('接触概率')
        ax[2,j].plot(t,y.current5,c=DX,lw=.9);ax[2,j].set(ylabel='夹爪电流 (mA)',xlabel='记录时间 (s)')
    out(fig,'unmarked')
def gallery():
    fig,axs=layout(3,3,'九条载荷与空载轨迹的逐帧比较','各列使用相同力值尺度。虚线与实线分别表示两条推理路径，缺失的参考分量沿用官方的零值映射。',[zero,rlegend,mlegend],h=7.25,w=10.7,gap=.51,space=.23,top=1.4,xleft=.075)
    for a,task in zip(axs.flat,[k for k in db if k.startswith(('pick_','go_'))]):
        y,t,ref,pos,b,e,d=db[task];force(a,t,ref,d)
        kind='抓放' if task.startswith('pick') else '举持'
        name='空载' if 'no_force' in task else task.split('_')[-1].replace('g',' g')
        a.set_title(kind+'   '+name,fontsize=10,loc='left');a.set_ylim(-5.65,.7);a.set_yticks([-5,-2.5,0])
        a.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    for a in axs[:,0]:a.set_ylabel('Fz  (N)')
    for a in axs[-1]:a.set_xlabel('时间 (s)')
    out(fig,'weight9')
    for refonly,name,title in [(False,'six_contact','六向接触轨迹的主轴外力'),(True,'six_reference','六条无接触参考轨迹的主轴预测')]:
        desc='方向沿用文件名。灰色曲线为传感器记录，正负号按数据原样保留。' if not refonly else '参考轨迹没有传感器读数。纵轴用毫牛顿，显示模型相对于官方零参考的微小输出。'
        fig,axs=layout(3,2,title,desc,[legend('零值参考' if refonly else '测力记录',K,':'),rlegend,mlegend],h=7.05,top=1.37)
        for i,axis in enumerate('xyz'):
            for j,side in enumerate(('plus','minus')):
                task=f'force_{axis}_{side}'+('_ref' if refonly else '')
                y,t,ref,pos,b,e,d=db[task];a=axs[i,j];scale=1000 if refonly else 1
                if not refonly:a.plot(t,ref[:,i],c=K,lw=.75,alpha=.55,ls=':')
                else:a.axhline(0,c=K,lw=.8,ls=':')
                traces(a,t,*[d[k]['force_pred'][:,i]*scale for k in MODES])
                a.set_ylabel('F'+axis+('  (mN)' if refonly else '  (N)'))
                if refonly and max(abs(d[k]['force_pred'][:,i]).max() for k in MODES)<.0001:a.set_ylim(-.1,.1)
                a.set_title(('+' if j==0 else '−')+axis.upper()+f'    /    {len(t)} 步',loc='left',fontsize=10)
                if i==2:a.set_xlabel('时间 (s)')
        out(fig,name)
def temperature():
    fig,ax=layout(1,2,'只交换温度，门控决策大面积翻转','同方向、同帧号的接触与参考轨迹互换输入。每个点是一条轨迹，短横线是全部帧的合并开启率。',[],h=4.6,xleft=.087,top=1.07,space=.25,bottom=.79)
    df=get('matched_inputs');df=df[df.segment=='all']
    labels=['原始输入','只换温度','只换电流','两者都换']
    for j,sub in enumerate(['contact','reference']):
        a=ax[0,j];a.set_title(('接触组','参考组')[j]+'   /   各 3,899 帧',loc='left',fontsize=10.5)
        for i,k in enumerate(['original','temperature','current','both']):
            dd=df[(df.subset==sub)&(df.variant==k)];v=100*dd.opened/dd.n
            x=i+np.linspace(-.16,.16,6);c=[SIL,R,M,DX][i]
            a.scatter(x,v,color=c,edgecolor='white',linewidth=.6,s=32,marker=['o','D','s','^'][i],zorder=3)
            avg=100*dd.opened.sum()/dd.n.sum()
            a.hlines(avg,i-.29,i+.29,lw=2,color=K,zorder=4)
            a.text(i,110,f'{avg:.1f}%',color=c,weight='bold',ha='center',va='center',size=9.8)
        a.set(ylim=(-5,117),xlim=(-.5,3.5),yticks=[0,25,50,75,100],xticks=range(4),xticklabels=labels)
        a.yaxis.set_major_formatter(PercentFormatter(100));a.set_ylabel('门控开启率')
    fig.text(.04,.044,'门控大于 0.5 计开启。只交换温度时，模型另外 31 维的逐帧输入不变。',size=8.9,color=SIL)
    out(fig,'temperature')
    fig,ax=layout(2,1,'第 4 电机前九帧温度与门控变化','上图展示 120 个文件各自的前缀温度。下图只取 +X 参考轨迹，固定其他输入后交换温度。',[
        legend('接触文件',R,'None','o'),legend('参考文件',M,'None','s'),legend('换入接触温度',DX),legend('参考原输入',M,'--')],h=6.4,gap=.48,top=1.24)
    z=get('prefix_temperatures');z=z[z.family=='force_sensor'];a=ax[0,0]
    for i,key in enumerate(['x_plus','x_minus','y_plus','y_minus','z_plus','z_minus']):
        for j,kind in enumerate(('contact_file','reference_file')):
            v=z[(z.direction==key)&(z.label==kind)].T4.to_numpy()
            a.scatter(i+(-.16 if not j else .16)+np.linspace(-.09,.09,10),v,s=23,marker='o' if not j else 's',c=R if not j else M,edgecolor='white',linewidth=.5)
    a.set_xticks(range(6),['+X','−X','+Y','−Y','+Z','−Z']);a.set_ylabel('前九帧均温 (°C)');a.set_xlim(-.55,5.55)
    task='force_x_plus_ref';n=np.load(X/'sensitivity_final'/f'{task}.npz',allow_pickle=False);t=db[task][1];a=ax[1,0]
    a.plot(t,n['temperature_gate'],c=DX,lw=1.15);a.plot(t,n['original_gate'],c=M,ls='--',lw=1.2);a.axhline(.5,c=SIL,ls=':',lw=.8)
    a.set(ylim=(-.07,1.07),yticks=[0,.5,1],ylabel='接触概率',xlabel='时间 (s)')
    out(fig,'prefix_gate')
def crash():
    fig,ax=layout(3,1,'第 2,000 轮切换窗口时，GPU 分配失败','上图为训练与验证全程，中、下图按北京时间放大退出前的最后五分钟。缺少进程独占显存与连续内存块记录。',[
    legend('训练损失',M),legend('验证损失',R,'--'),legend('最后有效训练事件',G,':'),legend('GPU 分配异常',DX,'--')],h=6.8,top=1.17,gap=.49)
    d=get('r2_training');g=get('r2_gpu_tail');g.time=pd.to_datetime(g.time)
    a=ax[0,0];a.plot(d.step,d['Loss/Train_Total'],color=M,lw=.55);v=d.dropna(subset=['Loss/Val_Total']);a.plot(v.step,v['Loss/Val_Total'],color=R,lw=1,ls='--')
    a.set(ylabel='总损失',xlabel='训练轮次（从 0 开始）',xlim=(-5,2010));a.set_xticks([0,500,1000,1500,1999])
    origin=pd.Timestamp('2026-12-10 21:00:00');sec=lambda t:(pd.Timestamp(t)-origin).total_seconds()
    for i,col in enumerate(['used_MiB','util_pct'],1):
        a=ax[i,0];a.plot((g.time-origin).dt.total_seconds(),g[col]/(1024 if i==1 else 1),c=M if i==1 else SIL,lw=1.2)
        a.axvline(sec('2026-12-10 21:01:09.949'),c=G,ls=':',lw=1.6)
        a.axvline(sec('2026-12-10 21:03:34.758'),c=DX,ls='--',lw=1.25)
        a.set(ylabel='整卡显存 (GiB)' if i==1 else 'GPU 利用率 (%)',xlim=(-80,228),ylim=(0,9 if i==1 else 102))
        ticks=[-60,0,60,120,180,220];a.set_xticks(ticks,[(origin+pd.Timedelta(seconds=v)).strftime('%H:%M:%S') for v in ticks])
    ax[-1,0].set_xlabel('北京时间')
    out(fig,'r2_stop')
if __name__=='__main__':draw_cases();gallery();temperature();crash()
