"""Plots from verified rollouts and matching CSV indices. Optional NA_QA_DIR enables layout checks."""
from pathlib import Path
import os,sys,math
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import yaml
from inventory import KIT,save
TEAL='#00786E';ORANGE='#CB5104';BLUE='#006FAB';DARK='#162E3E';SLATE='#516677'
def style():
    path=Path(os.environ.get('NA_FONT','/mnt/c/Windows/Fonts/msyh.ttc'))
    if path.exists():
        fm.fontManager.addfont(str(path))
        mpl.rcParams['font.family']=fm.FontProperties(fname=str(path)).get_name()
    mpl.rcParams.update({'font.size':9.5,'axes.labelsize':9.5,'axes.titlecolor':DARK,'text.color':DARK,
        'axes.labelcolor':DARK,'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,
        'axes.edgecolor':'#A9B7C2','xtick.color':SLATE,'ytick.color':SLATE,'axes.linewidth':.65,
        'xtick.labelsize':8.5,'ytick.labelsize':8.5,'lines.linewidth':1.15,'legend.frameon':False,
        'axes.axisbelow':True,'grid.color':'#DBE4E9','grid.linewidth':.55,'figure.dpi':120})
style()
def plot_set(n,m,title,desc,legend=(),h=6.15,share=False):
    fig,axs=plt.subplots(n,m,figsize=(9.25,h),squeeze=False,sharex=share)
    fig.subplots_adjust(left=.093,right=.973,bottom=.62/h,top=1-(1.21 if legend else .94)/h,
                        hspace=.20 if share else .48,wspace=.28)
    fig.text(.04,1-.27/h,title,fontsize=15,weight='bold',va='center')
    fig.text(.04,1-.58/h,desc,fontsize=9.1,color=SLATE,va='center')
    if legend:
        handles=[Line2D([],[],color=c,ls=ls,lw=1.7,label=l) for l,c,ls in legend]
        fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.028,1-.90/h),ncol=len(handles),fontsize=9)
    for a in axs.flat:
        a.grid(axis='y')
        a.yaxis.set_major_locator(MaxNLocator(nbins=4))
        a.margins(x=0,y=.14)
    return fig,axs
def export(fig,out,name):
    if os.environ.get('NA_QA_DIR'):
        sys.path.insert(0,os.environ['NA_QA_DIR'])
        from visual_qa import audit_layout
        checks=audit_layout(fig)
        print(name,checks)
        if any(level=='FAIL' for level,msg in checks):raise RuntimeError(checks)
    if os.environ.get('NA_PREVIEW'):
        fig.savefig(Path(os.environ['NA_PREVIEW'])/(name+'.png'),dpi=112)
    fig.savefig(out/(name+'.png'),dpi=300,facecolor='white')
    plt.close(fig)
def get(src,group,task):
    cfg=yaml.safe_load((src/'configs'/(group+'.yaml')).read_text())
    raw=pd.read_csv(src/cfg['test_datasets'][task])
    with np.load(src/'outputs'/(group+'_rollouts')/(task+'_rollout.npz'),allow_pickle=False) as d:
        z={k:d[k] for k in d.files}
    assert len(raw)==len(z['gate'])+1
    return raw,raw.timestamp.to_numpy()-raw.timestamp.iloc[0],z
def curves(a,t,ref,pred):
    a.plot(t,ref,c=TEAL,lw=1.35)
    a.plot(t,pred,c=ORANGE,lw=1.15,ls=(0,(4,2)))
def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    legend=[('测力传感器记录',TEAL,'-'),('MJX 滚动预测',ORANGE,'--')]
    fig,ax=plot_set(3,2,'六方向外力的实测与预测','每个面板显示任务主轴的有符号力。方向沿用数据集命名，横轴为记录时间。',legend,h=7.1)
    for i,axis in enumerate('xyz'):
        for j,side in enumerate(('plus','minus')):
            df,t,z=get(src,'force_sensor',f'force_{axis}_{side}')
            a=ax[i,j];a.set_ylabel('F'+axis+'  (N)')
            curves(a,t[:-1],z['force_gt'][:,i],z['force_pred'][:,i])
            err=np.mean(np.abs(z['force_gt'][:,i]-z['force_pred'][:,i]))
            a.set_title(('+' if not j else '−')+axis.upper()+f'    主轴 MAE  {err:.3f} N',loc='left',fontsize=9.8)
            if i==2:a.set_xlabel('时间 (s)')
    export(fig,out,'directions')
    fig,ax=plot_set(3,1,'三维测力记录与模型预测','OMX  ·  −X 任务  ·  三轴按同一时间刻度排列，保留传感器原始波动。',legend,h=6.3,share=True)
    df,t,z=get(src,'force_sensor','force_x_minus')
    for i,a in enumerate(ax.flat):
        curves(a,t[:-1],z['force_gt'][:,i],z['force_pred'][:,i])
        a.set_ylabel('F'+'xyz'[i]+'  (N)')
    ax[-1,0].set_xlabel('时间 (s)');export(fig,out,'force_xyz')
    fig,ax=plot_set(2,1,'举持与抓放的竖直力','质量换算值仅在带载时段有标签。缺测帧按官方评估映射为 0 N，灰色底纹表示未标载时段。',
        [('名义载荷',TEAL,'-'),('MJX 滚动预测',ORANGE,'--')],h=5.65)
    for i,task in enumerate(('go_up_stay_400g','pick_place_500g')):
        df,t,z=get(src,'weight_all',task)
        a=ax[i,0]
        a.set_title(('400 g 举持','500 g 抓放')[i],loc='left',fontsize=10)
        a.fill_between(t[:-1],0,1,where=df.force_z.to_numpy()[:-1]==-999,transform=a.get_xaxis_transform(),color='#EAEFF2',zorder=-2)
        curves(a,t[:-1],z['force_gt'][:,2],z['force_pred'][:,2]);a.set_ylabel('Fz  (N)')
    ax[-1,0].set_xlabel('时间 (s)');export(fig,out,'payload')
    fig,ax=plot_set(3,1,'接触门控与电机电流','OMX  ·  500 g 抓放  ·  浅绿色为带载标签区间。门控阈值 0.5，电流为同一条 CSV 的记录值。',
        [('接触概率',TEAL,'-'),('决策阈值',SLATE,'--'),('第 3 轴电流',BLUE,'-'),('夹爪电流',ORANGE,'-')],h=6.35,share=True)
    for a in ax.flat:
        a.fill_between(t[:-1],0,1,where=z['force_gt'][:,2]!=0,transform=a.get_xaxis_transform(),color='#DDF2EA',zorder=-2)
    ax[0,0].plot(t[:-1],z['gate'],c=TEAL);ax[0,0].axhline(.5,c=SLATE,ls='--',lw=.85)
    ax[0,0].set(ylim=(-.06,1.06),ylabel='门控概率',yticks=[0,.5,1])
    for j,col in enumerate(('current3','current5'),1):
        a=ax[j,0];a.plot(t[:-1],df[col].to_numpy()[:-1],c=[BLUE,ORANGE][j-1],lw=.9)
        a.set_ylabel(('J3' if j==1 else '夹爪')+'  (mA)')
    ax[-1,0].set_xlabel('时间 (s)');export(fig,out,'gate_current')
    fig,ax=plot_set(5,1,'关节与夹爪的轨迹跟踪误差','OMX  ·  500 g 抓放  ·  每一步用预测位置减去下一帧记录位置。夹爪按单指滑块位移计算。',h=7.6,share=True)
    for j,a in enumerate(ax.flat):
        err=np.rad2deg(z['sim_q'][:,j]-z['gt_q'][:,j]) if j<4 else 1000*(z['sim_q'][:,4]-z['gt_q'][:,5])
        a.axhline(0,c=SLATE,lw=.7)
        a.plot(t[1:],err,c=BLUE if j<4 else ORANGE,lw=1)
        a.set_ylabel(f'J{j+1}  (°)' if j<4 else '单指  (mm)')
    ax[-1,0].set_xlabel('时间 (s)');export(fig,out,'tracking')
    fig,ax=plot_set(2,2,'四档载荷的抓放时序','同一载荷模型，灰色区间为未标载帧。每条轨迹取自各自独立的公开测试文件。',
        [('名义 Fz',TEAL,'-'),('预测 Fz',ORANGE,'--')],h=5.85)
    for a,m in zip(ax.flat,(200,300,400,500)):
        df,t,z=get(src,'weight_all',f'pick_place_{m}g')
        a.fill_between(t[:-1],0,1,where=z['force_gt'][:,2]==0,transform=a.get_xaxis_transform(),color='#EAEFF2',zorder=-2)
        curves(a,t[:-1],z['force_gt'][:,2],z['force_pred'][:,2])
        a.set_title(f'{m} g',loc='left',fontsize=10);a.set_ylabel('Fz  (N)');a.set_ylim(-5.6,.5)
    for a in ax[-1]:a.set_xlabel('时间 (s)')
    export(fig,out,'load_changes')
if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
