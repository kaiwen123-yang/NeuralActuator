"""Draw the derived feedback time series. Source is analysis/plot_arrays.npz."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import FuncFormatter,MultipleLocator
p=Path(__file__).resolve().parent
font_file=Path("C:/Windows/Fonts/msyh.ttc")
if font_file.exists():
    font_manager.fontManager.addfont(str(font_file))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font_file)).get_name()
else:
    plt.rcParams["font.family"]=["Noto Sans CJK SC","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
z=np.load(p/'plot_arrays.npz',allow_pickle=False)
t,q,u,g,m,i,w,zlim=[z[k] for k in ('t','q','u','goal','m','i','w','limit')]
dark='#132d41'
soft='#526779'
blue='#006d8c'
orange='#d96623'
fig,ax=plt.subplots(3,1,figsize=(12.4,8.4),dpi=145,sharex=True,
                     gridspec_kw={'height_ratios':[2.1,1,1]})
fig.subplots_adjust(left=.112,right=.965,top=.817,bottom=.119,hspace=.22)
fig.patch.set_facecolor('white')
fig.text(.047,.939,'PiPER H    /    J1 空载往返实测',fontsize=21,color=dark,weight='bold')
fig.text(.047,.894,'2026-12-16  18:29   ·   第二开发平台   ·   仅底座转动一轮   ·   夹爪未收到指令',fontsize=11.3,color=soft)
for a in ax:
    for s in a.spines.values(): s.set_visible(False)
    a.set_axisbelow(True)
    a.tick_params(axis='both',length=0,pad=8,labelsize=10,colors=soft)
    a.set_facecolor('#fbfcfd')
    a.grid(axis='y',color='#dce6ec',linewidth=.75)
    for l,r,c in zip(zlim,zlim[1:],['#e9f5f7','#fff1dc','#eef0fb']):
        a.axvspan(l,r,color=c,ec='none',zorder=-3)
    for v in zlim:a.axvline(v,ls='--',color='#a7b9c6',lw=.8,zorder=-1)
    a.axhline(0,color='#bac8cf',lw=1,zorder=0)
    a.set_xlim(-.65,12.1)
for x,lab in zip([.15,*((zlim[:-1]+zlim[1:])/2),11.12],['起始静止','去程  4.04 s','停留','回程  4.03 s','返回静止']):
    ax[0].text(x,1.045,lab,ha='center',va='bottom',transform=ax[0].get_xaxis_transform(),fontsize=10,color=soft)
ax[0].plot(t,q,color=blue,lw=2.5,label='J1 角度反馈',zorder=3)
ax[0].step(u,g,where="post",color=orange,lw=1.65,dashes=[4,2.2],label='下发目标',zorder=4)
ax[0].set_ylim(-.26,3.51)
ax[0].set_yticks([0,1,2,3])
ax[0].set_ylabel("J1 角度 (°)",color=dark,fontsize=11,labelpad=14)
ax[0].legend(ncol=1,loc='upper left',bbox_to_anchor=(.012,.97),frameon=False,labelcolor=dark,fontsize=10.8)
for a,b,l,xx,yy in [(5.57,2.923,'实测 2.923°   /   目标 3.000°',7.14,3.12),(10.36,0,'返回 0.000°',10.42,.85)]:
    ax[0].scatter([a],[b],s=43,color=blue,edgecolor="white",zorder=5)
    ax[0].annotate(l,xy=(a,b),xytext=(xx,yy),color=dark,fontsize=11,va='center',ha='left',
                   arrowprops=dict(arrowstyle='-',color=soft,lw=.8,relpos=(0,.5)))
ax[1].plot(m,i,c='#32669e',lw=.82)
ax[1].set_ylabel("电流读数 (mA)",color=dark,fontsize=10.8,labelpad=7)
ax[1].set_yticks([-300,-150,0,150,300])
ax[1].set_ylim(-350,345)
ax[2].plot(m,w,c='#247b67',lw=.9)
ax[2].set_ylabel("电机速度 (rad/s)",color=dark,fontsize=10.8,labelpad=7)
ax[2].set_yticks([-.12,-.06,0,.06,.12])
ax[2].set_ylim(-.15,.16)
ax[2].set_xticks(np.arange(13))
ax[2].set_xlabel('相对首组关节目标的时间 (s)',fontsize=10.8,labelpad=7,color=dark)
fig.text(.047,.019,'图示为动作附近时段。J1 电流按 SDK 有符号方式解码，速度为电机侧读数，两者均未换算为物理关节力矩。',fontsize=9.8,color=soft)
fig.savefig(p/'j1_feedback.png',facecolor='white')
