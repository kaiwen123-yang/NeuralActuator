"""Plot the logged GPU test series separately from CPU replay on unchanged inputs."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm, ticker
D=Path(__file__).resolve().parents[1]/"reports/server96/parallel/fu-20261214"
def rows(name):
    with (D/name).open(encoding="utf8",newline="") as src:
        return list(csv.DictReader(src,delimiter="\t"))
def draw():
    font=next((v for v in ["Microsoft YaHei","Noto Sans CJK SC","SimHei"] if v in {f.name for f in fm.fontManager.ttflist}),None)
    if not font:raise RuntimeError("Please install a CJK font for rendering")
    ink="#132F43";muted="#425E72";blue="#156689";red="#B63622";green="#087665"
    mpl.rcParams.update({"font.family":font,"font.size":10,"text.color":ink,"axes.labelcolor":muted,
      "xtick.color":muted,"ytick.color":muted,"axes.spines.top":False,"axes.spines.right":False,
      "axes.spines.left":False,"axes.edgecolor":"#9BAFB9","xtick.major.size":0,"ytick.major.size":0})
    fig=plt.figure(figsize=(12.5,6.7),dpi=150)
    fig.text(.052,.918,"F1 和 U1 的后期权重在真实记录输入下也频繁触及控制上限",size=19,weight="bold")
    fig.text(.052,.855,"左图取原训练每 100 轮的全程测试，纵轴为对数刻度。右图用同一组测试轨迹在 CPU 上测量五个控制通道。",color=muted,size=11)
    gs=fig.add_gridspec(2,2,left=.082,right=.945,bottom=.165,top=.745,wspace=.28,hspace=.61,width_ratios=[2.4,1.05])
    for i,(code,title,begin) in enumerate([("F1","固定夹爪空载",15300),("U1","举持子集",10300)]):
        tab=rows(code+"-timeline.tsv")
        x=[int(r["epoch"]) for r in tab];y=[float(r["test_max_deg"]) for r in tab]
        j=y.index(min(y));c=x.index(begin)
        ax=fig.add_subplot(gs[i,0])
        ax.set_title(f"{code}   {title}     /     全程最差关节 MAE（度）",loc="left",size=12,pad=12)
        ax.set_xlim(0,17100);ax.set_ylim(.43,300);ax.set_yscale("log")
        ax.set_xticks([0,2000,5000,8000,11000,14000,17000],labels=["0","2,000","5,000","8,000","11,000","14,000","17,000"])
        ax.set_yticks([1,10,100],labels=["1","10","100"]);ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(axis="y",color="#DFE8EB",lw=.9)
        ax.axvline(5000,color="#91A9B5",ls="--",lw=1)
        ax.text(5180,110,"进入最终窗口",size=9,color=muted)
        ax.plot(x[:c+1],y[:c+1],color=blue,lw=1.65)
        ax.plot(x[c:],y[c:],color=red,lw=2.1)
        for k,col in [(j,green),(-1,red)]:ax.scatter(x[k],y[k],s=28,color=col,zorder=5)
        ax.annotate(f"{x[j]:,} 轮   {y[j]:.2f}°",(x[j],y[j]),xytext=(9,-12) if i==0 else (-13,16),
            textcoords="offset points",ha="left" if i==0 else "right",color=green,weight="bold",size=9.6)
        ax.annotate(f"{x[-1]:,} 轮   {y[-1]:.2f}°",(x[-1],y[-1]),xytext=(-51,-5) if i==0 else (0,-30),
            ha="right" if i==0 else "left",textcoords="offset points",color=red,weight="bold",size=9.6)
        if i:ax.set_xlabel("训练轮次（零基）")
        controls=rows(code+"-controls.tsv")
        bx=fig.add_subplot(gs[i,1])
        bx.set_title("至少一通道触限的帧占比",loc="left",pad=12,size=12)
        for z,tag in enumerate(["recorded_input","closed_loop"]):
            for m,role in enumerate(["best_test","last"]):
                r,=[r for r in controls if r["role"]==role and r["mode"]==tag]
                v=float(r["frac_any"])*100
                offset=1-z+(.155 if m==0 else -.155)
                bx.barh(offset,100,color="#EDF2F4",height=.25)
                bx.barh(offset,v,color=[green,red][m],height=.25)
                bx.text(v+2,offset,f"{v:.2f}%",color=[green,red][m],va="center",size=9.4)
        bx.set_xlim(0,127);bx.set_ylim(-.48,1.48)
        bx.set_yticks([1,0],labels=["记录输入","闭环滚动"]);bx.set_xticks([]);bx.spines["bottom"].set_visible(False)
    fig.text(.693,.103,"■  best_test",color=green,size=10)
    fig.text(.798,.103,"■  最后周期权重",color=red,size=10)
    fig.text(.052,.035,"D54    /    2026-12-14       两次训练均由人工中止。右侧为诊断，未使用这些回放分数填入论文结果表。",color=muted,size=9.5)
    fig.savefig(D/"regression.png",facecolor="white")
    plt.close(fig)
if __name__=="__main__":draw()
