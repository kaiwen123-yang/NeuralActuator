"""Plot CPU/PC/board timing evidence. Run on the publisher PC."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.ticker import FixedLocator
import numpy as np
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.is_file():fm.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':fm.FontProperties(fname=str(font)).get_name() if font.is_file() else 'Noto Sans CJK SC',
    'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
    'axes.spines.left':False,'axes.edgecolor':'#ccd6e2','axes.labelcolor':'#405970','text.color':'#152f46',
    'xtick.color':'#496174','ytick.color':'#24415a','axes.axisbelow':True})
dest=Path(__file__).resolve().parents[2]/'reports/server96/preparation-20261212/nx'
with (dest/'comparisons.tsv').open() as f:
 rows=[r for r in csv.DictReader(f,delimiter='\t') if r['source'].startswith('NX_') and r['comparison'].startswith('desktop_GPU_')]
assert len(rows)==4
groups=['force_sensor','weight_all']
series=['NX_GPU_default','NX_GPU_highest']
rows=sorted(rows,key=lambda r:(groups.index(r['group']),series.index(r['source'])))
assert sum(int(r['frames']) for r in rows)==2*15037
colors=['#32699d','#008878']*2
fig=plt.figure(figsize=(14,6.2),dpi=135)
fig.text(.045,.90,'Jetson Orin NX  |  同一批录制输入的逐帧推理',fontsize=21,weight='bold')
fig.text(.045,.831,'官方 OMX 载荷与外力权重     /     21 条轨迹     /     每次 15,037 帧     /     两档设置均与电脑 GPU 同档比较',fontsize=12,color='#406179')
y=np.array([3.5,2.6,1.2,.3])
for k,(pos,title) in enumerate([(.143,'板端每帧耗时 P95（毫秒）'),(.58,'跨设备力分量最大绝对差（N，对数轴）')]):
 a=fig.add_axes([pos,.255,.365,.458]);a.set_title(title,loc='left',pad=13,fontsize=13,weight='bold')
 a.set_ylim(-.34,4.25)
 a.set_yticks(y,['外力 · 默认','外力 · 统一精度','载荷 · 默认','载荷 · 统一精度'] if not k else ['']*4)
 a.tick_params(axis='both',length=0,pad=9)
 a.grid(axis='x',color='#e4ebf1')
 if not k:
  v=[float(r['latency_p95_ms']) for r in rows]
  a.set_xlim(0,19);a.set_xticks([0,4,8,12,17]);a.barh(y,v,color=colors,height=.56)
  a.axvline(17,ls='--',color='#b66324',lw=1.4)
  for row,x in zip(y,v):a.text(x+.35,row,f'{x:.2f}',va='center')
 else:
  a.set_xscale('log');a.set_xlim(1e-7,1)
  a.set_xticks([1e-7,1e-5,.001,.1,1],['1e−7','1e−5','0.001','0.1','1'])
  a.minorticks_off()
  for row,x,co in zip(y,[float(r['force_pred_max_abs']) for r in rows],colors):
   a.plot(x,row,'o',color=co,ms=10)
   a.annotate(f'{x:.3g}',(x,row),xytext=(-10 if x>.002 else 10,0),textcoords='offset points',
              va='center',ha='right' if x>.002 else 'left',color=co,fontsize=12)
fig.text(.046,.107,'虚线为原录制间隔 17 毫秒。计时含单帧输入、网络推理及输出回读，不含特征构造、首次编译、现场通信或控制。',color='#435c72')
fig.text(.046,.052,'统一精度使用最高矩阵乘法精度进行离线核对。结果衡量设备间数值差异，不能用来判断真实外力估计精度。',color='#435c72')
fig.savefig(dest/'orin_comparison.png',facecolor='white')
