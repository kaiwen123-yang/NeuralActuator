"""Rebuild the two R1 cross-checks and matched trajectory comparison on the publication PC."""
from pathlib import Path
import csv,json,math,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
p=Path(__file__).resolve().parents[1]/'reports/server96'
out=p/'parallel/author-20261216'
def table(f):
    with f.open(encoding='utf-8') as fp:return list(csv.DictReader(fp,delimiter='\t'))
def save(n,rows):
    with (out/n).open('w',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def meta(d):return json.loads(d.read_bytes())
def cross():
    rows=[]
    for job,rel in [('weight_all','omx_weight_all_ema'),('force_sensor','omx_force_sensor')]:
        prev=p/'r1'/job;now=out/'cases'/('pub-'+rel+'-params')
        saved=meta(prev/'result.json');v=meta(now/'verified.json')
        assert saved['evaluation_exit_code']==0 and v['field']=='params' and saved['checkpoint_sha256']==v['sha256']
        key=lambda d:{(r['task'],r['window']):r for r in table(d/'tasks.tsv')}
        a=key(prev);b=key(now)
        assert set(a)==set(b)
        for col in ('J1_deg','J2_deg','J3_deg','J4_deg','finger_mm','xyz_N','Fz_N'):
            diff=[abs(float(a[t][col])-float(b[t][col])) for t in a]
            assert all(math.isfinite(x) for x in diff)
            rows.append(dict(job=job,file=rel,checkpoint_sha256=v['sha256'],metric=col,matched=len(diff),
                   max_abs_error=max(diff),mean_abs_error=statistics.mean(diff)))
    save('r1-agreement.tsv',rows)
    print([(s['job'],s['metric'],round(s['max_abs_error'],6)) for s in rows if s['metric'] in ('J1_deg','xyz_N')])
def draw():
    fonts=[Path('C:/Windows/Fonts/msyh.ttc'),Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
    font=FontProperties(fname=str(next(x for x in fonts if x.exists()))).get_name()
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'text.color':'#102631','axes.labelcolor':'#425765'})
    raw=[r for r in table(out/'vs-release.tsv') if r['selection']=='best_test' and r['window']=='full' and r['subset']=='all']
    fig,axes=plt.subplots(2,2,figsize=(13.5,8.2))
    fig.subplots_adjust(left=.075,right=.976,top=.75,bottom=.155,hspace=.55,wspace=.19)
    fig.text(.05,.944,'D54 在训四项与作者公开文件的关节误差',weight='bold',fontsize=21)
    fig.text(.05,.888,'原训练日志每次全程测试，先按任务平均，再取四关节中的最大值。纵轴单位为度，越低越好，各图刻度不同。',fontsize=12)
    fig.text(.05,.834,'━  D54 当前参数',color='#14679C',fontsize=11)
    fig.text(.235,.834,'●  D54 取样时的 best_test',color='#008057',fontsize=11)
    fig.text(.495,.834,'┄  作者公开文件的默认参数，统一在 CPU 复算',color='#A44409',fontsize=11)
    points=[]
    for ax,c,name in zip(axes.flat,['W2','W4','S1','U2'],['载荷第一次微调','固定夹爪空载微调','六方向外力','抓放子集']):
        r,=[r for r in raw if r['code']==c];ref=float(r['author_max_mean_joint_deg'])
        limit=int(meta(out/'capture.json')['weights'][c+'-last']['epoch'])
        logs=[v for v in table(p/'r2'/c/'tests.tsv') if int(v['epoch'])<=limit]
        xs=[int(v['epoch']) for v in logs];ys=[float(v['Test/Max_deg']) for v in logs]
        assert len(logs)==limit//100 and min(ys)==ys[xs.index(int(r['epoch']))]
        for i,y in zip(xs,ys):points.append(dict(code=c,epoch=i,gpu_max_mean_deg=y,reference_cpu_deg=ref,selected=i==int(r['epoch'])))
        if c in ('S1','U2'):
            offset=xs.index(2000)
            xs,ys=xs[offset:],ys[offset:]
            name+='（自 2000 轮）'
        ax.plot(xs,ys,color='#14679C',lw=1.5)
        ax.axhline(ref,color='#A44409',ls='--',lw=1.65)
        ax.scatter(int(r['epoch']),min(ys),s=46,color='#008057',zorder=10,edgecolors='white',linewidth=.9)
        ax.set_title(c+'  '+name,fontsize=13,loc='left',pad=9,weight='bold')
        ax.set_title('本地最低 %.3f°   作者 %.3f°'%(min(ys),ref),fontsize=10.7,loc='right',pad=10,color='#405460')
        ax.set_xlim(2000 if c in ('S1','U2') else 0,limit*1.015);ax.margins(y=.12)
        ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#aebec6')
        ax.yaxis.grid(True,alpha=.23);ax.tick_params(axis='both',colors='#445c68',length=0,pad=5)
    fig.text(.05,.065,'横轴为原训练轮号。W2 对照作者载荷末阶段 raw 文件，仍缺 W3。虚线表示公开模型的实测值，逐任务早停另行计算。',fontsize=11,color='#415464')
    save('chart-data.tsv',points);fig.savefig(out/'comparison.png',dpi=108,bbox_inches='tight',pad_inches=.26)
    plt.close(fig)
if __name__=='__main__':cross();draw()
