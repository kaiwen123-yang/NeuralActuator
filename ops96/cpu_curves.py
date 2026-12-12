"""CPU-only fixed-window joint trends and latest per-task matrices, outside the author loop."""
from cpu_shared import *
import io,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap

COLORS=['#006f70','#de6136','#2b58a0','#857139','#813d71','#4f7146','#704d32']
INK='#132f43'
LABEL='#466174'
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','text.color':INK,
    'axes.labelcolor':LABEL,'xtick.color':LABEL,'ytick.color':LABEL,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#bacbd3','axes.axisbelow':True})
PALETTE=LinearSegmentedColormap.from_list('joint',['#f3f7f9','#bae1df','#6fc0bc','#208d92','#114966'])
PALETTE.set_bad('#ececef')
def number(v):
    if v in ('','NA',None):return math.nan
    a=float(v)
    return a if math.isfinite(a) else math.nan

def draw(packet):
    c,r,raw,latest=packet
    tsvrows=list(csv.DictReader(io.StringIO(raw.decode('utf8')),delimiter='\t'))
    require(len(tsvrows)==r['tests'] and int(tsvrows[-1]['epoch'])==r['last_epoch'],'test history')
    steps=[int(s['epoch']) for s in tsvrows]
    dim=7 if c[0]=='P' else 5 if c[0] in 'OX' else 4
    available={int(l['test_window']) for l in latest if l['test_window'].isdigit()}
    third=500 if c=='S1' else 600
    wins=[w for w in (100,300,third) if w in available]
    for w in sorted(available,reverse=True):
        if len(wins)>=3:break
        if w not in wins:wins.append(w)
    wins.sort()
    require(bool(wins),'no logged horizons')
    tasks=sorted({l['task'] for l in latest})
    keys=['J'+str(j+1) for j in range(dim)]
    cells={(l['task'],l['test_window']):l for l in latest}
    matrices=[]
    for w in wins:
        matrices.append(np.asarray([[number(cells.get((task,str(w)),{}).get(k)) for k in keys] for task in tasks]))
    cap=max(.01,float(np.nanmax(matrices)))
    fig=plt.figure(figsize=(14.8,5.5+.31*len(tasks)),dpi=120)
    fig.text(.028,.944,f'{c}    /    {JOBS[c][0]}',fontsize=19,fontweight='bold')
    fig.text(.028,.896,'Training diagnostics     •     Joint MAE in degrees     •     Fixed rollout horizons     •     Test observations only',color=LABEL,fontsize=10)
    fig.text(.977,.943,'EPOCH  '+f"{steps[-1]:,}",ha='right',fontsize=14,weight='bold',color=COLORS[0])
    fig.text(.977,.898,f"{len(steps)} tests   /   training horizon {r['training_window']}",ha='right',color=LABEL)
    left=.208;gap=.029;width=(.979-left-2*gap)/3
    bounds=read(PUBLIC/'r0/jobs.json')[c]['settings'].get('curriculum_epochs',[])
    fig.text(.028,.776,'Test curves',fontsize=12,weight='bold')
    fig.text(.028,.734,'All logged tasks',color=LABEL)
    for j,k in enumerate(keys):
        fig.text(.03+(j%3)*.047,.688-(j//3)*.044,k,color=COLORS[j],weight='bold')
    fig.text(.028,.523,'Dashed lines mark\ntraining stage changes.',color=LABEL,fontsize=8.5)
    fig.text(.028,.441,'Latest test by task',fontsize=11,weight='bold')
    records=0
    for i,w in enumerate(wins):
        x0=left+i*(width+gap)
        a=fig.add_axes([x0,.558,width,.24])
        a.set_title(str(w)+' steps',loc='left',fontsize=12,fontweight='bold',pad=8)
        for j,k in enumerate(keys):
            series=[number(v.get('Test_Window/'+k+'@'+str(w))) for v in tsvrows]
            a.plot(steps,series,lw=1.25,color=COLORS[j],marker='.' if len(steps)<=20 else None,ms=3)
            records+=sum(math.isfinite(x) for x in series)
        for x in bounds:
            if x<=steps[-1]:a.axvline(x,color=LABEL,linewidth=.8,linestyle='--')
        a.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
        a.yaxis.set_major_locator(MaxNLocator(nbins=4))
        a.tick_params(labelsize=8)
        a.grid(axis='y',color='#dfe7ec',lw=.8)
        a.set_ylim(bottom=0)
        b=fig.add_axes([x0,.115,width,.301])
        b.imshow(matrices[i],cmap=PALETTE,vmin=0,vmax=cap,aspect='auto',interpolation='nearest')
        b.set_xticks(range(dim),keys)
        b.xaxis.tick_top()
        b.set_yticks(range(len(tasks)),[t.replace('_',' ') for t in tasks] if i==0 else ['']*len(tasks))
        b.tick_params(axis='y',labelsize=7.7)
        b.tick_params(length=0)
        for edge in b.spines.values():edge.set_visible(False)
        for (row,col),val in np.ndenumerate(matrices[i]):
            b.text(col,row,f'{val:.2f}' if np.isfinite(val) else 'NA',ha='center',va='center',
                   color='white' if val>.63*cap else INK,fontsize=8.3)
    fig.text(.028,.04,'Original test values   /   independent curve scales   /   shared matrix scale per page   /   NA = unavailable',color=LABEL,fontsize=8.6)
    fig.text(.977,.04,'D54     •     '+r['run_id'],ha='right',color=LABEL,fontsize=8.6)
    buf=io.BytesIO()
    try:fig.savefig(buf,format='png',dpi=120)
    finally:plt.close(fig)
    data=buf.getvalue()
    require(records>0 and data.startswith(b'\x89PNG'),'render error')
    return dict(code=c,run_id=r['run_id'],epoch=steps[-1],test_windows=wins,tests=len(steps),
                tasks=len(tasks),snapshot_sha256=r['snapshot_sha256'],curve_points=records,
                png_sha256=hashlib.sha256(data).hexdigest()),data
