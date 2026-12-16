"""Diagnose early drift with the same 300-step start in each of the 12 test recordings."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from recordings import ROOT, Split, CONFIG, require, sha
from evaluate import units,SCALE

HERE=Path(__file__).resolve().parent.parent/'reports/piper5080-r2/diagnostics'
LENGTH=300
REPORT_STEPS=(1,2,5,10,20,30,60,100,128,192,256,300)
def read(f):return json.loads(f.read_text())

def compare(mode,run,epoch):
    data=Split(mode,'test')
    windows=list(units(data,LENGTH))
    require([u[0]['id'] for u in windows]==data.names,'incomplete or reordered set')
    refs=read(HERE.parent/f'{mode}_baselines.json')['method']
    refs.update(read(HERE.parent/f'{mode}_gpu_mjx.json'))
    paths=dict(hold=ROOT/f'{mode}_hold.npz',target=ROOT/f'{mode}_target.npz',
               nominal_pd=ROOT/f'{mode}_gpu_mjx_nominal_pd.npz',
               current_linear=ROOT/f'{mode}_gpu_mjx_current_linear.npz')
    for ep in sorted(n for n in {100,500,epoch} if n<=epoch):
        name=f'neural_{ep:06d}'
        d=HERE.parent/f'e{ep:06d}'
        file=ROOT/run/mode/f'at_{ep:06d}.npz'
        require(sha(file)==read(d/'checkpoint.json')['tracks'][mode]['prediction_sha256'],'prediction file changed')
        paths[name]=file
        refs[name]=read(d/f'{mode}_scores.json')['scores']
    out=[]
    curves={}
    for key,file in paths.items():
        errors=[]
        ref=refs[key][str(LENGTH)]
        with np.load(file,allow_pickle=False) as store:
            for item,j,a,b in windows:
                rid=item['id']
                mask=store[rid+'_start'][a:b]
                q=store[rid+'_q'][a:b]
                require(mask[0] and mask.sum()==1 and np.array_equal(q[0],item['state'][a]),'segment anchor')
                e=np.abs(q[1:]-item['state'][a+1:b])*SCALE
                require(e.shape==(LENGTH,7) and np.isfinite(e).all(),'prediction coverage')
                require(np.allclose(e.mean(0),ref['tasks'][rid]['mae'],rtol=1e-9,atol=1e-9),'recording result mismatch')
                errors.append(e)
        mean=np.stack(errors).mean(0)
        require(np.allclose(mean.mean(0),ref['mae'],rtol=1e-9,atol=1e-9),'average mismatch')
        curves[key]=np.stack([mean[:,:6].mean(1),mean[:,6]],axis=1)
        for i in REPORT_STEPS:
            row=dict(mode=mode,method=key,files=len(errors),step=i,elapsed_ms=17*i,
                     arm_at_step_deg=mean[i-1,:6].mean(),finger_at_step_mm=mean[i-1,6],
                     arm_to_step_deg=mean[:i,:6].mean(),finger_to_step_mm=mean[:i,6].mean())
            row.update({f'J{k+1}_at_step_deg':v for k,v in enumerate(mean[i-1,:6])})
            out.append(row)
    return out,curves

def draw(curves,epoch):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, ticker
    from matplotlib.font_manager import fontManager, FontProperties
    font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
    fontManager.addfont(str(font))
    plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(13.4,8.5),dpi=145)
    fig.subplots_adjust(left=.079,right=.965,top=.765,bottom=.119,hspace=.44,wspace=.18)
    fig.text(.042,.934,'PiPER H    /    从同一起点滚动预测，偏差何时出现？',fontsize=20,weight='bold',color='#112f41')
    fig.text(.042,.884,'每条测试轨迹取同一个连续段，按文件等权计算前 1 至 300 步的累计平均绝对误差。横轴按步数、纵轴按误差取对数。',fontsize=11,color='#496478')
    spec=[('hold','保持起点','#758390','--'),('target','理想目标跟踪','#397cc0',':'),
          ('current_linear','线性电流','#8466a7','-.'),('nominal_pd','名义 PD','#00827c','-'),
          (f'neural_{epoch:06d}',f'NeuralActuator   第 {epoch:,} 轮','#ca4f19','-')]
    x=np.arange(1,LENGTH+1)
    for row,(mode,title) in enumerate(zip(CONFIG,['固定夹爪   ·   10 条','活动夹爪   ·   2 条'])):
        for k,unit in enumerate(['六轴平均  (°)','单指位置  (mm)']):
            a=axes[row,k]
            a.set_xscale('log')
            a.set_yscale('log')
            a.set_axisbelow(True);a.grid(which='major',color='#dee7ec',lw=.8)
            for key,tag,c,ls in spec:
                y=curves[mode][key][:,k].cumsum()/x
                a.plot(x,np.where(y>0,y,np.nan),label=tag,color=c,linestyle=ls,lw=2.35 if ls=='-' else 1.85)
            a.set_title(title+'     /     '+unit,loc='left',color='#173648',fontsize=12.5,pad=10)
            a.set_xticks([1,2,5,10,20,50,100,200,300],['1','2','5','10','20','50','100','200','300'])
            a.set_xlim(1,300)
            a.set_ylim(bottom=1.e-5,top=110.)
            a.yaxis.set_major_locator(ticker.FixedLocator([1e-5,1e-4,1e-3,.01,.1,1,10,100]))
            a.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,pos:f'{y:.5f}'.rstrip('0').rstrip('.')))
            a.minorticks_off();a.tick_params(length=0,pad=6,labelsize=9,colors='#4b6779')
            for spine in a.spines.values():spine.set_visible(False)
            a.set_xlabel('预测步数    /    1 步 = 17 ms',fontsize=9,color='#496478')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.034,.87),ncol=5,frameon=False,fontsize=11)
    fig.text(.042,.026,'严格为零与小于 0.00001 的部分不显示，原值见表。固定夹爪保持起点的单指误差始终为零。各点均使用同一组文件。',color='#496478',fontsize=10)
    fig.savefig(HERE/f'aligned_{epoch:06d}.png',facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('epoch',type=int)
    args=parser.parse_args()
    rows=[];curves={}
    for mode in CONFIG:
        result,curves[mode]=compare(mode,args.run,args.epoch)
        rows.extend(result)
        for s in result:
            if s['method'] in ('nominal_pd',f'neural_{args.epoch:06d}') and s['step'] in (1,5,10,30,100,300):
                print(*list(s.values())[:5],np.round(list(s.values())[5:9],6))
    with (HERE/f'aligned_{args.epoch:06d}.tsv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
    draw(curves,args.epoch)
