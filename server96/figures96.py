"""Draw only arrays measured during these runs. Videos are silent time-series replays."""
from common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import imageio_ffmpeg as ff
C=['#006d77','#df6e37','#4267a8','#99844c','#7e5798','#68826a','#984c56']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
  'axes.edgecolor':'#bcc9ce','axes.labelcolor':'#263842','axes.titleweight':'bold',
  'axes.titlelocation':'left','axes.prop_cycle':plt.cycler(color=C),'figure.facecolor':'white',
  'lines.linewidth':1.25,'legend.frameon':False,'axes.grid':True,'grid.alpha':.18})
def save(fig,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.part.png')
    fig.savefig(tmp,dpi=140,bbox_inches='tight',facecolor='white')
    tmp.replace(dest)
    plt.close(fig)
def training(out,rows,tests,item):
    fig,ax=plt.subplots(2,2,figsize=(12.5,6.5),layout='constrained')
    fig.suptitle(item['job']+'   /   R2'+ '    •    epoch '+str(rows[-1]['epoch']),fontsize=15,fontweight='bold')
    for a,title,series,points in [
      (ax[0,0],'Total loss',['Loss/Train_Total','Loss/Val_Total'],rows),
      (ax[0,1],'Arm MAE on the test trajectories (deg)',['Test/J'+str(i)+'_deg' for i in range(1,8)],tests),
      (ax[1,0],'Force MAE (N)',['Metric/Train_MAE_Force','Metric/Val_MAE_Force','Test/Force_N'],rows),
      (ax[1,1],'Gate accuracy',['Metric/Train_Gate_Acc','Metric/Val_Gate_Acc'],rows)]:
        a.set_title(title)
        for i,k in enumerate(series):
            xy=[(r['epoch'],r[k]) for r in points if k in r]
            if not xy:continue
            x,y=zip(*xy)
            a.plot(x,y,label=k.split('/')[-1],color=C[i],alpha=.85,marker='.' if len(x)<50 else None,lw=.8 if len(x)>3000 else 1.25)
            if k=='Loss/Train_Total' and min(y)>0:a.set_yscale('log')
        if not a.lines:a.text(.5,.5,'No recorded values',ha='center',transform=a.transAxes,color='#687d88')
        else:
            a.legend(ncols=3,fontsize=8)
            for v in item['settings'].get('curriculum_epochs',[]):
                if v<=rows[-1]['epoch']:a.axvline(v,color='#879394',ls='--',lw=1)
        a.set_xlabel('Epoch (zero based)');a.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig,out/'training.png')

def plot(raw,out,job,label,video=False):
    group=job.split('_ft')[0]
    files=sorted((raw/(group+'_rollouts')).glob('*_rollout.npz'))
    assert files
    dim=7 if group.startswith('franka') else 5 if group.startswith('so101') else 4
    for path in files:
        name=path.name.removesuffix('_rollout.npz')
        with np.load(path,allow_pickle=False) as z:
            y,p,q,t,g=[z[k] for k in ['force_gt','force_pred','gt_q','sim_q','gate']]
        fig,axes=plt.subplots(4,2,figsize=(13,8),layout='constrained')
        fig.suptitle(f'{job}    /    {label}    /    {name}',fontsize=14,fontweight='bold')
        for i,a in enumerate(axes[:3,0]):
            a.plot(y[:,i],label='Reference',color=C[0])
            a.plot(p[:,i],label='MJX rollout',color=C[1])
            a.set_title('F'+'xyz'[i]+' (N)')
        axes[0,0].legend(ncols=2)
        axes[3,0].plot(np.linalg.norm(y,axis=1)>.01,label='Force label')
        axes[3,0].plot(g,label='Gate')
        axes[3,0].set_title('Gate probability and force label')
        axes[3,0].legend(ncols=2,fontsize=8)
        for i,a in enumerate(axes[:,1]):
            a.plot(np.rad2deg(q[:,i]),color=C[0])
            a.plot(np.rad2deg(t[:,i]),color=C[1])
            a.set_title(f'J{i+1} angle (deg)')
        for a in axes[-1]:a.set_xlabel('Rollout step')
        if video and name in ('pick_place_500g','force_x_plus'):
            fig.set_size_inches(12.8,8)
            fig.set_dpi(100)
            fig.canvas.draw()
            w,h=fig.canvas.get_width_height()
            target=out/(name+'.mp4')
            writer=ff.write_frames(str(target.with_suffix('.part.mp4')),(w,h),fps=24,codec='libx264',
                pix_fmt_in='rgb24',pix_fmt_out='yuv420p',quality=7,macro_block_size=2,ffmpeg_log_level='error')
            writer.send(None)
            lines=[a.axvline(0,color='#222f3f',lw=.9) for a in axes.flat]
            for n in np.linspace(0,len(g)-1,120):
                for l in lines:l.set_xdata([n,n])
                fig.canvas.draw()
                writer.send(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy().tobytes())
            writer.close()
            assert ff.count_frames_and_secs(str(target.with_suffix('.part.mp4')))[0]==120
            target.with_suffix('.part.mp4').replace(target)
            for l in lines:l.remove()
        save(fig,out/'curves'/(name+'.png'))
        if dim>4:
            fig,a=plt.subplots(dim-4,1,figsize=(9,2.3*(dim-4)),squeeze=False,layout='constrained')
            for i,axis in enumerate(a[:,0],4):
                axis.plot(np.rad2deg(q[:,i]),label='Reference')
                axis.plot(np.rad2deg(t[:,i]),label='MJX rollout')
                axis.set_title(f'{name}    /    J{i+1} (deg)');axis.legend(ncols=2)
            save(fig,out/'curves'/(name+'_other.png'))
if __name__=='__main__':plot(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4],len(sys.argv)>5)
