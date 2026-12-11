"""Compare completed stages without using comparisons to select a model."""
from common import *
def compare():
    rows=[]
    for code,(job,_,_) in JOBS.items():
        group=job.split('_ft')[0]
        if group not in ('weight_all','franka_lift_hold','so101_extended','no_load_no_gripper','force_sensor'):continue
        subset={'weight_all':'loaded','force_sensor':'contact'}.get(group,'all')
        for v in ['raw','ema']:
            d=PUBLIC/'r2'/code/v
            if not (d/'result.json').is_file():continue
            assert read(d/'result.json')['evaluation_exit_code']==0
            for r in tsv(d/'means.tsv'):
                if r['subset']!=subset:continue
                rows.append(dict(code=code,job=job,variant=v,**r))
    if not rows:return
    tab(PUBLIC/'comparison.tsv',rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    use=[r for r in rows if r['window']=='full']
    fig,axes=plt.subplots(1,2,figsize=(12,max(3,len(use)*.32)),layout='constrained')
    for ax,k,title in zip(axes,['arm_deg','xyz_N'],['Arm MAE (deg)','Force MAE (N)']):
        pts=[r for r in use if r.get(k,'NA')!='NA']
        ax.barh([r['code']+'   '+r['variant'] for r in pts],[float(r[k]) for r in pts],
            color=['#006d77' if r['variant']=='ema' else '#4267a8' for r in pts],height=.7)
        ax.set_title(title,loc='left')
        ax.spines[['top','right']].set_visible(False)
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.2)
    fig.suptitle('Full rollouts by training stage   /   compare within each task group only')
    fig.savefig(PUBLIC/'overview.part.png',dpi=130)
    (PUBLIC/'overview.part.png').replace(PUBLIC/'overview.png')
    plt.close(fig)
if __name__=='__main__':compare()
