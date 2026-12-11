"""Add independent labels, confusion plots and synchronized B=1 CPU forward timings."""
from pathlib import Path
import csv,json,time,sys,os
import yaml,numpy as np
from motor_xi_cpu import CFG,REF,sha,ROOT
from motor_review import table

def rows(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))

def forward_times(snap,src,config,cap,cases):
    import jax
    assert jax.default_backend()=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
    sys.path.insert(0,str(src))
    import evaluate_actuator as ev
    inputs=[]
    for path in config['test_datasets'].values():
        z=ev.load_csv_data(src/path)
        inputs.append(np.stack([ev.build_features(z['goal_positions'][i],z['positions'][i],1000*z['aperture'][i],
            z['currents'][i],z['velocities'][i],z['volts'][i],z['temps'][i],z['goal_aperture'][i]) for i in range(392,401)]))
    summary=[]
    for tag in cases:
        key,v=tag.rsplit('-',1)
        ck=src/'checkpoints/omx_motor_condition.pkl' if key=='official' else snap/'weights'/cap['files'][key]['file']
        assert sha(ck)==(REF if key=='official' else cap['files'][key]['sha256'])
        model,weights,h,f,norm=ev.load_model(ck,dict(config,use_ema_params=v=='ema'))
        assert h==8 and f==36
        params=jax.device_put(weights)
        @jax.jit
        def forward(p,hist,curr):
            return model.apply(p,hist,curr,None,ts=config['data_dt'],training=False)
        elapsed=[]
        for a in inputs:
            x=a.astype('float32')
            if norm is not None:x=np.clip((x-norm[0])/norm[1],-10,10).astype('float32')
            args=(params,jax.device_put(x[:-1].reshape(1,-1)),jax.device_put(x[-1:]))
            for _ in range(30):y=jax.block_until_ready(forward(*args))
            assert all(np.isfinite(np.array(t)).all() for t in jax.tree_util.tree_leaves(y))
            for _ in range(250):
                t=time.perf_counter_ns()
                jax.block_until_ready(forward(*args))
                elapsed.append((time.perf_counter_ns()-t)/1e6)
        np.savetxt(snap/(tag+'-timing-ms.txt'),elapsed,fmt='%.6f')
        summary.append(dict(case=tag,ms_mean=np.mean(elapsed),ms_p50=np.median(elapsed),ms_p95=np.percentile(elapsed,95),
                          ms_p99=np.percentile(elapsed,99),n=len(elapsed),warmup_per_task=30,device='CPU',jax=jax.__version__))
    return summary

def analyze(snap, dest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    src=snap.parent/'upstream/NeuralActuator'
    cfg=src/'configs/motor_condition.yaml'
    assert sha(cfg)==CFG
    config=yaml.safe_load(cfg.read_text())
    cap=json.loads((snap/'capture.json').read_text())
    current=rows(snap/'verified/table-xi.tsv')
    hist=ROOT/'reports/dev2/motor-xi-20261211'
    previous=rows(hist/'table-xi.tsv')
    assert len(current)==len(previous)==7
    dest.mkdir(exist_ok=False)
    labels=snap/'frame_labels'
    labels.mkdir(exist_ok=True)
    overview=[]; deltas=[]; framechecks=[]; detail=[]
    for result,past in zip(current,previous):
        tag=result['case']
        assert tag==past['case']
        pred=[]; truth=[]; errors=[]
        for task,path in config['test_datasets'].items():
            f=snap/'eval'/tag/'motor_condition_rollouts'/(task+'_rollout.npz')
            z=np.load(f,allow_pickle=False)
            assert ('degrade' in path)==task.endswith('degrade')
            p=z['cond'][:,2].astype(float)
            y=np.full(len(p),int('degrade' in path),dtype=int)
            pred.extend(p<.5);truth.extend(y)
            assert len(p)==sum(1 for _ in (src/path).open())-2
            target=labels/(tag+'-'+task+'.tsv')
            with target.open('w') as f1:
                f1.write('index_zero\tlabel_restricted\tp_normal\tpred_restricted\n')
                for i,x in enumerate(p):f1.write(f'{i}\t{y[i]}\t{x:.17g}\t{int(x<.5)}\n')
            framechecks.append(dict(case=tag,task=task,frames=len(p),label=int(y[0]),csv_sha256=sha(src/path),
                                    scores_sha256=sha(target),rollout_sha256=sha(f)))
            joints=np.rad2deg(abs(z['sim_q'][:,:4]-z['gt_q'][:,:4]))
            grip=abs(z['sim_q'][:,4]-z['gt_q'][:,5])*1000
            force=abs(z['force_pred']-z['force_gt'])
            er=np.column_stack((joints,grip,force)).astype(float)
            errors.append(er.mean(0))
            detail.append(dict(case=tag,task=task,**dict(zip(['J1_deg','J2_deg','J3_deg','J4_deg','finger_mm','Fx_N','Fy_N','Fz_N'],er.mean(0))),
                               Force_N=er[:,5:].mean(),max_joint_deg=er[:,:4].mean(0).max()))
        cm=np.bincount(2*np.array(truth)+np.array(pred),minlength=4)
        tn,fp,fn,tp=cm
        assert list(cm)==[int(result[x]) for x in ('tn','fp','fn','tp')]
        e=np.asarray(errors)
        assert np.isclose(e[:,:4].max(),float(result['worst_deg']),atol=1e-4)
        assert np.isclose(e[:,4].max(),float(result['worst_grip_mm']),atol=1e-5)
        result.update(F1=2*tp/(2*tp+fp+fn),**{f'J{i+1}_mean_deg':m for i,m in enumerate(e.mean(0)[:4])},
                      Force_mean_N=e[:,5:].mean(),restricted200_N=e[-1,5:].mean())
        overview.append(result)
        for col in ['accuracy','precision','recall','auc_roc','tp','tn','fp','fn','worst_deg','worst_grip_mm','worst_force_N','F1']:
            old=float(past[col]) if col!='F1' else 2*int(past['tp'])/(2*int(past['tp'])+int(past['fp'])+int(past['fn']))
            deltas.append(dict(case=tag,metric=col,snapshot_104544=old,now=result[col],delta=float(result[col])-old))
    table(dest/'frames.sha256.tsv',framechecks)
    table(dest/'axis-errors.tsv',detail)
    table(dest/'vs-104544.tsv',deltas)
    perf=forward_times(snap,src,config,cap,[r['case'] for r in overview])
    table(dest/'latency.tsv',perf)
    for a,b in zip(overview,perf):a.update(b)
    table(dest/'summary.tsv',overview)
    fig,axs=plt.subplots(2,4,figsize=(12.5,6.3),layout='constrained')
    for ax,r in zip(axs.flat,overview):
        cm=np.array([int(r[k]) for k in ('tn','fp','fn','tp')]).reshape(2,2)
        ax.imshow(cm,cmap='Blues',vmin=0,vmax=3100)
        for (i,j),v in np.ndenumerate(cm):
            ax.text(j,i,f'{v:,}',color='white' if i==j else ('#ae3e22' if v else '#356080'),ha='center',va='center',fontsize=15,weight='bold')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Restricted'],yticklabels=['Normal','Restricted'])
        ax.set_title(r['case']+'   '+format(100*float(r['accuracy']),'.3f')+'%',fontsize=11,loc='left')
        ax.tick_params(labelsize=9,length=0)
    ax=axs[-1,-1];ax.axis('off')
    ax.text(0,.9,'Table XI  /  J3\n\nRows = actual\nColumns = predicted\nPositive = restricted\n\n4 trajectories per model\n5,062 frames per model',va='top',fontsize=12,color='#18354a')
    fig.savefig(dest/'confusion.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(11.5,6.4),sharex=True,layout='constrained')
    for task,title,c in zip(config['test_datasets'],['Empty','200 g','Empty restricted','200 g restricted'],['#496DA5','#537b21','#006967','#BF4A29']):
        z=np.load(snap/'eval/best_train-raw/motor_condition_rollouts'/(task+'_rollout.npz'),allow_pickle=False)
        er=[np.rad2deg(abs(z['sim_q'][:,:4]-z['gt_q'][:,:4])).mean(1),1000*abs(z['sim_q'][:,4]-z['gt_q'][:,5]),abs(z['force_gt']-z['force_pred']).mean(1)]
        for ax,y in zip(axs,er):ax.plot(y,lw=1,label=title,c=c,alpha=.85)
    for ax,s in zip(axs,['Arm  |  mean absolute error across J1 to J4 (deg)','Finger  |  absolute error (mm)','Force  |  mean absolute error across XYZ (N)']):
        ax.set_title(s,fontsize=11,loc='left');ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    axs[-1].set_xlabel('Frame within trajectory (zero-based)')
    axs[0].legend(ncol=4,fontsize=9,frameon=False,loc='upper right')
    fig.suptitle('R2-M    /    best_train raw    /    Frame errors',fontsize=15)
    fig.savefig(dest/'errors.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.5,4.8),layout='constrained')
    for task,title,c in zip(config['test_datasets'],['Empty','200 g','Empty restricted','200 g restricted'],['#496DA5','#819837','#006967','#BF4A29']):
        z=np.load(snap/'eval/best_train-raw/motor_condition_rollouts'/(task+'_rollout.npz'),allow_pickle=False)
        sc=1.-z['cond'][:,2].astype(float)
        ax.plot(sc,label=title,c=c,lw=1.25)
        bad=np.flatnonzero((sc>.5)!=('degrade' in task))
        ax.scatter(bad,sc[bad],facecolor='none',edgecolor='#852b25',s=28,zorder=4)
    ax.axhline(.5,c='#333333',ls='--',lw=.85)
    ax.set(xlabel='Frame within trajectory (zero-based)',ylabel='Restricted score (1 - normal probability)',ylim=(-.05,1.06))
    ax.set_title('J3    /    best_train raw    /    Circles mark incorrect decisions',loc='left')
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.09),frameon=False)
    ax.grid(alpha=.14)
    fig.savefig(dest/'classification.png',dpi=150);plt.close(fig)
    print('Verified',len(framechecks),'series and timings',len(perf))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    analyze(*map(Path,sys.argv[1:]))
