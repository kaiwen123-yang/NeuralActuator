"""Finite dependent stages of the same local experiment. Never start before the complete R2 queue exits."""
from pathlib import Path
import fcntl, os,sys,json,subprocess,shutil,tempfile,time,traceback,hashlib,re
import yaml
from inventory import KIT,REV,git,save,tab,split,blob
from metrics import analyze,aggregate,COUNTS,digest,weights
from eval_chain import JOBS,specs
from journal import watch,issue,daily_on_output,extract
from test_control import main as test_control

# Frozen mappings. A published checkpoint never initializes a control.
MAIN={'weight_all':('weight','weight_all_ft2','ema'),'force_sensor':('sensor','force_sensor','raw'),
      'no_load_no_gripper':('weight','no_load_no_gripper_ft','raw'),
      'no_load_with_gripper':('free','no_load_with_gripper','raw'),
      'motor_condition':('motor','motor_condition','raw'),'so101_weight':('so101','so101_weight','raw'),
      'franka_lift_hold':('franka','franka_lift_hold_ft2','raw')}
EXTRA={'weight_all':'omx_weight_all.pkl','pick_place':'omx_pick_place.pkl','so101_extended':'so101_weight_extended.pkl'}
CORE=('weight','sensor','free','motor','so101','franka')
def env():
    clean={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD')}
    clean.update(PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',
                 CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
    return clean
def finished(q):
    rows=[line.split('\t')[1:] for line in (q/'events.tsv').read_text().splitlines()]
    return rows[-2:]==[['R2','complete'],['queue','exit=0']] and [r[0] for r in rows if r[1]=='evaluated']==list(JOBS)
def audit_control(run,control):
    orig=run/'upstream/NeuralActuator'
    assert git(orig,'rev-parse','HEAD')==REV and not git(orig,'diff','HEAD','--name-only','--','.')
    assert set(MAIN)==set(COUNTS)
    from control import transform,control_split
    manifest={p:h for h,p in [s.split('  ') for s in (KIT/'csv_git_blobs.txt').read_text().splitlines()]}
    for sub in ('training','scoring'):
        d=control/sub
        assert not (d/'outputs').exists(), 'Use a new clean control tree.'
        for n in ('models','robot','robot_so101','robot_franka','scripts'):
            assert (d/n).resolve()==(orig/n).resolve()
        for f in [*orig.glob('train_actuator*.py'),*orig.glob('evaluate_actuator*.py')]:
            if f.name.startswith('train') and sub=='scoring':continue
            assert (d/f.name).read_text()==transform(f.name,f.read_text())
        for f in sorted((orig/'configs').glob('*.yaml')):
            cfg,test=control_split(f,orig,manifest)
            if sub=='scoring':
                cfg.update(test_datasets=test)
                for key in ('datasets','val_datasets','train_eval_datasets'):cfg.pop(key,None)
            assert yaml.safe_load((d/'configs'/f.name).read_text())==cfg
        for f in (d/'data').rglob('*.csv'):
            assert blob(f.read_bytes())==manifest[str(f.relative_to(d))]
    for group,(chain,job,variant) in MAIN.items():
        assert job in JOBS[chain] and specs(control/'scoring',job)[0]==group
        assert len(split(control/'scoring',yaml.safe_load((control/'scoring/configs'/f'{group}.yaml').read_text()))[2])==COUNTS[group]
    for group in EXTRA:specs(orig,group)
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        test_control(control,Path(tmp))
        weights(run,Path(tmp))
    print('Control, original source, held-out mappings and eleven official weight identities verified.',flush=True)
def evaluate(src,group,ck,variant,local,pub):
    """Use the official CLI. Caller selects a frozen checkpoint and confines NPZ to local."""
    local.mkdir(parents=True,exist_ok=False);pub.mkdir(parents=True,exist_ok=False)
    _,_,_,script,cfg=specs(src,group)
    if variant=='ema':
        doc=yaml.safe_load(cfg.read_text())
        assert not doc.get('use_ema_params',False)
        use=local/'ema.yaml'
        use.write_text(cfg.read_text().rstrip()+'\nuse_ema_params: true\n')
        assert yaml.safe_load(use.read_text())==dict(doc,use_ema_params=True)
    else:use=cfg
    result=local/f'{group}_eval.json'
    cmd=[sys.executable,script,'--model_path',str(ck),'--config',str(use),'--output',str(result),
         '--dump_rollout',str(local/f'{group}_rollouts')]
    with (local/'eval.log').open('w') as stream:
        subprocess.run(cmd,cwd=src,env=env(),stdout=stream,stderr=subprocess.STDOUT,check=True)
    if variant=='ema':assert 'Using EMA parameters' in (local/'eval.log').read_text()
    rows,gates,loads,changes,ids=analyze(src,local,group,use,expected=COUNTS.get(group))
    for name,data in [('tasks',rows),('means',aggregate(rows)),('gate',gates),('payload',loads),('transitions',changes),('artifacts',ids)]:
        if data:tab(pub/(name+'.tsv'),data)
    shutil.copyfile(result,pub/result.name)
    save(pub/'model.json',dict(checkpoint=ck.name,sha256=digest(ck),variant=variant,config=digest(use),tasks=len(ids)))
    return len(ids)
def train_one(base,chain,job,train,output,record):
    conf=train/'configs'/f'{job}.yaml'
    cfg=yaml.safe_load(conf.read_text())
    parent=cfg.get('resume_from')
    if parent:assert digest(train/parent)==record[parent]
    script=train/'scripts'/f'train_{job}.sh'
    log=base/(job+'.log')
    with log.open('x') as logstream:
        p=subprocess.Popen(['bash',str(script),'0'],cwd=train,env=env(),stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1)
        for line in p.stdout:
            logstream.write(line);logstream.flush()
            for epoch,value in extract(line):daily_on_output(base,'R3-I',chain,job,epoch,value)
        if p.wait():raise RuntimeError(f'Control training failure: {job}')
    ck=train/'outputs'/f'{job}_params_best_test.pkl'
    assert ck.is_file() and ck.stat().st_size>0
    record[str(ck.relative_to(train))]=digest(ck)
    save(base/'validation_selected.json',record)
    from progress import events
    from figures import plot_set,export,BLUE,ORANGE
    folder,=(train/'outputs'/('logs_'+job)).glob('run_*')
    data=events(folder)
    val=data.dropna(subset=['Loss/Val_Total'])
    assert not val.empty and data['Loss/Train_Total'].map(lambda z:0<=z<float('inf')).all()
    data=data.rename(columns={s:s.replace('Test/','SelectionValidation/').replace('Condition/Test_','Condition/SelectionValidation_') for s in data})
    dest=output/job
    dest.mkdir(parents=True,exist_ok=False)
    slim=data.iloc[::max(1,(len(data)+2499)//2500)]
    slim.drop(columns='time').to_csv(dest/'scalars.tsv',sep='\t',index=False,na_rep='NA')
    fig,axes=plot_set(2,1,'R3-I  ·  独立训练与验证',f'{job}     /     只用验证集选择检查点，未用测试集调参。',h=5.35,share=True)
    for a,frame,key,col,title in [(axes[0,0],data,'Loss/Train_Total',BLUE,'训练总损失'),(axes[1,0],val,'Loss/Val_Total',ORANGE,'验证总损失')]:
        a.plot(frame.step,frame[key],color=col,lw=.9);a.set_ylabel(title)
    axes[1,0].set_xlabel('轮次')
    export(fig,dest,'loss')
    save(dest/'stage.json',dict(job=job,seed=cfg.get('seed',0),recorded_steps=len(data),last_step=int(data.step.iloc[-1]),
        min_val_loss=float(val['Loss/Val_Total'].min()),wall_seconds=float(data.time.iloc[-1]-data.time.iloc[0]),
        parent=parent,parent_sha256=record.get(parent),source_config=digest(conf),selection='validation rollout',weights=digest(ck)))
def stages(q,control):
    if not finished(q):raise RuntimeError('Original R2 work is incomplete. No dependent evaluation or training.')
    run=q.parent;src=run/'upstream/NeuralActuator'
    roots={}
    for chain in JOBS:
        ck,=run.glob('NA-R2-'+chain+'-*/evaluated-*/complete.json')
        assert json.loads(ck.read_text())['chain']==chain
        roots[chain]=ck.parent
    audit_control(run,control)
    base=run/'after-r2'
    base.mkdir(exist_ok=False)
    subprocess.run([sys.executable,'-B',str(KIT/'gpu_check.py')],env=env(),check=True)
    print('R3-R: additional author checkpoints',flush=True)
    for group,filename in EXTRA.items():
        evaluate(src,group,run/'extra_weights'/filename,'raw',base/'extra'/group,base/'extra-public'/group)
    issue(q,'R3-R','R3-R 为三个另有完整公开配置的补充权重复算。已检查原始载荷、抓放子集和十任务 SO-101 的轨迹与误差。SO-101 残差检查点的专用系数未确认，未混用直接预测配置。',base/'extra-public')
    print('R3-I: independent train and validation only',flush=True)
    train=control/'training';test=control/'scoring'
    (train/'outputs').mkdir(exist_ok=False)
    record={}
    for chain in CORE:
        output=base/'independent-training'/chain
        for job in JOBS[chain]:
            print('Validation-only training',chain,job,flush=True)
            gpu=base/f'{job}-gpu.csv'
            with gpu.open('x') as stream:
                mon=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu',
                                      '--format=csv,nounits','-l','2'],stdout=stream)
                try:train_one(base,chain,job,train,output,record)
                finally:mon.terminate();mon.wait()
            from progress import device,devstats
            save(output/job/'gpu.json',devstats(device(gpu)))
        issue(q,'R3-I-'+chain,f'R3-I 独立训练的 {chain} 链完成，按验证滚动选择权重。模型、配置摘要和损失曲线已保存。所有主链冻结后再读最终测试。',output)
    assert len(record)==sum(len(JOBS[c]) for c in CORE)
    assert all(digest(train/k)==h for k,h in record.items())
    n=0
    for group,(chain,job,variant) in MAIN.items():
        ck=train/'outputs'/f'{job}_params_best_test.pkl'
        n+=evaluate(test,group,ck,variant,base/'holdout'/group,base/'holdout-public'/group)
    assert n==46
    issue(q,'R3-I-test','R3-I 的六条训练链已全部冻结。仅用验证滚动选取模型，七组 46 条独立计分任务已通过数据与指标检查。与公开划分的原版训练分栏比较。',base/'holdout-public')
    from final_tables import report
    report(run,roots,base/'holdout-public',base/'r4')
    issue(q,'R4','R4 为第一阶段逐表核对。原版训练和修正对照均已逐组计分。详见本次报告中的数值、开源缺项和迁移判断。实验在离线阶段结束。',base/'r4')
    (base/'complete').write_text('R4\n')
def main():
    q=Path(sys.argv[1]).resolve();controls=Path(sys.argv[2]).resolve()
    if sys.argv[3]=='check':
        audit_control(q.parent,controls)
        print('R2 gate:',finished(q));return
    pid=int(sys.argv[3])
    watch(q,pid)
    if not finished(q):
        print('Queue exited without a complete R2 receipt. No dependent jobs.');return
    with (q.parent/'.single-gpu-lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:stages(q,controls)
        except Exception:
            traceback.print_exc()
            issue(q,'offline-halt','第一阶段原版队列之后的处理未通过检查。已保留本机失败现场，不继续依赖该结果的步骤，不生成完成结论。')
            raise
if __name__=='__main__':main()
