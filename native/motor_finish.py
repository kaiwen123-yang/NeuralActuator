"""One queue only. Use a pidfd, no periodic wakeup, restart, training or hardware path."""
from pathlib import Path
import argparse, fcntl, json, os, select, shutil, subprocess, sys, traceback
from datetime import datetime,timezone,timedelta
from motor_xi_cpu import ROOT,CFG,sha,stamp,save

UNIT='na-r2-motor-original.service'
ORDER=['motor\tstart','motor\ttrained','motor\tevaluated','R2-M\tcomplete','queue\texit=0']

def guard(cond,msg):
    if not cond:raise ValueError(msg)

def queue_status(q):
    return ['\t'.join(x.split('\t')[1:]) for x in (q/'events.tsv').read_text().splitlines()]

def receipts(job,q):
    guard((q/'order.txt').read_text().split()==['motor'],'order')
    guard(queue_status(q)==ORDER,'queue sequence')
    guard((q/'queue.exit').read_text().strip()=='0','exit')
    log=(job/'train.log').read_text(errors='replace')
    guard('Saving last model...' in log and 'Done.' in log,'no terminal model')
    src=job/'code/NeuralActuator'
    produced=job/'produced.sha256'
    hashes={}
    for line in produced.read_text().splitlines():
        h,rel=line.split(maxsplit=1)
        p=src/rel
        guard(p.resolve().is_relative_to((src/'outputs').resolve()) and rel not in hashes and
              p.suffix=='.pkl' and sha(p)==h,'bad produced hash')
        hashes[rel]=h
    guard(set(hashes)=={str(f.relative_to(src)) for f in (src/'outputs').rglob('*.pkl')},'hash coverage')
    for suffix in ('','_best_train','_best_test','_last'):
        guard('outputs/motor_condition_params'+suffix+'.pkl' in hashes,'incomplete terminal files')
    checklist=(q/'motor-hashes.txt').read_text()
    guard(all(p in checklist for p in hashes),'queue hash receipt')
    report,=job.glob('evaluated-*')
    complete=report/'complete.json'
    ck=report/'checkpoints.json'
    guard(json.loads(complete.read_text())==dict(chain='motor',count=2),'complete.json')
    entries=json.loads(ck.read_text())
    guard(len(entries)==2 and {x['variant'] for x in entries}=={'raw','ema'},'variants')
    evlog=(q/'motor-eval.log').read_text(errors='replace')
    guard('Traceback (most recent call last)' not in evlog and report.name in evlog,'motor evaluation log')
    metrics={}
    for e in entries:
        key=e['variant']
        guard(e['job']=='motor_condition' and e['selection']=='best_train' and e['tasks']==4 and e['parent'] is None
              and e['sha256']==hashes['outputs/motor_condition_params_best_train.pkl']
              and e['config_sha256']==CFG and e['result']=='motor_condition/'+key,'checkpoint identity')
        guard('motor_condition best_train '+key in evlog,'missing evaluation marker')
        folder=report/e['result']
        sel=src/'configs/motor_condition.yaml' if key=='raw' else folder/'eval_ema.yaml'
        guard(sha(sel)==e['eval_sha256'],'evaluation configuration')
        result=json.loads((folder/'motor_condition_eval.json').read_text())
        guard(result['CLASSIFICATION_J3']['n_samples']==5062,'queue frame count')
        counts=result['CLASSIFICATION_J3']
        guard(counts['tp']+counts['fn']==2113 and counts['tn']+counts['fp']==2949,'label count')
        metrics[key]={k:result['CLASSIFICATION_J3'][k] for k in ('tp','tn','fp','fn','accuracy','auc_roc')}
    return dict(training_rc_from_shell_branch=0,queue_rc=0,order=ORDER,produced_files=len(hashes),
                produced_sha256=sha(produced),evaluated=report.name,checkpoints_sha256=sha(ck),complete_sha256=sha(complete),
                motor_eval_log_sha256=sha(q/'motor-eval.log'),queue_metrics=metrics,
                early='EARLY STOPPING: Target reached!' in log,observer_ack='observer finished' in (q/'follow.log').read_text())

def bind(q):
    pid=int(subprocess.check_output(['systemctl','--user','show',UNIT,'-p','MainPID','--value']))
    guard(pid>1,'not running')
    fd=os.pidfd_open(pid)
    guard(b'native/launch_motor.sh' in Path(f'/proc/{pid}/cmdline').read_bytes(),'launcher identity')
    qpid=int((q/'queue.pid').read_text())
    guard(os.fsencode(q) in Path(f'/proc/{qpid}/cmdline').read_bytes().split(b'\0'),'queue identity')
    guard(f'PPid:\t{pid}\n' in Path(f'/proc/{qpid}/status').read_text(),'parent')
    return pid,fd

def readback(snap,status,receipt,report):
    from motor_evidence import rows
    verified=snap/'verified';evidence=snap/'evidence'
    metrics=rows(evidence/'summary.tsv')
    guard(len(metrics)==7 and metrics[0]['case']=='best_train-raw','primary')
    p=metrics[0]
    matching={}
    for variant in ('raw','ema'):
        x=next(r for r in metrics if r['case']=='best_train-'+variant)
        matching[variant]=all(int(x[k])==receipt['queue_metrics'][variant][k] for k in ['tp','tn','fp','fn'])
    receipt['cpu_vs_queue_confusion_match']=matching
    report.mkdir()
    for folder in [verified,evidence,snap/'state']:
        for path in folder.iterdir():
            if path.is_file() and path.suffix in ('.png','.tsv','.json'):
                shutil.copyfile(path,report/path.name)
    save(report/'receipts.json',receipt)
    end='原程序早停' if receipt['early'] else '达到 100000 轮上限'
    judge=lambda x:'达到' if x=='True' else '未达到'
    verified_ok=all(matching.values()) and status['missing_train']==status['nonfinite_train']==0 and not any(status['alerts'].values())
    e='运行、产物和独立计分核验完成' if verified_ok else '差异待人工复查'
    body=f"""# R2-M 终点复核 · {stamp()}

{snap.name}，{status['train_events']} 条训练事件，最后零基 {status['last_step']}。受限为正类。四条原测试轨迹共 5,062 帧，测试参与选模。主比较为 best_train raw。

| 判定 | 结论 |
|---|---|
| A 论文 XI 四项分类 | {judge(p['meets_XI'])}，准确率 {float(p['accuracy']):.5%} |
| B 每任务四轴和单指 | {judge(p['position_ok'])}，最大 {float(p['worst_deg']):.5f}°、{float(p['worst_grip_mm']):.5f} mm |
| C Force | {judge(p['force_ok'])}，受限 200 g 为 {float(p['restricted200_N']):.5f} N |
| D 原训练终点 | {end}，训练脚本和队列均正常返回 |
| E R2-M 链 | {e}。主模型完整早停条件 {judge(p['stop_if_applied'])}。全项目未冻结 |

训练脚本 0 由原串行 shell 的成功分支和 trained 事件确认。队列码读取 queue.exit。完整回执、两条原队列与 CPU 结果的计数比对见 [receipts.json](receipts.json)。末轮取 motor_condition_params.pkl 和日志目录 last_params.pkl 双源匹配，周期 _last.pkl 单独保留。下表计时为 CPU 单样本同步前向，单位 ms。判定来自四任务全程 MAE 和训练器原门槛，不能倒推训练时使用了 EMA。

| 模型 | Accuracy | Precision | Recall | F1 | AUC | TP/TN/FP/FN | 最差轴 ° | 单指 mm | 受限力 N | 均时 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
"""
    for r in metrics:
        body+='| '+r['case']+' | '+' | '.join(format(float(r[k]),'.5%') for k in ('accuracy','precision','recall','F1'))+f" | {float(r['auc_roc']):.9f} | "+'/'.join(r[k] for k in ('tp','tn','fp','fn'))+' | '+' | '.join(format(float(r[k]),'.5f') for k in ('worst_deg','worst_grip_mm','restricted200_N','ms_mean'))+' |\n'
    body+='\n[论文与官方差值](deltas.tsv) · [上午快照](vs-104544.tsv) · [完整指标](summary.tsv) · [逐轴误差](axis-errors.tsv) · [分类](classification.png) · [混淆矩阵](confusion.png) · [误差](errors.png) · [训练](training.png)\n'
    (report/'README.md').write_text(body)
    return end,e

def finish(root,q,job,work):
    from motor_review import collect
    from motor_capture import capture
    from motor_evidence import analyze
    from motor_xi_check import check
    receipt=receipts(job,q)
    snap=capture(root,final=True)
    (work/'snapshot-name').write_text(snap.name+'\n')
    status=collect(root,snap/'state')
    if receipt['early']:
        guard(status['latest_complete_test']['step']==status['last_step'] and status['latest_complete_test']['all_pass'],'early stop evidence')
    else:
        guard(status['last_step']==99999,'budget')
    with (snap/'assess.log').open('x') as f:
        rc=subprocess.run([sys.executable,'-B',ROOT/'native/motor_xi_cpu.py',snap],stdout=f,stderr=subprocess.STDOUT).returncode
    (snap/'assess.exit').write_text(str(rc)+'\n')
    guard(rc==0,'independent CPU evaluation')
    check(snap,snap/'verified')
    analyze(snap,snap/'evidence')
    guard(receipts(job,q)['produced_sha256']==receipt['produced_sha256'],'weights changed')
    out=ROOT/'reports/dev2'/('motor-xi-final-'+snap.name)
    end,decision=readback(snap,status,receipt,out)
    daily(root,f"R2-M {end}，{status['train_events']} 条事件。{decision}。原队列只运行 motor，后续七组只用 CPU。未安排新链或实机。[独立终点复核](../reports/dev2/{out.name}/)")
    save(work/'finished.json',dict(at=stamp(),report=out.name,decision=decision))

def daily(root,body):
    day=datetime.now(timezone(timedelta(hours=8)))
    f=ROOT/'daily'/(day.strftime('%Y-%m-%d')+'.md')
    guard(not f.is_symlink(),'daily path')
    with (root/'native-notes.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with f.open('a') as stream:
            if stream.tell()==0:stream.write(f'# {day:%Y-%m-%d} · NeuralActuator\n')
            stream.write(f'\n## {day:%H:%M} · R2-M 退出核查\n\n{body}\n')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['probe','wait','review'])
    args=ap.parse_args()
    base=Path(os.environ['NA_RUNS_DIR'])
    root=Path((base/'records/current-r1').read_text().strip())
    guard(root==base/'NA-R1-7u9ih7fM','root')
    q=root/'motor-queue-B7k07Rw1'
    job=root/'NA-R2-motor-tqxGtdns'
    guard((q/'order.txt').read_text().split()==['motor'] and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
          os.environ.get('JAX_PLATFORMS')=='cpu','environment')
    work=root/'review'/'xi-exit-B7k07Rw1'
    if args.mode=='probe':
        pid,fd=bind(q)
        print('queue',queue_status(q),'launcher',pid,'pidfd',fd,'CPU only')
        os.close(fd)
        return
    work.mkdir(exist_ok=True)
    lock=(work/'once.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard(not (work/'finished.json').exists(),'already reviewed')
    if args.mode=='wait':
        pid,fd=bind(q)
        save(work/'listening.json',dict(started=stamp(),pid=pid,observer=os.getpid(),mode='pidfd'))
        print('Waiting for original launcher',pid,flush=True)
        select.select([fd],[],[])
        os.close(fd)
    else:
        guard((q/'queue.exit').is_file(),'not finished')
    try:
        finish(root,q,job,work)
    except Exception as error:
        name='review-failure-'+str(os.getpid())
        (work/(name+'.txt')).write_text(traceback.format_exc())
        diag=dict(at=stamp(),events=queue_status(q),problem=type(error).__name__,restarted=False)
        for label,f in [('train',job/'train.log'),('queue_eval',q/'motor-eval.log'),('observer',q/'follow.log')]:
            if f.exists():
                txt=f.read_text(errors='replace')
                diag[label]=[k for k in ('Traceback','RESOURCE_EXHAUSTED','out of memory','FATAL ERROR','NaN loss','No space left','CUDA_ERROR') if k.lower() in txt.lower()]
        save(work/(name+'.json'),diag)
        daily(root,'原训练或评估回执有异常。已留存退出事件与日志诊断，未重启、未覆盖，需人工复核 '+name+'。')
        raise

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    main()
