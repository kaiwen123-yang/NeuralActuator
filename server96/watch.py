"""Independent TensorBoard and Beijing-day observer. It never launches training."""
from common import *
from history import snapshot
import time,traceback
from collections import Counter
def refresh(draw=False):
    cfg=read(PUBLIC/'r0/jobs.json')
    rows=[]
    for code,(job,title,table) in JOBS.items():
        out=PUBLIC/'r2'/code
        m=read(out/'manifest.json') if (out/'manifest.json').exists() else {}
        state=m.get('status','pending')
        info=m.get('training_summary') or {}
        if m.get('run_id'):
            run=ROOT/'runs'/m['run_id']
            if state=='training' or not (out/'progress.json').exists() or (m.get('training_verified') and not (out/'training.png').exists()):
                try:snapshot(run,out,cfg[code],draw or state!='training')
                except Exception:
                    with (run/'observer-errors.log').open('a') as f:traceback.print_exc(file=f)
            if (out/'progress.json').exists():info=read(out/'progress.json')
            if (run/'peak.json').exists():write(out/'sampled_peaks.json',read(run/'peak.json'))
        rows.append(dict(code=code,job=job,title=title,table=table,status=state,run_id=m.get('run_id'),
           epoch=info.get('epoch'),events=info.get('events'),window=info.get('current_window'),last_test=info.get('last_test_epoch'),
           started=m.get('training_started'),finished=m.get('finished'),training_exit=m.get('training_exit_code'),
           evaluation_exit=m.get('evaluation_exit_code'),checkpoint_sha256=m.get('checkpoint_sha256'),metrics=m.get('metrics_file')))
    tab(PUBLIC/'status.tsv',rows)
    if draw and any(r['status']=='complete' for r in rows):
        try:
            from compare96 import compare
            compare()
        except Exception:traceback.print_exc()
    stamp=now()
    ledger=ROOT/'daily'/(stamp[:10]+'-server96-tracking.md')
    ledger.parent.mkdir(exist_ok=True)
    status=Counter(r['status'] for r in rows)
    done=[r for r in rows if (r.get('finished') or '').startswith(stamp[:10]) and r['status']=='complete']
    notes=[f'# {stamp[:10]}　D54 训练日档','',f'北京时间 {stamp[11:19]}。当天完整通过 {len(done)} 项，累计通过 {status["complete"]}/15。仅计正常结束且原始权重和两种参数评估均核验通过的配置。R2-M 在第二平台，未在本机验收。','',
        '|编号|含义|训练配置|状态|最新零基轮次|更新事件数|窗口|末次测试|训练退出|评估退出|',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    labels=dict(pending='待执行',preparing='准备',training='训练中',evaluating='评估中',complete='通过',failed='失败',
                evaluation_incomplete='评估未通过',blocked_parent='父权重缺失',blocked_diagnostic='预检未通过')
    fmt=lambda v:'—' if v is None else str(v)
    for r in rows:
        notes.append('|'+ '|'.join([r['code'],r['title'],r['job'],labels[r['status']]]+[fmt(r[k]) for k in
             ['epoch','events','window','last_test','training_exit','evaluation_exit']])+'|')
    concurrent=[r['code'] for r in rows if r['status']=='training']
    if len(concurrent)>1:
        notes+=['','并行执行中的配置为 '+'、'.join(concurrent)+'。每个进程使用原始 batch 和独立优化器。整卡显存和 GPU 利用率包含同卡进程，不能按训练进程重复累加。']
    notes+=['','## 当天状态变化','']
    if (STATE/'events.jsonl').exists():
        for l in (STATE/'events.jsonl').read_text().splitlines():
            if not l:continue
            e=json.loads(l)
            if e['at'].startswith(stamp[:10]):
                notes.append(f"- {e['at'][11:19]}　{e['code']} {labels[e['status']]}，运行目录 {fmt(e['run_id'])}。")
    notes+=['','## 已有证据与待办','']
    for r in rows:
        if r['status']=='pending':continue
        code=r['code']
        base=PUBLIC/'r2'/code
        m=read(base/'manifest.json')
        notes.append(f"- [{code} 清单](../reports/server96/r2/{code}/manifest.json)记录原配置、数据、父权重与执行状态。")
        if (base/'progress.json').is_file():
            z=read(base/'progress.json')
            notes.append(f"  最近训练损失 {z['train_loss']:.7g}，验证损失 {fmt(z['validation_loss'])}，完成 {z['test_count']} 次测试。各窗口首条训练事件为 {z['first_logged_epoch_per_window']}。")
        if r.get('metrics'):
            notes.append(f"  [逐任务结果](../{r['metrics']})。选模为 {m['selection_rule']}，主报告使用 {m['parameter_variant']}。")
        if r['status'] in ('failed','evaluation_incomplete','blocked_diagnostic','blocked_parent'):
            notes.append(f"  失败类型或所缺依赖为 {m.get('failure_type') or m.get('reason') or m.get('failed_variants')}。显存不足信号为 {fmt(m.get('resource_exhausted'))}，NaN 终止信号为 {fmt(m.get('nan_abort'))}。完整原始错误仅保留在服务器，未自动降低配置或从失败快照重训。")
    active=[r['code'] for r in rows if r['status'] in ('training','evaluating','preparing')]
    nxt=next((r['code'] for r in rows if r['status']=='pending'),None)
    notes+=['',('下一候选为 '+nxt+'，启动前复核任务依赖与原文件摘要。' if nxt else '候选均已处理，按各项状态检查待补证据。'),
       '原版测试参与选模和早停，后续实机与跨机验收尚待单独核实。']
    tmp=ledger.with_suffix('.tmp')
    tmp.write_text('\n'.join(notes)+'\n');tmp.replace(ledger)
    print(stamp,dict(status),active)
def observe_events(end_file='queue.exit'):
    """Subscribe to state changes and concurrent console writers using inotify."""
    from signals96 import Changes,CLOSE,MODIFY,MOVED
    import re
    changes=Changes()
    state_id=changes.add(STATE,CLOSE|MOVED)
    watches={}; seen={}; published={}
    def update(force=False,wd=None):
        if force:
            for p in (STATE/'jobs').glob('*.json'):
                m=read(p)
                if m['status']=='training':
                    folder=ROOT/'runs'/m['run_id']
                    if folder not in watches.values():
                        watches[changes.add(folder,MODIFY|CLOSE)]=folder
        end=(STATE/end_file).exists()
        today=now()[:10]
        current=watches.get(wd)
        counter=0
        if current and (current/'console.log').exists():
            with (current/'console.log').open('rb') as f:
                f.seek(max(0,current.joinpath('console.log').stat().st_size-24576))
                hits=re.findall(rb'\|\s*(\d+)/\d+\s*\[',f.read())
                if hits:counter=int(hits[-1])
        key=(today,max(0,counter-1)//100,sum(counter>=i for i in (1,10,20,1901,1999,2000,2001,2010,4999,5000,5001,5010,6001,12001)))
        if not force and seen.get(wd)==key:return
        seen[wd]=key
        refresh(draw=True)
        pub=(today,max(0,counter-1)//1000,sum(counter>=b for b in (10,101,1901,2001,5001,6001,12001)))
        if force or published.get(wd)!=pub:
            write(STATE/'report-ready.json',dict(at=now(),counter=counter,end=end,
                  event='queue_exit' if end else 'state_change' if force else 'training_progress'))
            published[wd]=pub
    update(True)
    if (STATE/end_file).exists():return
    write(STATE/('observer-ready.json' if end_file=='queue.exit' else 'observer-310-ready.json'),dict(pid=os.getpid(),at=now(),watching=[d.name for d in watches.values()]))
    while True:
        for wd,mask,name in changes.take():
            force=wd==state_id and name in ('events.jsonl',end_file)
            if not force and not (wd in watches and name=='console.log'):continue
            try:update(force,wd)
            except Exception:traceback.print_exc()
            if force and name==end_file:return
if __name__=='__main__':
    if '--once' in sys.argv:refresh(True)
    elif '--joined' in sys.argv:observe_events('backfill310.finished')
    else:observe_events()
