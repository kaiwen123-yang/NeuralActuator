"""Continue this one native run after the verified eight-chain queue. No direct Git push."""
from pathlib import Path
import fcntl, os, sys, json, shutil, re, subprocess, traceback, datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'offline'))
import journal, remaining, final_tables, progress
from inventory import git
from metrics import digest
BASE=Path(os.environ['NA_RUNS_DIR']).resolve()
R=Path((BASE/'records/current-r1').read_text().strip()).resolve()
REPORT=ROOT/'reports/dev2'
assert R.parent==BASE and (R/'verified/complete').exists()
assert git(ROOT,'branch','--show-current')=='codex/dev2-native-20261210'
assert git(ROOT,'remote','get-url','--push','origin')=='https://github.com/kaiwen123-yang/NeuralActuator.git'
def current():
    for k in ('tasks.tsv','paper_cells.tsv','weights.tsv','official/motor_condition_eval.json'):
        assert digest(REPORT/'r1'/k)==digest(R/'verified/r1'/k),k
    # The generic R4 builder resolves two fixed relative names. Bind them to this run only.
    d=R/'native-r4-input'
    (d/'reports').mkdir(exist_ok=True,parents=True)
    link=d/'reports/phase1'
    if not link.exists():link.symlink_to(REPORT,target_is_directory=True)
    assert link.resolve()==REPORT
    final_tables.KIT=d
def receipt(base,tag,body,folder=None):
    receipts=base/'receipts';receipts.mkdir(exist_ok=True)
    assert journal.SAFE.fullmatch(tag) and '..' not in tag
    assert not re.search(r'/home/|/mnt/|GPU-[a-f0-9]{8}-|gh[pousr]_[a-zA-Z0-9]{20}|password=|Authorization:',body,re.I)
    today=datetime.datetime.now(journal.CN)
    daily=ROOT/'daily'/(today.date().isoformat()+'.md')
    assert not daily.is_symlink() and daily.resolve().parent==ROOT/'daily'
    marker='<!-- dev2-'+tag+' -->'
    try:
        with (R/'native-notes.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            text=daily.read_text() if daily.exists() else f'# {today:%Y-%m-%d} · NeuralActuator 离线实验\n'
            if marker in text:return
            if folder:
                files=journal.check_tree(folder)
                dst=REPORT/'results'/tag
                assert dst.resolve().is_relative_to(REPORT) and not dst.is_symlink()
                for rel in files:
                    out=dst/rel
                    assert not out.is_symlink() and out.resolve().is_relative_to(REPORT)
                    out.parent.mkdir(exist_ok=True,parents=True)
                    if out.exists():assert digest(out)==digest(folder/rel)
                    else:shutil.copyfile(folder/rel,out)
                body+=f'\n\n[本次指标与证据](../reports/dev2/results/{tag}/)'
            with daily.open('a') as f:
                if daily.stat().st_size==0:f.write(text)
                f.write(f'\n{marker}\n## {today:%H:%M} · 第二平台 {tag}\n\n{body}\n')
            (receipts/(tag+'.local')).write_text(body+'\n')
    except Exception:
        (receipts/(tag+'.failed')).write_text(traceback.format_exc())
        traceback.print_exc()
def scope_plot():
    original=progress.export
    def render(fig,dest,name):
        if name=='resources':fig.axes[0].set_ylim(0,6)
        original(fig,dest,name)
    progress.export=render
def main():
    current()
    journal.issue=receipt
    remaining.issue=receipt
    scope_plot()
    q,=R.glob('queue-*')
    if sys.argv[1:]==['--test']:
        import test_stages
        test_stages.KIT=final_tables.KIT
        test_stages.test()
        remaining.audit_inputs(R)
        print('Original report inputs verified. R2 finished:',remaining.finished(q))
        return
    assert not sys.argv[1:]
    pid=int((R/'native-queue.pid').read_text())
    with (R/'native-follow.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if remaining.ROUTE!=('R3-R','R4') or hasattr(remaining,'train_one'):raise RuntimeError('Unexpected stage plan')
        assert not (R/'after-r2').exists() and (q/'order.txt').read_text().splitlines()==list(remaining.JOBS)
        modules=[Path(__file__),Path(remaining.__file__),Path(final_tables.__file__)]
        print(json.dumps(dict(route=list(remaining.ROUTE),queue=q.name,queue_pid=pid,follower_pid=os.getpid(),
             source={str(p.resolve().relative_to(ROOT)):digest(p) for p in modules},training_entry=False)),flush=True)
        journal.watch(q,pid)
        if not remaining.finished(q):
            print('R2 did not return complete. No dependent work.');return
        with (R/'.single-gpu-lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            current()
            try:remaining.stages(q)
            except Exception:
                receipt(q,'offline-halt','R3 或 R4 未通过检查，已保留失败现场。暂停后续处理，尚无最终结论。')
                raise
if __name__=='__main__':main()
