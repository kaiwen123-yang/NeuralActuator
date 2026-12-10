"""Exercise completion gates and the R4 join with disposable, explicitly synthetic values only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
from inventory import save,tab,KIT
from final_tables import report,read
from remaining import JOBS,MAIN,finished,stages
from journal import check_tree
from metrics import COUNTS
import json,sys
def test():
    with TemporaryDirectory() as temp:
        root=Path(temp);q=root/'queue';q.mkdir()
        events=q/'events.tsv'
        events.write_text('date\tweight\tstart\n')
        assert not finished(q)
        try:stages(q,root)
        except RuntimeError as e:assert 'incomplete' in str(e)
        else:raise AssertionError('Incomplete original run was accepted')
        eventlog=''.join(f'date\t{k}\tevaluated\n' for k in JOBS)
        events.write_text(eventlog+'date\tR2\tcomplete\ndate\tqueue\texit=1\n')
        assert not finished(q)
        events.write_text(eventlog+'date\tR2\tcomplete\ndate\tqueue\texit=0\n')
        assert finished(q)
        # Test only the reporting join. All synthetic files remain in this temporary directory.
        fake=root/'fixture';fake.mkdir()
        save(fake/'R1_summary.json',{'synthetic_test':True})
        published=KIT/'reports/phase1/r1'
        rows=read(published/'tasks.tsv')
        lists=defaultdict(list);roots={};ind=fake/'separate'
        for group,(chain,job,variant) in MAIN.items():
            roots[chain]=fake/chain
            raw=fake/chain/job/variant
            ctrl=ind/group
            lists[chain].append(dict(job=job,variant=variant,tasks=COUNTS[group],sha256='fixture_original',selection='test fixture'))
            for folder,value in [(raw,777.125),(ctrl,888.25)]:
                folder.mkdir(parents=True)
                mock=[]
                for r in rows:
                    if r['group']!=group:continue
                    mock.append({k:(v if k in ('group','task','window','source','n') or v=='NA' else value) for k,v in r.items()})
                tab(folder/'tasks.tsv',mock)
                if group=='weight_all':
                    tab(folder/'payload.tsv',[{'tagged':1,'tagged_z_mae_N':value} for _ in range(7)])
                if group=='motor_condition':
                    save(folder/'motor_condition_eval.json',{'CLASSIFICATION_J3':dict(accuracy=.25,precision=.25,recall=.25,auc_roc=.25)})
            save(ctrl/'model.json',dict(variant=variant,tasks=COUNTS[group],sha256='fixture_control'))
        for name,v in lists.items():save(roots[name]/'checkpoints.json',v)
        out=fake/'dry-run'
        report(fake,roots,ind,out)
        assert len(read(out/'paper.tsv'))==571
        assert all(float(r['R2'])==777.125 and float(r['independent'])==888.25 for r in read(out/'all_cells.tsv'))
        assert len(check_tree(out))==5
        one=ind/'weight_all/tasks.tsv'
        one.write_text('\n'.join(one.read_text().splitlines()[:-1])+'\n')
        try:report(fake,roots,ind,fake/'should-not-complete')
        except AssertionError:pass
        else:raise AssertionError('missing window accepted')
    print('PASS: R2 order/exit guard, synthetic report isolation and missing-window rejection. No experiments or publication.')
if __name__=='__main__':test()
