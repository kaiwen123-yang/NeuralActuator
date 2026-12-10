"""Test only synthetic, disposable data. Never run training or real evaluations."""
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
from unittest.mock import patch
import json, sys
from inventory import save,tab,KIT
from final_tables import report,read
import remaining as rem
from remaining import JOBS,MAIN,EXTRA,finished,stages
from journal import check_tree
from metrics import COUNTS

def test():
    with TemporaryDirectory() as temp:
        root=Path(temp);q=root/'queue';q.mkdir()
        events=q/'events.tsv'
        good=''.join(f'date\t{k}\t{v}\n' for k in JOBS for v in ['start','trained','evaluated'])+'date\tR2\tcomplete\ndate\tqueue\texit=0\n'
        for bad in ['date\tweight\tstart\n',good.replace('exit=0','exit=1'),good.replace('date\tsensor\ttrained\n',''),good.replace('free\tstart','free\ttrain_failure=1'),good.replace('weight\tevaluated','sensor\tevaluated')]:
            events.write_text(bad);assert not finished(q)
            try:stages(q)
            except RuntimeError as e:assert 'incomplete' in str(e)
            else:raise AssertionError('Invalid original queue was accepted')
        events.write_text(good);assert finished(q)
        try:rem.verified_roots(root)
        except (ValueError,FileNotFoundError):pass
        else:raise AssertionError('Missing model receipts accepted')
        assert rem.ROUTE==('R3-R','R4') and not hasattr(rem,'train_one')
        calls=[]
        def run(cmd,**kwargs):
            assert cmd[-1].endswith('gpu_check.py')
            calls.append('probe')
        def evaluate(src,group,ck,variant,local,pub):
            assert ck.name==EXTRA[group] and variant=='raw'
            calls.append(group)
            return dict(weight_all=9,pick_place=5,so101_extended=10)[group]
        with patch.object(rem,'audit_inputs'),patch.object(rem,'verified_roots',return_value={}),patch.object(rem.subprocess,'run',run),patch.object(rem,'evaluate',evaluate),patch.object(rem,'issue',lambda q,tag,*a:calls.append(tag)),patch('final_tables.report',lambda *a:calls.append('report')):
            stages(q)
        assert calls==['probe','weight_all','pick_place','so101_extended','R3-R','report','R4'],calls
        assert (root/'after-r2/complete').read_text().strip()=='R4'
        print('PASS: guarded queue; missing receipts refused; mocked success ->',calls)
        fake=root/'fixture';fake.mkdir()
        save(fake/'R1_summary.json',{'synthetic_test':True})
        published=KIT/'reports/phase1/r1'
        rows=read(published/'tasks.tsv')
        lists=defaultdict(list);roots={};extra=fake/'release'
        for group,(chain,job,variant) in MAIN.items():
            roots[chain]=fake/chain
            raw=fake/chain/job/variant;raw.mkdir(parents=True)
            lists[chain].append(dict(job=job,variant=variant,tasks=COUNTS[group],sha256='fixture_only',selection='best_train' if group=='motor_condition' else 'best_test'))
            mock=[]
            for r in rows:
                if r['group']==group:mock.append({k:(v if k in ('group','task','window','source','n') or v=='NA' else 777.125) for k,v in r.items()})
            tab(raw/'tasks.tsv',mock)
            if group=='weight_all':tab(raw/'payload.tsv',[{'tagged':1,'tagged_z_mae_N':777.125} for _ in range(7)])
            if group=='motor_condition':save(raw/'motor_condition_eval.json',{'CLASSIFICATION_J3':dict(accuracy=.25,precision=.25,recall=.25,auc_roc=.25)})
        for group,filename in EXTRA.items():
            sub=extra/group;sub.mkdir(parents=True)
            n=dict(weight_all=9,pick_place=5,so101_extended=10)[group]
            tab(sub/'tasks.tsv',[dict(window='full',task=str(i),xyz_N=333.0) for i in range(n)])
            save(sub/'model.json',dict(tasks=n,checkpoint=filename,variant='raw',sha256='synthetic'))
        for name,entries in lists.items():save(roots[name]/'checkpoints.json',entries)
        out=fake/'dry-run';report(fake,roots,extra,out)
        assert len(read(out/'paper.tsv'))==571
        assert all(float(r['R2'])==777.125 and 'independent' not in r for r in read(out/'all_cells.tsv'))
        assert len(check_tree(out))==6
        assert 'R3-I' not in (out/'README.md').read_text()
        one=roots['weight']/'weight_all_ft2/ema/tasks.tsv'
        one.write_text('\n'.join(one.read_text().splitlines()[:-1])+'\n')
        try:report(fake,roots,extra,fake/'must_fail')
        except AssertionError:pass
        else:raise AssertionError('Missing window accepted')
        print('PASS: R4 needs no independent tree, 571 reference cells, missing window rejected; fixtures discarded.')
if __name__=='__main__':test()
