"""Read Git objects from a separately fetched complete author history. No checkout changes."""
from pathlib import Path
import os,subprocess as sp,hashlib,json,csv,re,sys
root=Path(__file__).resolve().parents[1]
path=Path(sys.argv[1]).resolve()
out=root/'reports/server96/parallel/author-20261216'
sub='NeuralActuator/'
pin='3926da3d8631fbe7d7f42ac6f6d116608a001d03'
tip='541a93aac4368e73883e86a51f31a7add6bde059'
def git(*args):
    return sp.check_output(['git','-C',str(path),*args],env=dict(os.environ,GIT_NO_LAZY_FETCH='1'))
def tree(rev):
    data=git('ls-tree','-r',rev,'--',sub).decode().strip().splitlines()
    return {s.split('\t',1)[1][len(sub):]:s.split()[2] for s in data}
def save(name,rows):
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def group(n):
    for g,r in [('config',r'configs/[^/]+\.yaml'),('recipe',r'scripts/train_[^/]+\.sh'),
       ('trainer',r'train_actuator_diffsim(_franka|_so101)?\.py'),('evaluator',r'evaluate_actuator(_franka|_so101)?\.py'),
       ('model',r'models/[^/]+\.py'),('dependencies',r'requirements\.txt')]:
        if re.fullmatch(r,n):return g
    return None
assert git('rev-parse','--is-shallow-repository').strip()==b'false'
assert not sp.call(['git','-C',str(path),'merge-base','--is-ancestor',pin,tip])
log=git('log',tip,'--reverse','--format=%H%x09%as','--',sub).decode().splitlines()
pinned=tree(pin);latest=tree(tip)
tracked={n:h for n,h in pinned.items() if group(n)}
assert [sum(group(n)==key for n in tracked) for key in ['config','recipe','trainer','evaluator']]==[16,16,3,3]
changes=[];state={};revs=[];config_paths=set()
for line in log:
    rev,day=line.split('\t')
    current=tree(rev)
    config_paths.update(n for n in current if n.endswith(('.yaml','.yml')))
    delta={n for n in tracked if state.get(n)!=current.get(n)}
    revs.append(dict(commit=rev,author_date=day,tracked_changed=len(delta),tracked_present=len(tracked.keys()&current.keys()),
        tracked_equal_to_pin=sum(current.get(n)==h for n,h in tracked.items())))
    for n in sorted(delta):
        changes.append(dict(commit=rev,author_date=day,path=n,kind=group(n),before=state.get(n,'missing'),after=current.get(n,'missing')))
    state=current
matrix=[]
for n,h in sorted(tracked.items()):
    data=git('cat-file','blob',h)
    diff=[r for r in changes if r['path']==n]
    matrix.append(dict(kind=group(n),path=n,first=diff[0]['commit'],last_change=diff[-1]['commit'],changes_after_add=len(diff)-1,
        sha256=hashlib.sha256(data).hexdigest(),pin_blob=h,tip_blob=latest.get(n,'missing'),unchanged_to_tip=latest.get(n)==h))
assert all(r['unchanged_to_tip'] for r in matrix)
assert not any(r['changes_after_add'] for r in matrix if r['kind'] in {'config','recipe'})
assert all(r['tracked_changed']==0 for r in revs if r['commit'] not in {x['commit'] for x in revs[:[s['commit'] for s in revs].index(pin)+1]})
save('upstream-commits.tsv',revs);save('upstream-files.tsv',matrix);save('upstream-changes.tsv',changes)
summary=dict(pinned=pin,compared_tip=tip,commits_in_path=len(revs),tag=git('rev-parse','neuralactuator-weights-v1.0^{}').decode().strip(),
          tracked=len(tracked),configs_seen=sorted(config_paths),scope='All commits on this tip touching NeuralActuator; file identity on named original MJX path.')
(out/'upstream.json').write_bytes((json.dumps(summary,indent=2)+'\n').encode())
print(len(revs),len(matrix),len(config_paths),[(r['path'],r['changes_after_add']) for r in matrix if r['changes_after_add']])
