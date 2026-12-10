"""R0. Inspect the entire pinned offline source, XML, split and release manifests."""
from pathlib import Path
import ast, csv, hashlib, json, re, subprocess, sys, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import yaml

KIT = Path(__file__).resolve().parents[1]
REV = '3926da3d8631fbe7d7f42ac6f6d116608a001d03'
REL = '541a93aac4368e73883e86a51f31a7add6bde059'

def save(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')

def tab(path, rows):
    keys = dict.fromkeys(k for r in rows for k in r)
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(keys),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows({k:('NA' if row.get(k) in (None,'') else row[k]) for k in keys} for row in rows)

def split(src,cfg):
    if 'task_dirs' in cfg:
        paths=[src/d for d in cfg['task_dirs']]
        sets=[[f.relative_to(src).as_posix() for p in paths for f in sorted((p/d).glob('*.csv'))] for d in ('train','validation','test')]
        assert len(sets[2])==len(paths)
        return sets[0], sets[1], {'_'.join(p.parts[-2:]):f for p,f in zip(paths,sets[2])}
    return cfg.get('datasets',[]),cfg.get('val_datasets',[]),cfg['test_datasets']

def git(src,*args):
    return subprocess.check_output(['git','-C',str(src),*args], text=True).strip()

def blob(b):
    return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()

def main(run,out):
    src=run/'upstream/NeuralActuator'
    rec=run.parent/'records'
    out.mkdir(parents=True,exist_ok=True)
    assert git(src,'rev-parse','HEAD')==REV
    tree=json.loads((rec/'release-tree.json').read_text())
    assert not tree['truncated'] and tree['sha']==REL
    release={x['path'][15:]:x['sha'] for x in tree['tree'] if x['type']=='blob' and x['path'].startswith('NeuralActuator/')}
    manifest={p:h for h,p in [line.split('  ') for line in (KIT/'csv_git_blobs.txt').read_text().splitlines()]}
    assert len(manifest)==485 and {str(f.relative_to(src)) for f in (src/'data').rglob('*.csv')}==set(manifest)
    files=[]; functions=[]; cfgs=[]; datasets=[]; groups=defaultdict(list)
    for line in git(src,'ls-tree','-r','HEAD','.').splitlines():
        meta,name=line.split('\t',1)
        if not (name.startswith(('scripts/','configs/','robot','models/','data/')) or ('/' not in name and name.endswith(('.py','requirements.txt')))):
            continue
        p=src/name
        b=p.read_bytes()
        h=blob(b)
        assert h==meta.split()[-1],name
        row=dict(path=name,git_blob=h,bytes=len(b),release_identical=int(h==release.get(name)))
        files.append(row)
        if p.suffix=='.py':
            tree_py=ast.parse(b,filename=name)
            compile(tree_py,name,'exec')
            row['lines']=len(b.splitlines())
            row['nodes']=sum(1 for _ in ast.walk(tree_py))
            for n in ast.walk(tree_py):
                if isinstance(n,(ast.FunctionDef,ast.ClassDef)):
                    calls=sorted(set(ast.unparse(c.func)[:80] for c in ast.walk(n) if isinstance(c,ast.Call) and isinstance(c.func,(ast.Name,ast.Attribute))))
                    functions.append(dict(path=name,name=n.name,first=n.lineno,last=n.end_lineno,
                                          calls=', '.join(calls),ast_sha256=hashlib.sha256(ast.dump(n).encode()).hexdigest()))
        elif p.suffix=='.xml':
            root=ET.fromstring(b)
            row["nodes"]=sum(1 for _ in root.iter())
            row['joints']=','.join(x.get('name','') for x in root.findall('.//worldbody//joint'))
            row['actuators']=','.join(x.tag for x in root.findall('.//actuator/*'))
        elif p.suffix=='.sh':
            subprocess.run(['bash','-n',str(p)],check=True)
            row['lines']=len(b.splitlines())
        elif p.suffix=='.yaml':
            cfg=yaml.safe_load(b)
            train,val,test=split(src,cfg)
            sets=[{manifest[x] for x in z} for z in (train,val,test.values())]
            par=cfg.get('resume_from','')
            if par:
                parent=Path(par).name.split('_params')[0]
                assert (src/'configs'/f'{parent}.yaml').exists()
            cfgs.append(dict(job=p.stem,parent=par,train=len(train),val=len(val),test=len(test),
                             train_val_shared=len(sets[0]&sets[1]),train_test_shared=len(sets[0]&sets[2]),
                             val_test_shared=len(sets[1]&sets[2]),seed=cfg.get('seed',0),
                             **{k:cfg.get(k) for k in ('epochs','batch_size','lr','feature_dim','history_length','rollout_steps',
                             'curriculum_epochs','curriculum_steps','data_dt','sim_step_size','mjcf_path','mask_invalid_force',
                             'pos_loss_weight','force_loss_weight','gate_loss_weight','condition_loss_weight','ema_decay',
                             'eval_ema_params','val_interval','eval_interval','target_mae_threshold','target_force_threshold',
                             'target_gripper_threshold','target_condition_threshold')},sha256=hashlib.sha256(b).hexdigest()))
        elif p.suffix=='.csv':
            assert manifest[name]==h==release[name]
            with p.open(newline='') as f:
                rd=csv.reader(f)
                cols=[s.strip() for s in next(rd)]
                ti=cols.index('timestamp')
                iz=cols.index('force_z') if 'force_z' in cols else None
                times=[]; tags=0; unknown=0; malformed=0
                for a in rd:
                    if not a:continue
                    malformed+=len(a)!=len(cols)
                    times.append(float(a[ti]))
                    z=float(a[iz]) if iz is not None else -999
                    tags+=z not in (-999,0)
                    unknown+=z==-999
            group='/'.join(p.relative_to(src).parts[1:-2])
            if group.startswith('franka'): group+='/'+p.name.split('_')[0]+'g'
            info=dict(task=group,split=p.parent.name,file=p.name,rows=len(times),duration_s=round(times[-1]-times[0],7),
                      nonincreasing_t=sum(y<=x for x,y in zip(times,times[1:])),n_columns=len(cols),
                      bad_width=malformed,missing_z=unknown,nonzero_z=tags,git_blob=h)
            datasets.append(info);groups[group].append(info)
    tab(out/'source.tsv',files)
    tab(out/'symbols.tsv',functions)
    tab(out/'training.tsv',cfgs)
    tab(out/'csv.tsv',datasets)
    summary=[]
    for x,v in sorted(groups.items()):
        summary.append(dict(task=x,files=len(v),**{s:sum(r['split']==s for r in v) for s in ('train','validation','test')},
                        frames=sum(r['rows'] for r in v),duration_s=round(sum(r['duration_s'] for r in v),4),
                        missing_z=sum(r['missing_z'] for r in v),nonzero_z=sum(r['nonzero_z'] for r in v)))
    tab(out/'tasks.tsv',summary)
    report=dict(original=REV,release=REL,files=len(files),changed=[f['path'] for f in files if not f['release_identical']],
                parsed_python=sum('lines' in f and 'nodes' in f for f in files),functions_classes=len(functions),
                config_count=len(cfgs),csv_count=len(datasets),distinct_blobs=len(set(manifest.values())),
                groups=len(summary),by_subset={})
    for part in sorted({t['task'].split('/')[0] for t in summary}):
        vv=[t for t in summary if t['task'].split('/')[0]==part]
        report['by_subset'][part]={k:round(sum(t[k] for t in vv),5) for k in ('files','frames','duration_s','train','validation','test')}
    save(out/'inventory.json',report)
    print(json.dumps(report,indent=2))
    for name in ('payload_windows.csv','direction_pairs.csv'):
        assert (run/'raw_audit'/name).read_bytes()==(KIT/'audit'/name).read_bytes()
    save(out/'raw_audit.json',json.loads((run/'raw_audit/summary.json').read_text()))

if __name__=='__main__':
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
