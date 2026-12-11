"""Byte checks before unpickling or running upstream code. No normalization or re-splitting."""
from common import *
import yaml
import xml.etree.ElementTree as ET

def audit(out):
    source_ok()
    out.mkdir(parents=True,exist_ok=True)
    reference=KIT/'reports/dev2/r0'
    files=tsv(reference/'source.tsv')
    assert len(files)==643
    objects={}
    for entry in files:
        p=entry['path']
        data=(SRC/p).read_bytes()
        assert len(data)==int(entry['bytes']) and blob(data)==entry['git_blob'],p
        objects[p]=hashlib.sha256(data).hexdigest()
        if p.endswith('.xml'): ET.fromstring(data)
        if p.endswith('.py'): compile(data,p,'exec')
        if p.endswith('.sh'): sp.run(['bash','-n',str(SRC/p)],check=True)
    csvs={p:h for h,p in (l.split() for l in (KIT/'csv_git_blobs.txt').read_text().splitlines())}
    assert len(csvs)==485 and len(set(csvs.values()))==474
    assert {str(p.relative_to(SRC)) for p in (SRC/'data').rglob('*.csv')}==set(csvs)
    bypath={e['path']:e['git_blob'] for e in files}
    assert all(bypath[p]==h for p,h in csvs.items())
    tab(out/'files.tsv',[dict(path=p,sha256=h,git_blob=bypath[p]) for p,h in objects.items()])
    weights={p:h for h,p in (l.split() for l in (KIT/'weights.sha256').read_text().splitlines())}
    published=tsv(KIT/'reports/dev2/r1/weights.tsv')
    for r in published:
        p=ROOT/'assets'/r['file']
        assert p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256']==weights[p.name]
    assert len(weights)==len(published)==11 and set(weights)=={p.name for p in (ROOT/'assets').glob('*.pkl')}
    tab(out/'weights.tsv',published)
    ref={r['job']:r for r in tsv(reference/'training.tsv')}
    lookup={v[0]:k for k,v in JOBS.items()}
    assert set(ref)==set(lookup)|{'motor_condition'}=={p.stem for p in (SRC/'configs').glob('*.yaml')}
    jobs={}; members=[]
    for job,r in ref.items():
        p=SRC/'configs'/(job+'.yaml')
        assert sha(p)==r['sha256']
        cfg=yaml.safe_load(p.read_text())
        code=lookup.get(job,'external-M')
        parent=PARENTS.get(code)
        expect='outputs/'+JOBS[parent][0]+'_params_best_test.pkl' if parent else None
        assert cfg.get('resume_from')==expect and (expect or 'NA')==r['parent']
        assert cfg['mjcf_path'] in objects
        tr,va,te=split(SRC,cfg)
        assert (len(tr),len(va),len(te))==tuple(int(r[k]) for k in ('train','val','test'))
        data=[]
        for role,paths in [('train',tr),('validation',va),('test',te),('train_eval',cfg.get('train_eval_datasets',{}))]:
            pairs=paths.items() if isinstance(paths,dict) else enumerate(paths)
            for name,path in pairs:
                assert path in csvs,path
                data.append([role,name,path,objects[path]])
                members.append(dict(code=code,job=job,split=role,key=name,path=path,sha256=objects[path]))
        script='scripts/train_'+job+'.sh'
        assert script in objects and ('configs/'+job+'.yaml') in (SRC/script).read_text()
        assert int(r['seed'])==cfg.get('seed',0)
        module='train_actuator_diffsim'+('_franka' if job.startswith('franka') else '_so101' if job.startswith('so101') else '')+'.py'
        assert module in (SRC/script).read_text()
        jobs[code]=dict(job=job,platform='D54' if code!='external-M' else 'dev2',upstream_commit=REV,
            config_sha256=sha(p),dataset_sha256=hashobj(data),parent=parent,seed=cfg.get('seed',0),
            train=len(tr),val=len(va),test=len(te),source_sha256=objects[module],script_sha256=objects[script],
            dynamics_sha256=objects[cfg['mjcf_path']],selection_rule='best_test' if code!='external-M' else 'external',
            settings={k:v for k,v in cfg.items() if k not in ('datasets','val_datasets','test_datasets','train_eval_datasets','task_dirs')})
    tab(out/'splits.tsv',members)
    write(out/'jobs.json',jobs)
    summary=dict(at=now(),base=BASE,upstream_commit=REV,source_files=len(files),csv_paths=len(csvs),
        unique_csv=len(set(csvs.values())),weights=len(weights),yaml=len(jobs),server_jobs=len(JOBS),
        csv_sha256=hashobj(sorted((p,objects[p]) for p in csvs)),source_sha256=hashobj(sorted(objects.items())))
    write(out/'verified.json',summary)
    print(summary)
    return jobs

if __name__=='__main__':audit(Path(sys.argv[1]) if sys.argv[1:] else PUBLIC/'r0')
