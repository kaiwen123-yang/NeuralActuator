"""Read source snapshots, historical score receipts, raw bytes, timestamp spans and videos."""
import argparse, ast, collections, csv, hashlib, json, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from release_eval import ROOT, REV, git, blob, digest, tab, save
from inventory import REL
from metrics import COUNTS, WEIGHTS
from parameter_tracks import tree_signature, flatten
import pickle

def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def evidence(src, run, dev, out, work):
    r1=ROOT/'reports/phase1/r1'
    records=run.parent/'records'
    raw=src/'outputs'
    manifests={}
    for r in rows(r1/'artifacts.tsv'):
        t,g=r['task'],r['group']
        p=raw/(g+'_rollouts')/(t+'_rollout.npz')
        official=g+'_eval.json'
        assert digest(p)==r['rollout_sha256']
        assert digest(raw/official)==digest(r1/'official'/official)==r['json_sha256']
        assert int(r['n'])==read(raw/official)[t]['n_steps']
        manifests[g,t]=r
    assert collections.Counter(k[0] for k in manifests)==COUNTS
    assert len(manifests)==46 and sum(int(r['n']) for r in manifests.values())==38544
    assert (run/'verified-before-training/tasks.tsv').read_bytes()==(r1/'tasks.tsv').read_bytes()
    measured=run.parent/'measured-21-20261210-2203'
    f21=rows(ROOT/'reports/phase1/supplement_20261210/tables/artifacts.tsv')
    for r in f21:
        key=r['task']
        a=manifests['force_sensor' if key.startswith('force_') else 'weight_all',key]
        assert a['rollout_sha256']==r['rollout_sha256'] and digest(src/a['source'])==r['csv_sha256']
        assert digest(measured/(key+'.npz'))==r['force_only_sha256']
        assert digest(measured/(key+'.log'))==r['inference_log_sha256']
    assert len(f21)==21 and sum(int(r['n']) for r in f21)==15037
    summary={}
    for key,f in read(r1/'runtime.json')['log_sha256'].items():
        path=next((p/key for p in (run,records) if (p/key).is_file()),None)
        summary[key]=(f==digest(path)) if path else None
    save(out/'prior.json',dict(r1=len(manifests),steps=38544,windows=len(rows(r1/'tasks.tsv')),
         r1_d=len(f21),measured_steps=15037,artifacts_and_csv_match=True,log_hashes=summary,
         previous_1737=digest(run.parent/'NA-S1-20261210-2203/forensics/protected-after.json')))
    result=[]
    for tag,base in [('main',ROOT/'reports/phase1'),('dev2',dev/'reports/dev2')]:
        for p in sorted(base.rglob('*')):
            if not p.is_file(): continue
            count=None
            if p.suffix=='.png':
                with Image.open(p) as im:
                    count='x'.join(map(str,im.size))
                    im.verify()
            elif p.suffix=='.mp4':
                cam=p.stem=='omx_camera'
                info=read(p.parent/('camera_playback.json' if cam else 'playback.json'))
                if not cam:info=info[p.stem]
                assert digest(p)==info['sha256']
                cap=cv2.VideoCapture(str(p))
                exp=int((info['stream'] if cam else info)['nb_read_frames'])
                count=0
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    if count==exp//2:
                        assert frame.std()>1
                        cv2.imwrite(str(work/(tag+'_'+p.stem+'.jpg')),frame)
                    count+=1
                cap.release()
                assert count==exp,(p,count,exp)
            elif p.suffix=='.json':
                o=read(p)
                count=len(o) if isinstance(o,(dict,list)) else None
            elif p.suffix in ('.tsv','.csv'):
                count=len(p.read_text().splitlines())-1
            elif p.suffix in ('.md','.txt'):
                count=len(p.read_text().splitlines())
            result.append(dict(origin=tag,path=str(p.relative_to(base)),sha256=digest(p),units=count))
    tab(out/'reports.tsv',result)
    checks=[]
    for tag,base,ref in [('main',ROOT,'origin/main'),('dev2',dev,'origin/codex/dev2-native-20261210')]:
        for line in git(ROOT,'ls-tree','-r',ref,'--','offline','daily','native').splitlines():
            meta,name=line.split('\t')
            p=base/name
            b=p.read_bytes()
            assert blob(b)==meta.split()[-1]
            functions=''
            if name.endswith('.py'):
                functions=' '.join(n.name for n in ast.walk(ast.parse(b)) if isinstance(n,ast.FunctionDef))
            checks.append(dict(ref=tag,path=name,git_blob=blob(b),sha256=digest(p),lines=len(b.splitlines()),functions=functions))
    tab(out/'source_review.tsv',checks)


def dataset(src,rec,out):
    manifest={p:h for h,p in map(str.split,(ROOT/'csv_git_blobs.txt').read_text().splitlines())}
    assert len(manifest)==485 and git(src,'rev-parse','HEAD')==REV
    rel=read(rec/'release-tree.json')
    assert rel['sha']==REL and not rel['truncated']
    relh={q['path'][15:]:q['sha'] for q in rel['tree'] if q['path'].startswith('NeuralActuator/')}
    data=[]
    for path,h in sorted(manifest.items()):
        f=src/path
        assert relh[path]==blob(f.read_bytes())==h
        ds=pd.read_csv(f)
        ds.columns=ds.columns.str.strip()
        times=ds.timestamp.to_numpy()
        assert np.isfinite(times).all() and (np.diff(times)>0).all()
        task=path.split('/')[1]
        category='/'.join(path.split('/')[1:-2])
        if task=='franka':category+='/'+f.stem.split('_')[0]+'g'
        data.append(dict(path=path,group=task,task=category,split=f.parts[-2],frames=len(ds),
                         span=float(times[-1]-times[0]),mean_dt=float(np.diff(times).mean()),
                         git_blob=h,sha256=digest(f)))
    tab(out/'csv.tsv',data)
    d=pd.DataFrame(data)
    df=d.drop_duplicates('sha256')
    dup=d[d.duplicated('sha256',keep=False)].sort_values('sha256')
    tab(out/'duplicates.tsv',dup.to_dict('records'))
    # Hash actual columns for the two nominal J3 task families, even if export metadata changed.
    comparisons=[]
    for task,other in [('pick_place_empty','force_unlabeled'),('pick_place_object_200g','weight')]:
        for a in d[d.task==('motor_condition/'+task)].itertuples():
            p=src/a.path
            otherpath=a.path.replace('motor_condition',other)
            q=src/otherpath
            d1,d2=pd.read_csv(p),pd.read_csv(q)
            d1.columns=d1.columns.str.strip()
            d2.columns=d2.columns.str.strip()
            common=list(d1.columns.intersection(d2.columns))
            diff=[c for c in common if not np.array_equal(d1[c],d2[c],equal_nan=True)]
            comparisons.append(dict(motor=a.path,original=otherpath,identical_bytes=digest(q)==a.sha256,
                common_columns=len(common),differing_columns=','.join(diff),motor_extra=','.join(set(d1)-set(common)),
                original_extra=','.join(set(d2)-set(common)),identical_common=not diff))
    tab(out/'nominal.tsv',comparisons)
    calc=lambda x:dict(paths=len(x),unique=int(x.sha256.nunique()),frames=int(x.frames.sum()),span_s=float(x.span.sum()))
    stats={k:calc(g) for k,g in d.groupby('group')}
    omx=d[~d.group.isin(['franka','so101'])]
    six=d[(d.group=='so101')&d.task.str.endswith(('300g','400g','500g'))]
    sources={n:read(rec/(n+'.json'))['sha'] for n in ('datasets-hf','models-hf','release-tree')}
    sources.update(training=REV,v2_html_sha256=digest(rec/'arxiv-v2.html'))
    assets=read(rec/'nad-assets.json')['siblings']
    nominal=d[(d.group=='motor_condition')&~d.task.str.endswith('_degrade')]
    save(out/'dataset.json',dict(sources=sources,groups=stats,total=calc(d),distinct=calc(df),omx=calc(omx),
        omx_distinct=calc(omx.drop_duplicates('sha256')),omx_no_nominal=calc(omx.drop(index=nominal.index)),
        nominal_identical_common=sum(a['identical_common'] for a in comparisons),
        six_task_so101=calc(six),HF_suffix=dict(collections.Counter(Path(a['rfilename']).suffix for a in assets))))
    # Table 16 and 17 in printed order. Never assign the two unmatched empty paths to 100 g.
    free=['force_unlabeled/'+s for s in ('circular_cw','circular_ccw',*[f'joint_sweep_motor1{i}' for i in range(1,6)],'backward_forward','pick_place_empty','go_up_and_stay_still')]
    w=['weight/go_up_and_stay_still_with_object_'+str(i)+'g' for i in (100,200,300,400)]
    w+=['weight/pick_place_object_'+str(i)+'g' for i in (100,200,300,400,500)]
    fs=[f'force_sensor/force_{a}_{b}{c}' for a in 'xyz' for b in ('plus','minus') for c in ('','_ref')]
    motor=['motor_condition/pick_place_'+a+b for a in ('object_200g','empty') for b in ('_degrade','')]
    so=['so101/'+a+'/'+b for a in ('go_up_and_stay_still','pick_and_place') for b in ('empty','200g','300g','400g','500g')]
    tables=(rec/'tables.txt').read_text()
    comparison=[]
    for i,names in [(16,free+w+fs+motor),(17,so)]:
        section=tables.split(f'A0.T{i} ')[1].split(f'A0.T{i+1} ')[0]
        values=[r.split('|')[-2:] for r in section.splitlines() if '|' in r and r.split('|')[-2].isdigit()]
        assert len(values)==len(names)
        for task,(frames,dur) in zip(names,values):
            a=d[d.task==task]
            match=bool(len(a))
            comparison.append(dict(table=i,task=task,ref_frames=int(frames),ref_s=float(dur),
                 paths=len(a),frames=int(a.frames.sum()) if match else None,span_s=float(a.span.sum()) if match else None,
                 delta_frames=int(a.frames.sum())-int(frames) if match else None,
                 delta_s=float(a.span.sum())-float(dur) if match else None))
    tab(out/'appendix_A.tsv',comparison)


def main(run,dev,work,out):
    src=run/'upstream/NeuralActuator'
    out.mkdir(parents=True,exist_ok=True)
    work.mkdir(exist_ok=True,parents=True)
    dataset(src,run.parent/'records',out)
    evidence(src,run,dev,out,work)
    print('Verified previous rollouts, source objects, raw files, and videos.')


if __name__=='__main__':
    main(*(Path(x).resolve() for x in sys.argv[1:]))
