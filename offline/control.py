"""Prepare a separate, version-guarded control. No training, no test scoring, no baseline edits."""
from pathlib import Path
import hashlib,difflib,re,shutil,sys,json,ast,subprocess
import yaml
from inventory import REV,KIT,git,blob,save,split,tab

def transform(name,src):
    def region(a,b,repl):
        nonlocal src
        i=src.index(a);j=src.index(b,i)
        src=src[:i]+repl+src[j:]
    if name.startswith('train_'):
        src,n=re.subn(r'((?:val_)?(?:gt_force_jax|force_valid_jax|gt_force_arr))\[idx\+1:idx\+1\+([a-z_]+)\]',
                      r'\1[idx:idx+\2]',src)
        assert n==(1 if 'franka' in name else 4),(name,n)
    if name=='train_actuator_diffsim.py':
        x='            val_cond_gt = np.ones((len(val_data_values), 5), dtype=np.float32)'
        assert src.count(x)==1
        src=src.replace(x,x+'''
            if condition_loss_weight > 0:
                assert len(val_boundaries) == len(val_csv_paths)
                for path, (lo, hi) in zip(val_csv_paths, val_boundaries):
                    if "degrade" in path.lower():
                        val_cond_gt[lo:hi, 2] = 0.0''')
    if name=='train_actuator_diffsim_franka.py':
        region('    # NOTE: the model is command-conditioned.', '    feature_cols = (',
               '    # Independent offline control uses recorded, sparse commands.\n')
        src=src.replace("[f'pos{i}' for i in range(1, 8)]  # placeholder for lookahead (overwritten below)",
                        "[f'cmd_pos{i}' for i in range(1, 8)]")
        region('            # Replace indices 0-6 with the lookahead target:', '            # Error features:',
               '            assert np.isfinite(data_values[:, :7]).all()\n\n')
        src=src.replace('arm_error = lookahead_pos - pos','arm_error = cmd_pos - pos')
    if name=='evaluate_actuator_franka.py':
        region('    # Target (commanded) pose channel.', '    # Gripper width (normalized 0-1)',
               """    # Independent control. Do not use future achieved positions.
    cmd_positions = df[[f'cmd_pos{i}' for i in range(1, 8)]].values.astype(np.float32)
    assert np.isfinite(cmd_positions).all()

""")
        src=src.replace('(N, 7) lookahead targets','(N, 7) recorded targets').replace('lookahead_pos1-7 (pos[t+K] * scale, rad)','cmd_pos1-7 (recorded, rad)').replace('arm_error1-7 = lookahead_pos - pos','arm_error1-7 = cmd_pos - pos')
    compile(src,name,'exec')
    return src

def control_split(path,src,manifest):
    original=yaml.safe_load(path.read_text())
    train,val,test=split(src,original)
    cfg=dict(original)
    if path.name.startswith('franka'):
        test_hash={manifest[f] for f in test.values()}
        clean=[f for f in train if manifest[f] not in test_hash]
        assert len(clean)==29 and len(test)==5
        def rank(n):return hashlib.sha256(('NA-control-v1/'+manifest[n]).encode()).hexdigest()
        by={k:sorted([f for f in clean if Path(f).name.startswith(k[:-1]+'_')], key=rank) for k in test}
        valmap={k:v[0] for k,v in by.items()}
        val=list(valmap.values());train=[f for f in clean if f not in val]
        cfg['train_eval_datasets']={k:v[1] for k,v in by.items()}
        cfg.pop('lookahead_frames');cfg.pop('lookahead_scale')
        assert (len(train),len(val))==(24,5)
    else:
        valmap={k:v.replace('/test/','/validation/') for k,v in test.items()}
        assert set(valmap.values())==set(val)
        if cfg.pop('task_dirs',None):
            cfg['train_eval_datasets']={k:next(x for x in train if Path(x).parents[1]==Path(v).parents[1]) for k,v in test.items()}
    cfg.update(datasets=train,val_datasets=val,test_datasets=valmap)
    assert set(cfg.get('train_eval_datasets',{}).values())<=set(train)
    assert set(cfg['test_datasets'].values())==set(cfg['val_datasets'])
    assert '/test/' not in json.dumps(cfg)
    sets=[{manifest[x] for x in a} for a in (train,val,test.values())]
    assert all(sets[i].isdisjoint(sets[j]) for i,j in ((0,1),(0,2),(1,2)))
    assert all(len(a)==len(b) for a,b in zip(sets,(train,val,test)))
    allowed={'datasets','val_datasets','test_datasets','train_eval_datasets','task_dirs','lookahead_frames','lookahead_scale'}
    assert not {k for k in set(cfg)|set(original) if k not in allowed and cfg.get(k)!=original.get(k)}
    return cfg,test

def build(run,work,report):
    src=run/'upstream/NeuralActuator'
    assert git(src,'rev-parse','HEAD')==REV and not git(src,'diff','HEAD','--name-only','--','.')
    manifest={p:h for h,p in [s.split('  ') for s in (KIT/'csv_git_blobs.txt').read_text().splitlines()]}
    work.mkdir(parents=True,exist_ok=False)
    report.mkdir(parents=True,exist_ok=True)
    train=work/'training';test=work/'scoring'
    for dst in [train,test]:
        dst.mkdir();(dst/'configs').mkdir()
        for name in ('models','robot','robot_so101','robot_franka','scripts'):
            (dst/name).symlink_to(src/name,target_is_directory=True)
    patch=[];settings=[];index={};pool=set();held=set()
    pyfiles=sorted([*src.glob('train_actuator*.py'),*src.glob('evaluate_actuator*.py')])
    for f in pyfiles:
        raw=f.read_text();new=transform(f.name,raw)
        (train/f.name).write_text(new)
        if f.name.startswith('evaluate'): (test/f.name).write_text(new)
        patch+=difflib.unified_diff(raw.splitlines(True),new.splitlines(True),'a/'+f.name,'b/'+f.name,n=2)
    for f in sorted((src/'configs').glob('*.yaml')):
        cfg,hold=control_split(f,src,manifest)
        serialized=yaml.safe_dump(cfg,sort_keys=False)
        (train/'configs'/f.name).write_text(serialized)
        assert yaml.safe_load(serialized)==cfg
        test_cfg=dict(cfg,test_datasets=hold)
        test_cfg.pop('datasets');test_cfg.pop('val_datasets');test_cfg.pop('train_eval_datasets',None)
        (test/'configs'/f.name).write_text(yaml.safe_dump(test_cfg,sort_keys=False))
        pool.update(cfg['datasets']+cfg['val_datasets']);held.update(hold.values())
        index[f.stem]=dict(train=cfg['datasets'],validation_for_selection=cfg['test_datasets'],evaluation_only=hold)
        settings.append(dict(job=f.stem,train=len(cfg['datasets']),validation=len(cfg['val_datasets']),test=len(hold),
                 train_val_overlap=0,train_test_overlap=0,val_test_overlap=0,
                 train_yaml_sha256=hashlib.sha256(serialized.encode()).hexdigest()))
    assert {manifest[k] for k in pool}.isdisjoint(manifest[k] for k in held)
    for dst,files in ((train,pool),(test,held)):
        for name in sorted(files):
            file=src/name
            assert blob(file.read_bytes())==manifest[name]
            target=dst/name;target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(file)
    assert not list((train/'data').glob('**/test/*.csv'))
    assert len(settings)==16
    (report/'source.diff').write_text(''.join(patch))
    save(report/'splits.json',index);tab(report/'splits.tsv',settings)
    with (work/'config.diff').open('w') as out:
        for f in sorted((src/'configs').glob('*.yaml')):
            out.writelines(difflib.unified_diff(f.read_text().splitlines(True),(train/'configs'/f.name).read_text().splitlines(True),'a/configs/'+f.name,'b/configs/'+f.name,n=2))
    assert not git(src,'diff','HEAD','--name-only','--','.')
    print('Control only, no training:',len(settings),'configs;',len(pool),'train or validation paths;',len(held),'test paths')
if __name__=='__main__':build(*(Path(x).resolve() for x in sys.argv[1:]))
