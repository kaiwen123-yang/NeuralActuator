"""Read-only rehearsal of the recorded-data interfaces. No ROS, serial, CAN or device startup."""
from pathlib import Path
import ast,csv,hashlib,json,os,sys,subprocess as sp,re
from collections import Counter
from types import SimpleNamespace
from contextlib import nullcontext
import numpy as np,pandas as pd,yaml
from piper_offline import omx36,SIZES

UP='3926da3d8631fbe7d7f42ac6f6d116608a001d03'
DEV='3ec58822c7d2f5161346459161f74eba4600d9d4'
PC='c8d1754ba97da1d61a755badc60522d15a7858b1'
def need(test,msg):
    if not test:raise ValueError(msg)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rows(p):
    with p.open() as h:return list(csv.DictReader(h,delimiter='\t'))
def table(p,r):
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in r for k in v)),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(r)
def git(path,*a):return sp.check_output(['git','-C',str(path),*a],text=True).strip()
def prepare(repo,src,work,stamp):
    need(not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='','isolation')
    need(git(src,'rev-parse','HEAD')==UP and not git(src,'status','--porcelain','--untracked-files=no'),'source')
    need(git(repo,'rev-parse','HEAD')==DEV and not git(repo,'diff','HEAD','--','native','csv_git_blobs.txt'),'review kit')
    private=work/'private';fixtures=private/'input_dev2'
    dest=work/'public'/stamp;local=private/stamp
    dest.mkdir();local.mkdir()
    need(sha(fixtures/'manifest.json')=='0fc80a0fb7e3c3e76dee716532f67a00ee519a957e2d818329d63a0790333d89','input manifest')
    manifest=read(fixtures/'manifest.json')
    need(sha(fixtures/'appendix_f.py')=='a4d5b842d169f7950365b54e7fc4ff3d29376b5d79b0b915f9102e4326f51e64','personal BC loader')
    sys.path.insert(0,str(fixtures));import appendix_f as bc
    need(bc.SOURCE==UP and manifest['revision']==UP,'source revision')
    assets={x.split()[1]:x.split()[0] for x in (repo/'csv_git_blobs.txt').read_text().splitlines()}
    need(len(assets)==485,'all original CSV IDs')
    groups={};inventory=[];bcrows=[];pairs=[];verified=Counter()
    for family in ['force_unlabeled','force_sensor','weight','motor_condition']:
        for f in sorted((src/'data'/family).glob('*/*/*.csv')):
            rel=f.relative_to(src).as_posix()
            raw=f.read_bytes()
            need(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==assets[rel],rel)
            df=pd.read_csv(f)
            dt=np.diff(df.timestamp.to_numpy())
            task=f.parent.parent.name
            gs=family+'/'+task
            count=groups.setdefault(gs,Counter());count[f.parent.name]+=1
            rec=dict(family=family,task=task,split=f.parent.name,id=f.stem,sha256=sha(f),frames=len(df),
                     dt_median_ms=1000*float(np.median(dt)),backwards=int((dt<0).sum()),duplicates=int((dt==0).sum()),
                     missing_inputs='|'.join(k for k in bc.INPUTS if k not in df.columns) or 'none',
                     unknown_fz=int((df.force_z==-999).sum()) if 'force_z' in df else 'NA')
            inventory.append(rec)
            if family=='weight':
                sample=bc.read_demo(f,sha(f))
                match=re.search(r'_(\d+)g$',task)
                mass=int(match[1]) if match else None
                target=sample[bc.GOALS].to_numpy()
                flagged=int((np.max(np.abs(np.diff(target,axis=0)),axis=1)>0).sum())
                bcrows.append(dict(**rec,nominal_g=mass if mass else 'unloaded',goal_changes=flagged,
                    paper_demo_mass=bool(mass in bc.DEMO_MASSES),original_bc_demo_confirmed=False,
                    action_order_verified=False,training_allowed=False))
    need(len(inventory)==350 and len(bcrows)==90,'original counts')
    listed=rows(private/'forms/collection.tsv')
    for item in listed:
        if item['source']=='NAD':
            expected={k:int(item[k]) for k in ('train','validation','test')}
            need(dict(groups[item['source_task']])==expected,'split mismatch '+item['source_task'])
    table(dest/'omx_inventory.tsv',inventory);table(dest/'bc_coverage.tsv',bcrows)
    # Independent second-host 36D input builder against the exact desktop and Jetson inputs.
    for group,sub in manifest['groups'].items():
        cfg=src/'configs'/(group+'.yaml')
        need(sha(cfg)==sub['yaml_sha256'] and sha(src/'checkpoints'/sub['checkpoint'])==sub['sha256'],'weights')
        config=yaml.safe_load(cfg.read_text())
        need(not config.get('current_lowpass_alpha',0.0),'unexpected filter')
        for entry in sub['tasks']:
            task=entry['task'];p=src/config['test_datasets'][task];f=fixtures/(task+'.npz')
            need(sha(f)==manifest['files'][f.name],'fixture')
            df=bc.read_demo(p,entry['csv_sha256'])
            def five(stem):return df[[stem+str(i) for i in range(1,6)]].to_numpy()
            col=[five(stem) for stem in ['goal_pos','pos','current','vel','volts','temp']]
            x=np.asarray([omx36(col[0][i],col[1][i],df.aperture.iat[i]/1000.*1000.,col[2][i],col[3][i],col[4][i],
                 col[5][i],df.goal_aperture.iat[i]) for i in range(len(df)-1)],dtype=np.float32)
            with np.load(f,allow_pickle=False) as z:
                need(x.shape==(entry['n'],36) and np.isfinite(x).all(),'shape')
                np.testing.assert_array_equal(x,z['x'])
                verified[group]+=len(x)
                if group=='weight_all':
                    batch=bc.make_pair(df,z['force_pred'])
                    np.savez(local/(task+'.npz'),position=batch.position,augmented=batch.force,recorded_goal=batch.command,rows=batch.rows,timestamp=batch.timestamp)
                    need(np.array_equal(batch.command,df[bc.GOALS].to_numpy()[7:-1]),'action pair')
                    pairs.append(dict(task=task,frames=len(df),actual_steps=len(x),pairs=len(batch.rows),source_split='test',
                         input_1='8x5',input_2='8x8',action_dim=5,first_row=int(batch.rows[0]),last_row=int(batch.rows[-1]),
                         frozen_file=sub['checkpoint'],expert_causality_verified=False,permit_training=False))
    need(verified=={'force_sensor':7798,'weight_all':7239} and sum(x['pairs'] for x in pairs)==7176,'coverage')
    table(dest/'bc_window_checks.tsv',pairs)
    import mujoco
    omx=mujoco.MjModel.from_xml_path(str(src/'robot/scene.xml'))
    need((omx.nq,omx.nv,omx.nu)==(6,6,5),'OMX joints')
    d=mujoco.MjData(omx);mujoco.mj_forward(omx,d)
    need(np.isfinite(d.qfrc_bias).all(),'static')
    components=['robot/scene.xml','robot/open_manipulator_x.xml','teleop/omx/README.md','teleop/omx/dxl_arm.py',
      'hardware/force_gauge_reader.py','hardware/force_sensoring/force_read_parsed.py',
      'teleop/omx/finger_control/force_reader_class.py','evaluate_actuator.py','infer_actuator.py']
    table(dest/'sources.tsv',[dict(file=p,sha256=sha(src/p)) for p in components])
    # Extract the three pure functions only. Never import dxl_arm or a serial/ROS implementation.
    def extract(path,method):
        tree=ast.parse((src/path).read_text())
        obj,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==method]
        need(not any(isinstance(x,(ast.Import,ast.ImportFrom)) for x in ast.walk(obj)),'I/O')
        scope=dict(re=re)
        exec(compile(ast.Module(body=[obj],type_ignores=[]),'pinned_numeric_method','exec'),scope)
        return scope[method]
    six=components[5]; parse=extract(six,'parse_line');convert=extract(six,'apply_offset')
    transform=extract(components[3],'get_force_from_sensor')
    fake=SimpleNamespace(offset=dict.fromkeys(('fx','fy','fz','mx','my','mz'),0),force_sensor=True,force_sensor_lock=nullcontext())
    samples=[];R=np.array([[0,-1,0],[-1,0,0],[0,0,-1]])
    for i in range(3):
        for sign in (-1,1):
            axis=np.eye(3,dtype=int)[i]*sign
            line='< '+' '.join(map(str,list(axis*1000)+[10,0,-20]))+' >'
            fake.force_sensor_data=convert(fake,parse(fake,line))
            xyz=transform(fake)
            np.testing.assert_array_equal(xyz,R@axis)
            samples.append(dict(kind='synthetic',fx_mN=axis[0]*1000,fy_mN=axis[1]*1000,fz_mN=axis[2]*1000,
                  Fx_recorded_N=xyz[0],Fy_recorded_N=xyz[1],Fz_recorded_N=xyz[2]))
    need(parse(fake,'<1 2 3>') is None,'bad frame')
    table(dest/'six_axis_synthetic.tsv',samples)
    hist=read(private/'history/audit.json');model=read(private/'model/sources.json')
    need(model['historical_model']=='piper_h','piper model')
    need(read(private/'forms/verification.json')['OMX']['performed']==0,'trials')
    t=read(private/'forms/verification.json')
    save(dest/'readiness.json',dict(author=UP,dev2=DEV,desktop=PC,omx_paths=len(inventory),omx_tasks=len(groups),
      omx_frames=sum(r['frames'] for r in inventory),xml_generalized_positions=omx.nq,xml_controls=omx.nu,static_bias_finite=True,
      sensor_synthetic=len(samples),bc_files=len(bcrows),bc_rows=sum(x['frames'] for x in bcrows),expert_100g_files=sum(x['nominal_g']==100 for x in bcrows),
      demo_identity_verified=False,bc_test_only_pairs=sum(x['pairs'] for x in pairs),training_allowed=False,
      desktop_input_equivalence=dict(verified),actual_hardware_trials=0,template_counts=t,
      piper_history_frames=hist['demo']['frames'],can_records=hist['raw']['rows'],piper_eligible_windows=hist['demo']['eligible_NA_windows'],
      piper_fields=SIZES,io_performed=False))
    print((dest/'readiness.json').read_text())
if __name__=='__main__':prepare(*(Path(a).resolve() for a in sys.argv[1:4]),sys.argv[4])
