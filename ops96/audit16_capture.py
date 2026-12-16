"""Private D54 read-only capture. No writes to the original queue, assets, code or trainer output."""
from common import *
from audit import audit
import re,pickle,numpy as np,shutil,yaml
WORK=ROOT/'audit16'
OUT=PUBLIC/'parallel/author-20261216'
DATA=WORK/'inputs'
FIX={'omx_weight_all':'W3','omx_weight_all_ema':'W3','omx_force_sensor':'S1','omx_pick_place':'U2',
     'omx_motor_condition':'external-M','omx_no_load_no_gripper':'W4','omx_no_load_with_gripper':'F2',
     'so101_weight':'O1','so101_weight_extended':'X2','so101_weight_residual':'O1','franka_lift_hold':'P3'}
def prefix(c):return '_so101' if c.startswith(('O','X')) else '_franka' if c.startswith('P') else ''
def content(x):
    if hasattr(x,'items'):return hashobj({k:content(v) for k,v in x.items()})
    a=np.asarray(x)
    assert a.size and np.isfinite(a).all()
    return hashlib.sha256(a.tobytes()).hexdigest()
def getread(k):return read(STATE/'jobs'/(k+'.json'))
def freeze():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert not (OUT/'capture.json').exists()
    DATA.mkdir(mode=0o700,exist_ok=True)
    items=audit(WORK/'before');assert items==read(PUBLIC/'r0/jobs.json')
    assert sha(WORK/'before/files.tsv')==read(STATE/'gate.json')['source']
    records={};runs=[]
    def storecase(tag,c,origin,ck,need,epoch=None,run=None,kind='release'):
        assert sha(ck)==need
        target=DATA/(tag+'.pkl')
        if not target.exists():shutil.copyfile(ck,target)
        assert sha(target)==need==sha(ck)
        obj=pickle.loads(target.read_bytes());assert 'params' in obj and 'ema_params' in obj
        spec=items[c]
        records[tag]=dict(case=tag,code=c,job=spec['job'],origin=origin,epoch=epoch,run_id=run,role=kind,
          file=ck.name,sha256=need,config_sha256=spec['config_sha256'],dataset_sha256=spec['dataset_sha256'],
          params=content(obj['params']),ema_params=content(obj['ema_params']),norm=content({k:obj[k] for k in ('feature_mean','feature_std') if k in obj}) if 'feature_mean' in obj else None)
    for row in tsv(PUBLIC/'r0/weights.tsv'):
        ck=ROOT/'assets'/row['file']
        storecase('pub-'+ck.stem,FIX[ck.stem],'public',ck,row['sha256'])
    for c,s in items.items():
        if c=='external-M':continue
        m=getread(c);job=m['job'];cfg=yaml.safe_load((SRC/f'configs/{job}.yaml').read_text())
        p=cfg.get('resume_from')
        info=dict(code=c,job=job,status=m['status'],source=REV,seed=s['seed'],parent=s.get('parent'),declared=p,
                  config_sha256=s['config_sha256'],script_sha256=s['script_sha256'],dataset_sha256=s['dataset_sha256'],trainer_sha256=s['source_sha256'],
                  upper=cfg['epochs'],run_id=m.get('run_id'),exit=m.get('training_exit_code'),source_verified=False)
        runs.append(info)
        if not m.get('run_id'):continue
        src=ROOT/m['training_path'];source_ok(src)
        r=ROOT/'runs'/m['run_id'];out=src/'outputs'
        assert sha(r/'original.yaml')==sha(src/f'configs/{job}.yaml')==m['config_sha256']==s['config_sha256']
        assert sha(src/('train_actuator_diffsim'+prefix(c)+'.py'))==s['source_sha256']
        assert m['argv']==['bash',f'scripts/train_{job}.sh','0'] and sha(src/m['argv'][1])==s['script_sha256']
        assert sha(src/cfg['mjcf_path'])==s['dynamics_sha256']
        assert m['seed']==s['seed'] and m['dataset_sha256']==s['dataset_sha256'] and m['upstream_commit']==REV
        log=(r/'console.log').read_text(errors='replace')
        assert 'Random seed: '+str(s['seed']) in log and '--pretrained_path' not in (src/m['argv'][1]).read_text()
        line=re.findall(r'Loading pretrained params from (.*?)\.\.\.',log)
        assert line==([p] if p else [])
        assert log.count('Successfully loaded checkpoint')==int(bool(p))
        assert not any(v in log for v in ('[SHAPE MISMATCH]','[RANK MISMATCH]','[EXPAND]','[NEW]','[SKIP]'))
        h=None
        if p:
            par=getread(s['parent'])
            h=sha(src/p)
            assert h==m['parent_checkpoint_sha256']==sha(ROOT/par['output_path']/(par['job']+'_params_best_test.pkl'))
            assert m['parent_run_id']==par['run_id']
            assert h not in {v['sha256'] for v in records.values() if v['origin']=='public'}
        info.update(source_verified=True,loaded=line[0] if p else 'author_seed_init',parent_sha256=h,parent_run=m.get('parent_run_id'),
            solver=m.get('mjx') or '3.17.0',start=m.get('training_started'),environment_sha256=m['environment_sha256'])
        folder,=(out/('logs_'+job)).glob('run_*')
        summary=read(PUBLIC/'r2'/c/'progress.json')
        for role in ('best_test','last'):
            ck=out/(job+'_params_'+role+'.pkl')
            if role=='last' and 'Saving last model...' in log:ck=out/(job+'_params.pkl')
            need=sha(ck)
            twin=folder/(role+'_params.pkl')
            assert sha(twin)==need
            if role=='best_test':epoch=summary['best_logged_test_epoch']
            elif m.get('stop_reason') in ('budget','author_early_stop') or 'Saving last model...' in log:epoch=(m.get('epoch') if m.get('epoch') is not None else summary['epoch'])
            else:epoch=int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',log)[-1])
            storecase(c+'-'+role,c,'D54',ck,need,epoch,m['run_id'],role)
            info[role+'_epoch']=epoch;info[role+'_sha256']=need
        print(c,info['loaded'],info['best_test_epoch'],info['last_epoch'],flush=True)
    assert len(FIX)==11 and len(runs)==15
    tab(OUT/'training-provenance.tsv',runs);tab(OUT/'weights.tsv',list(records.values()))
    write(OUT/'capture.json',dict(at=now(),source=REV,inputs=read(WORK/'before/verified.json'),jobs=runs,weights=records))
if __name__=='__main__':freeze()
