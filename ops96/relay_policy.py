"""Admission policy for original D54 successors. Pure checks; no GPU initialization."""
import hashlib,json,math
from pathlib import Path
CHAINS={'P':('P1','P2','P3'),'W':('W1','W2','W3')}
PRED={'P2':'P1','P3':'P2','W2':'W1','W3':'W2'}
# Total reservations and device headroom are in MiB. Cap a replacement at the
# previously measured envelope for that family, including the original warm-up.
PROFILES={'P':dict(fraction=.06,mib=6656,cpus='24-27',paths=5,method='MPS'),
          'W':dict(fraction=.16,mib=17408,cpus='0-13',paths=9,method='CUDA')}
EXCEPTIONS={'log_dir','epochs','lr_warmup_epochs','lr_decay_epochs','lr','seed','resume_from'}
MORE={'P2':set(),'P3':{'vel_loss_weight'},'W2':{'eval_ema_params','target_gripper_threshold',
     'target_force_threshold','target_mae_threshold','init_pos_noise_std'},'W3':{'eval_ema_params',
     'target_gripper_threshold','target_force_threshold','target_mae_threshold','init_pos_noise_std',
     'force_huber_beta','mask_invalid_force','eval_interval','curriculum_steps'}}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def check_shapes(items,child):
    parent=PRED[child];reference=CHAINS[child[0]][0];base=items[reference];entry=items[child]
    cfg=entry['settings'];prev=items[parent]
    require(entry['parent']==parent and cfg['resume_from']=='outputs/'+prev['job']+'_params_best_test.pkl','unexpected resume_from')
    for field in ('source_sha256','dataset_sha256','dynamics_sha256','upstream_commit','train','val','test'):
        require(entry[field]==base[field],'changed '+field)
    changed={k for k in cfg.keys()|base['settings'].keys() if cfg.get(k)!=base['settings'].get(k)}
    require(not changed-EXCEPTIONS-MORE[child],'unexpected settings '+str(changed-EXCEPTIONS-MORE[child]))
    windows=cfg.get('curriculum_steps',[])+[cfg['rollout_steps']]
    require(max(windows)==(128 if child[0]=='P' else 320) and cfg['batch_size']==16,'unqualified dimensions')
    require(cfg.get('eval_ema_params') and cfg.get('ema_decay',0)>0,'no EMA')
    require(entry['test']==PROFILES[child[0]]['paths'],'test set size')
    return dict(parent=parent,reference=reference,windows=windows,changed_settings=sorted(changed),
                config_sha256=entry['config_sha256'],dataset_sha256=entry['dataset_sha256'],seed=entry['seed'],
                budget=cfg['epochs'],batch=cfg['batch_size'],resume_from=cfg['resume_from'])
def ready(m,child,parents=PRED):
    if not m:return False
    status=m.get('status')
    return (m.get('code')==parents[child] and m.get('training_verified') is True
            and type(m.get('training_exit_code')) is int and m['training_exit_code']==0
            and m.get('selection_rule')=='best_test' and bool(m.get('checkpoint_sha256'))
            and (status=='complete' or (child in ('W2','W4') and status=='evaluating')))
def check_parent(root,public,items,child,m,parents=PRED):
    require(ready(m,child,parents),'not a qualified parent')
    k=parents[child];item=items[k];job=item['job'];name=m['run_id']
    require(name.startswith(k+'-'+job+'-') and Path(name).name==name,'bad run id')
    run=root/'runs'/name;ckname=job+'_params_best_test.pkl'
    rel='code/NeuralActuator/outputs/'+ckname
    require(m['checkpoint_file']==rel and m['job']==job and m['upstream_commit']==item['upstream_commit'],'wrong parent identity')
    require(m['config_sha256']==item['config_sha256']==digest(run/'original.yaml'),'parent yaml mismatch')
    require(m['dataset_sha256']==item['dataset_sha256'] and m['seed']==item['seed'],'parent inputs')
    require(load(run/'exit.json')['exit_code']==0 and m.get('stop_reason') in ('budget','author_early_stop'),'unclean exit')
    summary=m['training_summary']
    require(summary['epoch']==m['epoch'] and summary['all_logged_train_finite'] and not summary['missing_train_events'],'training evidence')
    require(m['stop_reason']!='budget' or m['epoch']+1==item['settings']['epochs'],'premature exit')
    path=run/rel
    require(path.resolve()==path and path.is_file() and digest(path)==m['checkpoint_sha256'],'parent hash mismatch')
    copies=list((path.parent/('logs_'+job)).glob('run_*/best_test_params.pkl'))
    require(len(copies)==1 and digest(copies[0])==digest(path),'missing mirrored best_test')
    require('outputs/'+ckname==items[child]['settings']['resume_from'],'child path mismatch')
    require(m.get('status')!='complete' or m.get('evaluation_exit_code')==0,'failed evaluation')
    if m['status']=='complete':
        for tag in ('raw','ema'):
            result=load(public/'r2'/k/tag/'result.json')
            require(result['job']==job and result['variant']==tag and result['evaluation_exit_code']==0
                    and result['checkpoint_sha256']==m['checkpoint_sha256'] and result['n_tasks']==item['test'],'evaluation proof')
    return path
def admit(hw,kind,peers,known,available=True):
    q=PROFILES[kind]
    require(available and known,'other GPU owner or service unavailable')
    require(2<=peers<=5,'insufficient remaining incumbents or no slot')
    require(hw['gpu'].startswith('NVIDIA RTX PRO 6000') and hw['total_mib']>95000,'GPU changed')
    require(hw['free_mib']>max(q['fraction']*hw['total_mib']+12000,q['mib']+10524),'GPU headroom')
    require(hw['disk_free_gib']>45 and hw['memory_max']>=120*2**30 and hw['anon_mib']<60000,'disk or RAM headroom')
    require(hw['cpu_max']=='2500000 100000','unexpected CPU quota')
def check_load_text(log,child,settings):
    require('Loading pretrained params from '+settings['resume_from'] in log and 'Successfully loaded checkpoint' in log,'missing actual parent load')
    for bad in ['Resume path not found','[NEW]','[EXPAND','[SKIP]','[SHAPE MISMATCH]','[RANK MISMATCH]','[NaN DETECTED]','[Inf DETECTED]']:
        require(bad not in log,'partial parent load '+bad)
    if child.startswith('W'):require('Adopted feature normalization stats from checkpoint' in log,'normalization not inherited')
