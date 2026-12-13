"""Single-use scope: verified W1 best_test may parent W2 and W4. Never write original receipts."""
from common import *
from relay_policy import require
import math,re
ROOT_RUN='W1-weight_all-znegww3m'
BEST='0d82c4d21d9e33d3f7d4ed0fe9b77344a67a32246c3bded8cc795fb6da36a8f9'
LAST='58f5e6cd607bafccfb94d1fcbe10f1693c876e982feb4df8ee040c0bd06c6de2'
STATE_HASH='c7c6905ce6c5c2508214dba4144513fbd82c212a75050df811b81dfa03b5406d'
EXIT_HASH='7b027b404aca226fa266b7dbf475cfbf43ae40cae0cac98af50e568836026bfa'
TASKS_HASH='93d47635658d8ef1aaa4f2c0b6a3e24cd12d7a148257f5c99ed6c5fbb93f8ba0'
PRIOR=PUBLIC/'parallel/w1-finish-20261213'
PUB=PUBLIC/'parallel/w1-admission-20261213'
PRIVATE=ROOT/'w1-admission-20261213'
CERT=PUB/'parent.json'
RUN=ROOT/'runs'/ROOT_RUN
FROZEN=ROOT/'w1-finish-20261213/sealed'
REL='outputs/weight_all_params_best_test.pkl'
CK=RUN/'code/NeuralActuator'/REL
CHILDREN=('W2','W4')
REPLAY_HASH={'raw':'6a74117f8ac888a3a7f68399a7a78867ce1dc42f40e54f8226852efb6b6321b8',
    'ema':'33977654a49b6da2f3420e97dc88da241b1b9f0b8641a0c1ce78ccdd1fb831f6',
    'stop':'fcf4730e7b64063969607aa5f8c0fc967fa4699bb25598f0fd7254aec3a17b62'}

def checked(path,digest):
    require(path.is_file() and path.resolve()==path and sha(path)==digest,'wrong bytes or path: '+path.name)

def check_replays():
    result={}
    for tag,h in REPLAY_HASH.items():
        p=PUB/'replayed'/('cpu-'+tag)
        for base in [p,PRIOR/p.name]:
            rec=read(base/'check.json')
            require(rec['verified'] and rec['diagnostic_only'] and rec['evaluator_exit']==0
                and rec['original_training_exit']==143 and rec['source']==REV and rec['run_id']==ROOT_RUN
                and rec['checkpoint_sha256']==(LAST if tag=='stop' else BEST)
                and rec['variant']==('ema' if tag=='ema' else 'raw')
                and rec['selected']==('last_early_stop' if tag=='stop' else 'best_test')
                and rec['n_tasks']==9 and rec['steps']==7239 and rec['tasks_sha256']==h,'replay evidence')
            checked(base/'tasks.tsv',h)
        if tag=='stop':
            conditions=tsv(p/'stop-check.tsv')
            require(len(conditions)==len({x['task'] for x in conditions})==9 and
                all(0<=float(x['max_joint_deg'])<2 and 0<=float(x['finger_mm'])<.5 and
                    0<=float(x['force_xyz_N'])<.25 for x in conditions),'per-task early stop mismatch')
        result[tag]=dict(check_sha256=sha(p/'check.json'),tasks_sha256=h,
          max_deg=read(p/'check.json')['all_full_max_deg'],tasks=9,steps=7239)
    return result

def inputs():
    checked(STATE/'jobs/W1.json',STATE_HASH)
    checked(PUBLIC/'r2/W1/manifest.json',STATE_HASH)
    checked(RUN/'exit.json',EXIT_HASH)
    checked(PUBLIC/'r0/jobs.json',TASKS_HASH)
    checked(PRIOR/'sealed.json','0a2b50ceeaa0b1be617b0f198b967c9ac5f42f5d6ba3b95e2b9941aee4da1378')
    checked(PRIOR/'release.json','31b8c09fb1c15ec77053c21716d2794ca2d795d3575aeec10058d53231c8dc85')
    checked(PRIOR/'closure.json','d4612ac834543a03e737e709b06eb82fe99069a1cbe1d7d6f8bb795769787fa1')
    checked(FROZEN/'console.log',read(PRIOR/'sealed.json')['sealed_console_sha256'])
    checked(RUN/'console.log','22cf6d775480f681cb43428241bf49e7a716ab7cc935e37b7c2b126fbd1824d8')
    checked(FROZEN/'log.txt','13d75ac2914a6b3d4cfb756784c2dff56ccb7828c4356795b2e607f9873ce8c6')
    checked(RUN/'launch.json','f2be92d5c5e8a8da5ba14ef0cb6bc3f5a2c71bd6fdbd1f9d83e5f236dd1559a0')
    m=read(STATE/'jobs/W1.json')
    items=read(PUBLIC/'r0/jobs.json')
    require(m['run_id']==ROOT_RUN and m['status']=='failed' and m['training_exit_code']==143
      and read(RUN/'exit.json')['exit_code']==143 and m['training_verified'] is False
      and m['evaluation_exit_code'] is None and not m['nan_abort'] and not m['resource_exhausted']
      and m['selection_rule']=='best_test' and m['upstream_commit']==REV and m['seed']==0
      and m['config_sha256']==items['W1']['config_sha256'] and m['dataset_sha256']==items['W1']['dataset_sha256'],'receipt changed')
    for folder in (RUN,FROZEN):
        checked(folder/'original.yaml',m['config_sha256'])
        checked(folder/'dependencies.txt',m['environment_sha256'])
    checked(CK,BEST)
    checked(FROZEN/CK.name,BEST)
    checked(FROZEN/'best_test_params.pkl',BEST)
    log,=(CK.parent/'logs_weight_all').glob('run_*')
    checked(log/'best_test_params.pkl',BEST)
    checked(log/'log.txt',sha(FROZEN/'log.txt'))
    checked(CK.parent/'weight_all_params.pkl',LAST)
    checks=check_replays()
    return m,items,checks

def approve_for(child,items):
    require(child in CHILDREN and not sys.flags.optimize,'wrong child')
    m,verified,proof=inputs()
    require(items==verified,'wrong registry')
    spec=items[child]
    require(spec['parent']=='W1' and spec['settings']['resume_from']==REL,'wrong dependency')
    checked(SRC/'configs'/(spec['job']+'.yaml'),spec['config_sha256'])
    cert=read(CERT)
    require(cert['run_id']==ROOT_RUN and cert['parent_only'] is True and cert['accepted'] is True
        and cert['children']==list(CHILDREN) and cert['source']==REV and cert['exit_code']==143
        and cert['original_state_sha256']==STATE_HASH and cert['raw_exit_sha256']==EXIT_HASH
        and cert['checkpoint_sha256']==BEST and cert['checkpoint_file']=='code/NeuralActuator/'+REL
        and cert['epoch']==13800 and cert['selection_epoch']==13600 and cert['events']==13801
        and cert['tests']==138 and cert['replays']==proof and cert['source_inventory_sha256']==sha(PUBLIC/'r0/files.tsv')
        and cert['training_verified_original'] is False and cert['formal_completion'] is False,'not independently accepted')
    # Return a local parent view carrying the original exit status and original validation flag.
    return dict(m,checkpoint_file=cert['checkpoint_file'],checkpoint_sha256=BEST,
                parent_review_sha256=sha(CERT),authorized_for=child)

def verify():
    from history import events
    from audit import audit
    import pickle,numpy as np
    from queue96 import check_arrays
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('JAX_PLATFORMS')=='cpu' and not sys.flags.optimize,'CPU only')
    m,items,proof=inputs()
    work=PRIVATE/'audit'
    source_ok(RUN/'code/NeuralActuator')
    require(audit(work)==items and sha(work/'files.tsv')==read(STATE/'gate.json')['source']==sha(PUBLIC/'r0/files.tsv'),'audit')
    spec=items['W1']
    checked(RUN/'code/NeuralActuator/train_actuator_diffsim.py',spec['source_sha256'])
    checked(RUN/'code/NeuralActuator/scripts/train_weight_all.sh',spec['script_sha256'])
    checked(RUN/'code/NeuralActuator/configs/weight_all.yaml',m['config_sha256'])
    require((RUN/'console.log').read_bytes()==(FROZEN/'console.log').read_bytes()+b'Terminated\n','unexpected trailing bytes')
    for name in ['console.log','log.txt']:
        log=(FROZEN/name).read_text()
        require(log.rstrip().endswith('Done.') and log.count('EARLY STOPPING: Target reached!')==1
                and log.index('EARLY STOPPING: Target reached!')<log.rindex('Saving last model...')<log.rindex('Inference FPS:')
                and 'after 13800 epochs' in log and 'FATAL ERROR' not in log,'incomplete tail')
    require('New BEST TEST model saved!' in log.split('[Epoch 13600] Running test set evaluation (MJX)...')[1].split('[Epoch 13700]')[0],'wrong best marker')
    path,=(CK.parent/'logs_weight_all').glob('run_*')
    tb,=path.glob('events.out.tfevents.*')
    checked(tb,'76fe20acc410f3b9dccceb69013ed7362ba18584dd8b058025170e95b825110a')
    checked(FROZEN/tb.name,sha(tb))
    ds=events(path.parent)
    require(sorted(i for i,r in ds.items() if 'time' in r)==list(range(13801)) and
        all(math.isfinite(ds[i]['Loss/Train_Total']) for i in range(13801)),'events')
    tests={i:r['Test/Max_deg'] for i,r in ds.items() if 'Test/Max_deg' in r}
    require(sorted(tests)==list(range(100,13801,100)) and min(tests,key=tests.get)==13600,'selection')
    for tag,i in [('raw',13600),('stop',13800)]:
        require(abs(proof[tag]['max_deg']-tests[i])<.001,'training and replay disagree')
    records=read(PRIOR/'sealed.json')['checkpoints']
    require(len(records)==5 and len({x['name'] for x in records})==5,'expected five checkpoints')
    for row in records:
        name=row['name'];file=FROZEN/name
        checked(file,row['sha256']);checked(CK.parent/name,row['sha256'])
        other=name.replace('weight_all_params_','').replace('.pkl','')
        twin=other+'_params.pkl' if other in ('best_test','best_train','best_val') else 'last_params.pkl'
        checked(path/twin,row['sha256']);checked(FROZEN/twin,row['sha256'])
        tree=pickle.loads(file.read_bytes())
        require(check_arrays(tree['params'])==check_arrays(tree['ema_params'])==1441838,'payload count')
        a,b=map(np.asarray,(tree['feature_mean'],tree['feature_std']))
        require(a.size==b.size==36 and np.isfinite(a).all() and np.isfinite(b).all() and (b>0).all()
                and hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()==row['normalization_sha256'],'statistics')
    for c in CHILDREN:
        require(items[c]['parent']=='W1' and items[c]['settings']['resume_from']==REL,'child config')
    cert=dict(at=now(),source=REV,run_id=ROOT_RUN,exit_code=143,raw_exit_sha256=EXIT_HASH,original_state_sha256=STATE_HASH,
      formal_completion=False,training_verified_original=False,parent_only=True,accepted=True,children=list(CHILDREN),
      source_inventory_sha256=sha(work/'files.tsv'),epoch=13800,events=13801,tests=len(tests),selection_epoch=13600,
      selection='best_test',checkpoint_file='code/NeuralActuator/'+REL,checkpoint_sha256=BEST,
      final_sha256=LAST,replays=proof,tensorboard_sha256=sha(tb),both_variants_finite=True,
      authorized_exception='W1 only: confirmed early stop + post-Done manual SIGTERM; child admission only')
    if CERT.exists():
        prior=read(CERT);cert['at']=prior['at'];require(prior==cert,'different review')
    else:write(CERT,cert)
    for c in CHILDREN:require(approve_for(c,items)['training_exit_code']==143,'exit drift')
    print('W1 parent scope verified',sha(CERT),flush=True)
if __name__=='__main__':verify()

def released(child,items):
    """Production use additionally requires the exact immutable review and two successful cold loads."""
    checked(CERT,'d58c157d17c72f9ac581ff7583a248e4d368dd8d8ff110e0de1e8535e438feb8')
    m=approve_for(child,items)
    hashes={'W2':'37cb0e04eb90d9062440cf46471bfa88f8c72db771916c47b31fbe00d2f09c37',
            'W4':'b0c9e656ba1b1b5cabc99a443ddac50494d8479dfcb63628bb681fb1ac9220a6'}
    for c in CHILDREN:
        checked(PUB/(c+'-input.json'),hashes[c])
        proof=read(PUB/(c+'-input.json'))
        require(proof['code']==c and proof['parent_exit_code']==143 and proof['parent_review_sha256']==sha(CERT)
            and proof['raw_parameters_equal']==1441838 and proof['normalization_equal'] and proof['resume_from']==REL
            and proof['config_sha256']==items[c]['config_sha256'] and proof['parent_checkpoint_sha256']==BEST
            and proof['optimizer_updates']==0 and proof['solver']=='3.10.0' and proof['x64'],'load proof absent')
    return m
