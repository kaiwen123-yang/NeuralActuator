"""D54 CPU-only forensic capture of F1/U1 and read-only exact inputs for differential rollouts."""
from common import *
from queue96 import check_arrays
from audit import audit
from accel_driver import LIVE
import numpy as np,pickle,psutil,re,shutil,tempfile,stat,fcntl
BASE14=ROOT/'fu14'
PUB14=PUBLIC/'parallel/fu-20261214'
CASES={'F1':'F1-no_load_no_gripper-sfnjxv2c','U1':'U1-lift_hold-d7vjx6qa'}
def checkcpu():
    assert sys.flags.optimize==0 and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ['JAX_PLATFORMS']=='cpu'
def freeze(c):
    checkcpu()
    m=read(STATE/'jobs'/(c+'.json'));item=read(PUBLIC/'r0/jobs.json')[c]
    assert m['status']=='training' and m['run_id']==CASES[c] and m['upstream_commit']==REV
    assert m['seed']==item['seed']==0 and m['batch']==16 and not m['parent']
    r=ROOT/'runs'/m['run_id'];src=r/'code/NeuralActuator';out=src/'outputs'
    assert src==ROOT/m['training_path']==Path(psutil.Process(LIVE[c]).cwd())
    source_ok(src)
    assert sha(r/'original.yaml')==sha(src/('configs/'+m['job']+'.yaml'))==item['config_sha256']==m['config_sha256']
    assert sha(src/'train_actuator_diffsim.py')==item['source_sha256'] and sha(src/m['argv'][1])==item['script_sha256']
    assert sha(src/item['settings']['mjcf_path'])==item['dynamics_sha256'] and m['dataset_sha256']==item['dataset_sha256']
    assert sha(r/'dependencies.txt')==m['environment_sha256']
    log,=(out/('logs_'+m['job'])).glob('run_*')
    d=Path(tempfile.mkdtemp(dir=BASE14,prefix=c+'-frozen-'))
    def last():return int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',(r/'console.log').read_text(errors='replace'))[-1])
    e=last()
    rows=tsv(PUBLIC/'r2'/c/'tests.tsv')
    tests={int(t['epoch']):float(t['Test/Max_deg']) for t in rows}
    assert e in tests
    best=min(tests,key=tests.get)
    files={}
    for role in ('best_test','best_val','best_train','last'):
        p=out/(m['job']+'_params_'+role+'.pkl')
        q=log/(role+'_params.pkl')
        assert p.resolve()==p and q.resolve()==q
        buf=p.read_bytes();h=hashlib.sha256(buf).hexdigest()
        assert sha(q)==sha(p)==h and last()==e
        loc=d/(role+'.pkl');loc.write_bytes(buf)
        assert sha(loc)==h
        obj=pickle.loads(buf)
        assert check_arrays(obj['params'])==check_arrays(obj['ema_params'])==1441838
        mean,std=[np.asarray(obj[k]) for k in ('feature_mean','feature_std')]
        assert mean.shape==std.shape and mean.size==36 and np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std>0)
        files[role]=dict(sha256=h,mirror=True,raw_ema_finite=True,stats=hashlib.sha256(mean.tobytes()+std.tobytes()).hexdigest())
    assert len({v['stats'] for v in files.values()})==1
    for f in [r/'original.yaml',r/'dependencies.txt',r/'launch.json',r/'live.json',r/'console.log',r/'test_detail.tsv',log/'log.txt',next(log.glob('events.out.*')),STATE/'jobs'/(c+'.json')]:
        shutil.copyfile(f,d/f.name)
    assert last()==e
    proof=dict(at=now(),code=c,job=m['job'],run_id=m['run_id'],pid=LIVE[c],solver=m.get('mjx','3.17.0'),
          source=REV,config_sha256=m['config_sha256'],dataset_sha256=m['dataset_sha256'],seed=0,execution=m['execution'],batch=16,
          test_count=len(rows),best_test_epoch=best,best_logged_deg=tests[best],last_epoch=e,last_logged_deg=tests[e],
          hashes=files,environment=m['environment_sha256'],optimizer_and_sampler_in_checkpoint=False,formal_completion=False)
    write(d/'proof.json',proof)
    write(BASE14/(c+'.json'),dict(directory=d.name,sha256=sha(d/'proof.json')))
    write(PUB14/(c+'-snapshot.json'),proof)
    print(c,e,tests[e],best,tests[best],flush=True)
def frozen(c):
    ref=read(BASE14/(c+'.json'));d=BASE14/ref['directory']
    assert d.parent==BASE14 and d.resolve()==d
    assert sha(d/'proof.json')==sha(PUB14/(c+'-snapshot.json'))==ref['sha256']
    return d,read(d/'proof.json')
if __name__=='__main__':
    checkcpu()
    assert not (BASE14/'U1.json').exists() and not (BASE14/'F1.json').exists()
    for c in CASES:freeze(c)
    assert audit(BASE14/'audit')==read(PUBLIC/'r0/jobs.json')
    assert sha(BASE14/'audit/files.tsv')==read(STATE/'gate.json')['source']
    print('audit passed')
