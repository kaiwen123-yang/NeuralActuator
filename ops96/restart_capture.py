"""Capture the current 3.10.0 attempts without modifying formal checkpoints."""
from common import *
import re,hashlib,psutil
from history import events
from s1_policy import SIX
root=ROOT/'gradient-audit-20261212'
expected={'P1':'P1-franka_lift_hold-2c1knoh5','U1':'U1-lift_hold-d7vjx6qa'}
def snapshot(code,case):
    assert os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
    item=read(PUBLIC/'r0/jobs.json')[code];m=read(STATE/'jobs'/(code+'.json'))
    assert m['run_id']==expected[code] and m['restart_of']==SIX[code] and m['mujoco']==m['mjx']=='3.10.0'
    assert m['initialization']=='fresh_original_seed' and m['seed']==item['seed'] and m['status']=='training'
    run=ROOT/'runs'/m['run_id'];job=m['job'];src=ROOT/m['training_path'];out=ROOT/m['output_path']
    source_ok(src)
    assert sha(run/'dependencies.txt')==m['environment_sha256'] and sha(run/'original.yaml')==m['config_sha256']==item['config_sha256']
    p,=psutil.Process(read(run/'live.json')['pid']).children()
    assert Path(p.cwd())==src and 'libmujoco.so.3.10.0' in Path('/proc',str(p.pid),'maps').read_text()
    dest=root/case/code
    assert dest.resolve().is_relative_to(root)
    dest.mkdir(exist_ok=False,parents=True)
    def last():
        txt=(run/'console.log').read_text(errors='replace')
        return txt,int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',txt)[-1])
    txt,ep=last()
    hashes={}
    for role in ('last','best_train','best_val','best_test'):
        f=out/(job+'_params_'+role+'.pkl');blob=f.read_bytes()
        h=hashlib.sha256(blob).hexdigest()
        mirror,=(out/('logs_'+job)).glob('run_*/'+role+'_params.pkl')
        assert h==sha(f)==sha(mirror)
        (dest/(role+'.pkl')).write_bytes(blob)
        hashes[role]=h
    assert last()[1]==ep
    meta=dict(run_id=m['run_id'],job=job,epoch=ep,code=code,restart_of=m['restart_of'],at=now(),pid=p.pid,upstream=REV,
        hashes=hashes,seed=m['seed'],optimizer_guard_logged='Non-finite gradient updates will be skipped' in txt,
        loss_nan_warnings=txt.count('[WARN] NaN loss'),fatal=txt.count('FATAL ERROR'),environment_sha256=m['environment_sha256'],
        config_sha256=m['config_sha256'],dataset_sha256=m['dataset_sha256'])
    write(dest/'identity.json',meta)
    print(code,ep,m['run_id'],hashes['last'],flush=True)
if __name__=='__main__':
    for c in expected:snapshot(c,sys.argv[1])
