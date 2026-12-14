"""CPU only. Replay the next logged full batch after both newly observed high-error checkpoints."""
from common import *
import shutil,tempfile
from importlib.metadata import version
def main(c):
    assert c in ('F1','U1') and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert version('mujoco-mjx')==version('mujoco')==('3.10.0' if c=='U1' else '3.17.0')
    base=ROOT/'mix14';out=PUBLIC/'parallel/mix-20261214'
    stage=ROOT/'gradient-audit-20261212'
    row,=[v for v in read(out/'decay.json')['checks'] if v['code']==c]
    epoch=row['epoch'];m=read(STATE/'jobs'/(c+'.json'))
    assert m['run_id']==row['run_id']
    sha0=row['latest_sha256']
    snap=ROOT/'s1-investigation/mix14-4700'/(c+'-'+str(epoch)+'-'+sha0[:10]+'.pkl')
    assert sha(snap)==sha0
    path=stage/'mix14-20261214'/c;path.mkdir(parents=True,exist_ok=True)
    ck=path/'last.pkl'
    if not ck.exists():shutil.copyfile(snap,ck)
    assert sha(ck)==sha0
    info=dict(code=c,run_id=m['run_id'],config_sha256=m['config_sha256'],dataset_sha256=m['dataset_sha256'],
        epoch=epoch,job=m['job'],seed=m['seed'],hashes={'last':sha0},optimizer_guard_logged=True)
    if not (path/'identity.json').exists():write(path/'identity.json',info)
    assert read(path/'identity.json')==info
    tag=Path(tempfile.mkdtemp(prefix='mix14-check-',dir=stage)).name
    env=dict(os.environ,CHECK_MODE='next',JAX_COMPILATION_CACHE_DIR=str(base/('diag-cache-'+c)))
    sp.run([sys.executable,'-uB','-m','gradient_replay','mix14-20261214',c,tag],env=env,cwd=base,check=True)
    v,=read(stage/tag/c/'full.json')
    assert v['device']=='cpu' and v['version']==version('mujoco-mjx') and v['epoch']==epoch+1
    assert v['batch']==16 and v['steps']==(320 if c=='U1' else 256) and v['logged_gpu_loss'] is not None
    assert v['phase']=='next'
    write(out/(c+'-derivative.json'),dict(**v,at=now(),diagnostic_only=True,run_id=m['run_id'],source=REV,checkpoint_sha256=sha0))
if __name__=='__main__':main(sys.argv[1])
