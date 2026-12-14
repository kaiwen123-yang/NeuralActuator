"""Add the supplementary EMA plots using the five verified raw trajectory files per job."""
from common import *
import tempfile,shutil
from figures96 import plot
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu' and not sys.flags.optimize
    for code in ('P1','P2'):
        m=read(STATE/'jobs'/(code+'.json'));d=PUBLIC/'r2'/code/'ema';r=read(d/'result.json')
        assert m['status']=='complete' and m['training_verified'] and m['training_exit_code']==m['evaluation_exit_code']==r['evaluation_exit_code']==0
        assert r['variant']=='ema' and r['checkpoint_sha256']==m['checkpoint_sha256']
        raw=ROOT/'runs'/m['run_id']/'evaluation/ema'
        items=tsv(d/'artifacts.tsv')
        assert r['n_tasks']==len(items)==5
        for a in items:
            p=raw/'franka_lift_hold_rollouts'/(a['task']+'_rollout.npz')
            assert sha(p) in a.values()
        with tempfile.TemporaryDirectory(dir=ROOT/'mix14') as temp:
            dst=Path(temp)
            plot(raw,dst,m['job'],'R2 EMA')
            assert len(list((dst/'curves').glob('*.png')))==10
            assert not (d/'curves').exists()
            (dst/'curves').rename(d/'curves')
        print(code,'EMA panels',10,flush=True)
if __name__=='__main__':main()
