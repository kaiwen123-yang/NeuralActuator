"""Take stable, read-only measurements of live public-stage checkpoints. CPU only."""
from common import *
from s1_policy import SIX
import re,hashlib
BASE=ROOT/'gradient-audit-20261212'
def snapshot(out):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert out.is_relative_to(BASE)
    items=read(PUBLIC/'r0/jobs.json')
    source_ok()
    out.mkdir(exist_ok=False,parents=True)
    for c,name in SIX.items():
        m=read(STATE/'jobs'/(c+'.json'));item=items[c];job=m['job']
        assert m['run_id']==name and m['status']=='training' and not m['parent']
        assert m['upstream_commit']==REV and m['config_sha256']==item['config_sha256'] and m['dataset_sha256']==item['dataset_sha256']
        r=ROOT/'runs'/name;src=ROOT/m['training_path'];src_out=ROOT/m['output_path']
        source_ok(src)
        assert sha(src/'configs'/(job+'.yaml'))==m['config_sha256']==sha(r/'original.yaml')
        assert sha(r/'dependencies.txt')==m['environment_sha256']
        folder=out/c;folder.mkdir()
        rp=src_out/(job+'_params_last.pkl')
        def record():
            text=(r/'console.log').read_text(errors='replace')
            e=int(re.findall(r'\[Epoch (\d+)\] Last checkpoint saved',text)[-1])
            return text,e
        text,e=record()
        blobs={k:(src_out/(job+'_params_'+k+'.pkl')).read_bytes() for k in ('last','best_train','best_test','best_val')}
        hashes={k:hashlib.sha256(data).hexdigest() for k,data in blobs.items()}
        assert sha(rp)==hashes['last']==sha(next((src_out/('logs_'+job)).glob('run_*/last_params.pkl')))
        assert record()[1]==e
        for k,data in blobs.items():(folder/(k+'.pkl')).write_bytes(data)
        summary=dict(code=c,at=now(),run_id=name,job=job,seed=m['seed'],upstream_commit=REV,
            config_sha256=m['config_sha256'],dataset_sha256=m['dataset_sha256'],environment_sha256=m['environment_sha256'],
            epoch=e,hashes=hashes,loss_nan_warnings=text.count('[WARN] NaN loss'),fatal=text.count('FATAL ERROR'),
            optimizer_guard_logged='Non-finite gradient updates will be skipped' in text)
        write(folder/'identity.json',summary)
        print(c,e,hashes['last'][:12],summary['loss_nan_warnings'])
if __name__=='__main__':snapshot(BASE/sys.argv[1])
