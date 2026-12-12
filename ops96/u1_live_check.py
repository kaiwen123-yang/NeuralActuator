"""Read-only checks of the D54 U1 fresh invocation and all surviving jobs.
Load the same extension and server96 base as u1_dispatch.sh; keep CUDA hidden.
"""
from common import *
import os,psutil,re,math,pickle,numpy as np
from history import events
from measure import procs
import fill_runtime as rt
import future_env as fu
from u1_dispatch import OLD,PUB,KEY,HISTORY,PRIOR,ARCHIVE,REVISION,PEERS,gate,kit_check
def verify_live():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ['JAX_PLATFORMS']=='cpu'
    kit_check();gate()
    m=rt.manifest('U1');new=m['run_id']
    assert m['restart_of']==OLD and m['status']=='training' and m['controller_commit']==REVISION and m['admission']==KEY
    assert m['initialization']=='fresh_original_seed' and not m['parent_checkpoint_sha256'] and m['seed']==0
    assert m['batch']==16 and m['max_epochs']==100000
    assert sha(ARCHIVE/'manifest.json')==sha(HISTORY/'manifest.json')==PRIOR
    a=read(ARCHIVE/'manifest.json')
    assert a['training_exit_code']==134 and a['config_sha256']==m['config_sha256'] and a['dataset_sha256']==m['dataset_sha256']
    for r in read(PUB/'preserved.json')['checkpoints']:
        assert sha(ROOT/a['output_path']/r['file'])==r['sha256']
    folder=ROOT/m['training_path'];source_ok(folder)
    run=ROOT/'runs'/new
    assert sha(run/'original.yaml')==m['config_sha256']==sha(folder/'configs/lift_hold.yaml')
    assert sha(run/'dependencies.txt')==fu.DIGEST==m['environment_sha256']
    runtime=read(run/'launch.json')
    assert runtime['cmd']==m['argv']==['bash','scripts/train_lift_hold.sh','0']
    assert runtime['env']['JAX_PLATFORMS']=='cuda' and runtime['env']['NA96_EXPECTED_MJX']=='3.10.0'
    cache=Path(runtime['env']['JAX_COMPILATION_CACHE_DIR'])
    assert cache==Path(read(ROOT/'u1-recovery-20261212/probe01/launch.json')['env']['JAX_COMPILATION_CACHE_DIR'])
    t0=datetime.fromisoformat(m['training_started']).timestamp()
    kernels=[dict(sha256=sha(f),created_prior_to_launch=f.stat().st_mtime<t0) for f in sorted(cache.glob('jit_train_step-*-cache'))]
    text=(run/'console.log').read_text(errors='replace')
    assert 'Random seed: 0' in text and 'Loading pretrained params' not in text and 'Successfully loaded checkpoint' not in text
    pids=procs()
    pid,=[p for p in pids if Path(psutil.Process(p).cwd())==folder]
    assert psutil.Process(pid).ppid()==read(run/'live.json')['pid']
    assert 'libmujoco.so.3.10.0' in Path('/proc',str(pid),'maps').read_text()
    assert not psutil.Process(pid).environ().get('CUDA_MPS_PIPE_DIRECTORY')
    active=rt.current()
    occupancy=rt.observe_plan({'P1','U1'})
    assert set(occupancy['owners'])==set(PEERS)|{'U1'} and not occupancy['slots'] and occupancy['action'] is None
    seen={}
    for c,p in PEERS.items():
        y=active[c]
        assert y['status']=='training' and p in pids and Path(psutil.Process(p).cwd())==ROOT/y['training_path']
        with (ROOT/'runs'/y['run_id']/'console.log').open('rb') as f:
            f.seek(max(0,os.fstat(f.fileno()).st_size-150000))
            seen[c]=int(re.findall(rb'\|\s*(\d+)/\d+\s+\[',f.read())[-1])
    ds=events(folder/'outputs/logs_lift_hold')
    train=sorted(e for e in ds if 'Loss/Train_Total' in ds[e])
    vals=sorted(e for e in ds if 'Loss/Val_Total' in ds[e])
    assert train==list(range(len(train))) and all(math.isfinite(ds[e]['Loss/Train_Total']) for e in train)
    assert all(math.isfinite(ds[e]['Loss/Val_Total']) for e in vals)
    summary=dict(at=now(),run_id=new,trainer_pid=pid,raw_training_events=len(train),last_epoch=train[-1],train_loss=ds[train[-1]]['Loss/Train_Total'],
        first_event_after_s=ds[0]['time']-t0,validation_epochs=vals,validation_loss=ds[vals[-1]]['Loss/Val_Total'],
        seed=m['seed'],config_sha256=m['config_sha256'],dataset_sha256=m['dataset_sha256'],upstream=REV,
        git=m['git'],controller_commit=m['controller_commit'],probe_commit=m['probe_commit'],cache_kernels=kernels,
        measured_library='libmujoco.so.3.10.0',prior_files_verified=4,prior_periodic_epoch=6600,prior_last_logged_epoch=read(ARCHIVE/'progress.json')['epoch'],
        fatal=text.count('FATAL ERROR'),warnings=text.count('[WARN] NaN'),training_exit_observed=(run/'exit.json').exists(),
        unchanged_peer_pids=PEERS,peer_progress_counts=seen,admission=occupancy)
    # Cross-check early accepted updates at saved raw weights without restoring an optimizer.
    saved=ROOT/'gradient-audit-20261212'
    initial=read(saved/'counts/U1/decay.json')
    ref=saved/'frozen1/U1/last.pkl'
    assert sha(ref)==initial['hashes']['last']
    def pos(file):
        return np.asarray(pickle.loads(file.read_bytes())['params']['params']['LearnablePositionalEncoding_0']['pos_embedding'])[9:]
    seed=pos(ref)/initial['results'][0]['ratio']
    checks=[]
    if train[-1]<1000:
        for role,tag,seq in [('best_train','Loss/Train_Total',train),('best_val','Loss/Val_Total',vals)]:
            file=folder/'outputs'/('lift_hold_params_'+role+'.pkl')
            before=sha(file);z=pos(file)
            assert sha(file)==before
            ratio=float((seed*z).sum()/(seed*seed).sum())
            steps=np.arange(len(train)+3)
            factors=np.r_[1.,np.cumprod(1.-1.e-4*1.e-4*(.01+.99*steps/1000))]
            k=int(np.argmin(abs(factors-ratio)));e=min(seq,key=lambda t:ds[t][tag])
            checks.append(dict(role=role,epoch=e,estimated_updates=k,residual=float(abs(factors[k]-ratio)),sha256=before))
    summary['decay_cross_check']=checks
    print(json.dumps(summary))
    return summary
if __name__=='__main__':
    v=verify_live()
    if '--record' in sys.argv:
        assert 10 in v['validation_epochs'] and not v['fatal'] and not v['warnings'] and not v['training_exit_observed']
        name=PUB/('live-'+str(v['last_epoch'])+'.json')
        assert not name.exists()
        write(name,v)
