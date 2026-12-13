"""Rehearse the pinned OMX save + inference tail on CPU, outside all training trees."""
from common import *
import ast,time,tempfile,statistics
from types import SimpleNamespace

D=ROOT/'w1-admission-20261213'
PUB=PUBLIC/'parallel/w1-admission-20261213'
def child(folder,close):
    import jax,jax.numpy as jnp,numpy as np,pickle,threading,atexit,yaml
    jax.config.update('jax_enable_x64',True)
    assert jax.default_backend()=='cpu'
    from torch.utils.tensorboard import SummaryWriter
    sys.path.insert(0,str(SRC))
    import train_actuator_diffsim as tr
    from evaluate_actuator import load_model
    f=SRC/'train_actuator_diffsim.py'
    assert sha(f)=='49580d2200c66e36b944d15162059d13630bd77725fa3c4eda3ea803c179adad'
    w=ROOT/'w1-finish-20261213/sealed/weight_all_params.pkl'
    assert sha(w)=='58f5e6cd607bafccfb94d1fcbe10f1693c876e982feb4df8ee040c0bd06c6de2'
    cfg=yaml.safe_load((SRC/'configs/weight_all.yaml').read_text())
    model,params,h,dim,norm=load_model(w,cfg)
    tr._EMA_PARAMS=pickle.loads(w.read_bytes())['ema_params'];tr._NORM_STATS=norm
    writer=SummaryWriter(str(folder/'tb'))
    for i in range(128):writer.add_scalar('synthetic',0.,i)
    root=ast.parse(f.read_text())
    main,=[x for x in root.body if isinstance(x,ast.FunctionDef) and x.name=='main']
    tail=[x for x in main.body if x.lineno>=2544]
    logger,=[x for x in main.body if isinstance(x,ast.ClassDef) and x.name=='Logger']
    assert tail[0].lineno==2544 and tail[-1].lineno==2616
    scope=dict(vars(tr),state=SimpleNamespace(params=jax.device_put(params)),model=model,model_type='transformer',
      history_length=h,feature_dim=dim,hidden_dim=cfg['hidden_dim'],data_dt=cfg['data_dt'],
      args=SimpleNamespace(model_out=str(folder/'final.pkl')),log_dir=str(folder))
    exec(compile(ast.Module(body=[logger],type_ignores=[]),'logger','exec'),scope)
    old=sys.stdout;sys.stdout=scope['Logger'](folder/'log.txt')
    def mark(where):
        with (folder/'markers').open('a') as f:
            print(where,time.monotonic(),len(threading.enumerate()),sum(not t.daemon for t in threading.enumerate()),file=f)
    atexit.register(mark,'atexit')
    exec(compile(ast.Module(body=tail,type_ignores=[]),'pinned-tail','exec'),scope)
    mark('done')
    if close:
        writer.flush();writer.close()
        sys.stdout.flush();sys.stdout.log.close();sys.stdout=old
    mark('return')
def main():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    rows=[]
    for mode in ('unchanged','explicit_close'):
        folder=Path(tempfile.mkdtemp(dir=D,prefix=mode+'-'))
        with (folder/'console.log').open('wb') as log:
            rc=sp.run([sys.executable,'-B',str(Path(__file__).resolve()),mode,str(folder)],stdout=log,stderr=sp.STDOUT,
                cwd=folder,env=dict(os.environ,JAX_COMPILATION_CACHE_DIR=str(D/'tail-cache'))).returncode
        end=time.monotonic()
        if rc:print((folder/'console.log').read_text()[-950:]);raise RuntimeError(rc)
        marks=[a.split() for a in (folder/'markers').read_text().splitlines()]
        assert [v[0] for v in marks]==['done','return','atexit'] and (folder/'log.txt').read_text().rstrip().endswith('Done.')
        assert sha(folder/'final.pkl')==sha(folder/'last_params.pkl')
        rows.append(dict(mode=mode,backend='cpu',trainer_modified=False,warmup=10,inferences=1000,exit=rc,
            done_to_exit_s=round(end-float(marks[0][1]),4),threads_at_return=int(marks[1][2]),
            non_daemon_at_return=int(marks[1][3]),atexit_seen=True,outputs_identical_within_pair=True))
    write(PUB/'exit-rehearsal.json',dict(at=now(),cpu_only=True,standalone_rehearsals=rows))
    print(rows)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:child(Path(sys.argv[2]),sys.argv[1]=='explicit_close')
