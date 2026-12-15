"""One-shot wall-clock analysis. No changes to scheduling, training or XLA executable data."""
from common import *
from history import events,window
import psutil,statistics,math
from accel_deliver import compare,mapping
OUT=PUBLIC/'parallel/o1-20261215'
BASE=ROOT/'backfill-mjx310/probes'
def interval(case):
    rows=tsv(BASE/case/'shape/samples.tsv')
    gpu=[float(x['unix_s']) for x in rows if float(x['process_mib'])>11000]
    assert gpu and min(gpu)<max(gpu)
    return min(gpu),max(gpu)
def run():
    assert os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']=='' and not sys.flags.optimize
    cfgs=read(PUBLIC/'r0/jobs.json')
    m=read(STATE/'jobs/W2.json')
    assert m['status']=='training' and m['config_sha256']==cfgs['W2']['config_sha256']
    assert m['parent_checkpoint_sha256']==sha(ROOT/m['training_path']/cfgs['W2']['settings']['resume_from'])
    w=ROOT/'runs'/m['run_id'];launch=read(w/'launch.json');path=Path(launch['env']['JAX_COMPILATION_CACHE_DIR'])
    assert path==BASE/m['admission']/'cache'
    assert Path(psutil.Process(422913).cwd())==ROOT/m['training_path']
    assert psutil.Process(422913).environ()['JAX_COMPILATION_CACHE_DIR']==str(path)
    keys=[]
    for src,dest,item in mapping('W2',path,compare('W2')):
        assert dest.is_file() and not dest.is_symlink() and sha(dest)==item['sha256']
        keys.append(dict(window=item['window'],file=dest.name,sha256=sha(dest),cold_s=item['compile_or_load_s']))
    write(OUT/'W2-ready.json',dict(at=now(),run_id=m['run_id'],pid=422913,keys=keys,
        source_sha256=sha(ROOT/m['training_path']/'train_actuator_diffsim.py'),changed=False,
        parent_sha256=m['parent_checkpoint_sha256'],scope='present in active cache; no transition credit'))
    first=interval('O1-boundaries-20261215')
    second=interval('O1-guard-20261215')
    phases={'four':(first[0]-3000,first[0]-2),'alignment':first,'recovery':second,'public':interval('O1-resource-20261215')}
    rows=[];stats=[]
    for c in ('W2','W4','U2','S1'):
        m=read(STATE/'jobs'/(c+'.json'));cfg=cfgs[c]['settings'];log=ROOT/m['output_path']/('logs_'+m['job'])
        ds=events(log)
        ids=sorted(i for i,v in ds.items() if 'time' in v)
        assert ids==list(range(ids[-1]+1))
        tests=[k for k in ids if 'Test/Max_deg' in ds[k]]
        vals=[k for k in ids if 'Loss/Val_Total' in ds[k]]
        assert all(math.isfinite(ds[k]['Loss/Train_Total']) for k in ids)
        assert all(math.isfinite(ds[k]['Loss/Val_Total']) for k in vals)
        assert all(math.isfinite(ds[k]['Test/Max_deg']) for k in tests)
        stats.append(dict(job=c,run=m['run_id'],epoch=ids[-1],window=window(cfg,ids[-1]),events=len(ids),
            last_test=tests[-1],last_error=ds[tests[-1]]['Test/Max_deg'],best=min(ds[k]['Test/Max_deg'] for k in tests),
            val_events=len(vals),tests=len(tests),all_logged_loss_finite=True))
        for phase,(lo,hi) in phases.items():
            group=[k for k in ids[:-1] if lo<=ds[k]['time'] and ds[k+1]['time']<hi]
            gaps=[ds[k+1]['time']-ds[k]['time'] for k in group if k%cfg['val_interval'] and k%cfg['eval_interval']]
            h={window(cfg,k) for k in group}
            assert len(h)<=1
            rows.append(dict(job=c,phase=phase,wall_s=hi-lo,first=group[0] if group else None,last=group[-1]+1 if group else None,
               window=next(iter(h)) if h else None,intervals=len(group),ordinary=len(gaps),
               median_ordinary_s=statistics.median(gaps) if gaps else None,
               evaluations=sum(k%cfg['eval_interval']==0 for k in group),
               evaluation_intervals_s=sum(ds[k+1]['time']-ds[k]['time'] for k in group if k%cfg['eval_interval']==0)))
    print(rows,stats,flush=True)
    tab(OUT/'cost.tsv',rows);tab(OUT/'formal.tsv',stats)
if __name__=='__main__':run()
