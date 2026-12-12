"""Verify the two frozen checkpoints against their next event and account for horizon changes."""
from common import *
from history import events
from s1_policy import SIX
import math
b=ROOT/'gradient-audit-20261212'
out=PUBLIC/'parallel/throughput-20261212'
def export():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    jobs=read(PUBLIC/'r0/jobs.json')
    current=read(b/'evening-more/rates.json')
    replay=[];updates=[]
    for c in ('U1','P1'):
        m=read(STATE/'jobs'/(c+'.json'))
        history=events(ROOT/m['output_path']/('logs_'+m['job']))
        for case,result in [('evening-new','evening-next'),('evening-more','evening-more-next')]:
            meta=read(b/case/c/'identity.json')
            assert (b/case/(c+'.exit')).read_text().strip()=='0'
            assert m['run_id']==meta['run_id'] and m['restart_of']==meta['restart_of']==SIX[c]
            row,=read(b/result/c/'full.json')
            assert row['epoch']==meta['epoch']+1 and row['version']=='3.10.0' and row['device']=='cpu'
            assert row['batch']==16 and row['steps']==128 and row['x64'] and row['aux_finite']
            actual=history[row['epoch']]['Loss/Train_Total']
            if row['logged_gpu_loss'] is not None:assert actual==row['logged_gpu_loss']
            row.update(run_id=m['run_id'],checkpoint_epoch=meta['epoch'],checkpoint_sha256=meta['hashes']['last'],
                       log_read_after_replay=row['logged_gpu_loss'] is None,logged_gpu_loss=actual,
                       abs_difference=abs(row['cpu_loss']-actual))
            assert row['abs_difference']<1e-5
            replay.append(row)
            for v in read(b/case/'counts.json'):
                if v['code']!=c:continue
                assert v['sha256']==meta['hashes'][v['role']]
                updates.append(dict(captured=meta['at'],run_id=m['run_id'],**v))
    measured={v['code']:v for v in current['tracks']}
    def work(cfg,n):
        stops=cfg.get('curriculum_epochs',[])+[cfg['epochs']]
        lens=cfg.get('curriculum_steps',[])+[cfg['rollout_steps']]
        return cfg['batch_size']*cfg['sim_step_size']*sum((min(z,n)-min(a,n))*w for a,z,w in zip([0]+stops[:-1],stops,lens))
    loads=[]
    for c in JOBS:
        cfg=jobs[c]['settings'];n=measured.get(c,{}).get('n',0)
        loads.append(dict(code=c,epochs_left=cfg['epochs']-n,batch=cfg['batch_size'],max_horizon=cfg['rollout_steps'],sim_step_size=cfg['sim_step_size'],
            train_substeps_left=work(cfg,cfg['epochs'])-work(cfg,n)))
    total=sum(i['train_substeps_left'] for i in loads)
    assert sum(i['epochs_left'] for i in loads)==current['remaining']
    sens=[]
    for r in current['rates']:
        per_hour=sum(jobs[c]['settings']['batch_size']*jobs[c]['settings']['sim_step_size']*measured[c]['window']*v['events_per_hour'] for c,v in r['tracks'].items())
        sens.append(dict(start=r['start'],end=r['end'],train_substeps_per_hour=per_hour,remaining_train_substeps=total,
           days=total/per_hour/24,constant_substep_rate_date=(datetime.fromisoformat(current['at'])+timedelta(hours=total/per_hour)).isoformat(timespec='minutes')))
    print('sensitivities',sens)
    print('replays',[(x['code'],x['epoch'],x['gradient_nan'],x['gradient_inf'],x['abs_difference']) for x in replay])
    current.update(sensitivity=sens,weighting_note='Sum of batch x training horizon x MJX substeps. This does not account for per-robot kernel cost, future contention or non-training work.')
    assert not (out/'rates.json').exists()
    tab(out/'replays.tsv',replay);tab(out/'updates.tsv',updates);tab(out/'budget.tsv',loads)
    tab(out/'F1-tests.tsv',measured['F1']['test_series'])
    write(out/'rates.json',current)
    write(out/'hashes.json',dict(at=now(),files={f.name:sha(f) for f in sorted(out.iterdir()) if f.name not in ('hashes.json','cache.json')}))
if __name__=='__main__':export()
