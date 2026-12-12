"""Merge verified D54 diagnostic timing only. No training or scheduler updates."""
from common import *
from statistics import median
from cpu_compilation import measure
import re
def merged(tag):
    assert re.fullmatch(r'cores-[a-z0-9]+',tag)
    area=ROOT/'gradient-audit-20261212'
    runs=[read(area/(tag+'-'+str(n))/'U1/scaling.json') for n in [4,12]]
    x,y=runs
    for k in ['run_id','source','source_sha256','config_sha256','dataset_sha256','solver','jax','x64','seed','epoch','horizon','batch','original_gpu_loss','input_sha256']:
        assert x[k]==y[k],k
    assert x['source']==REV and x['batch']==16 and x['horizon']==128 and x['epoch']==0 and x['x64']
    assert x['solver']=='3.10.0' and x['run_id']=='U1-lift_hold-d7vjx6qa'
    for limit,r in zip((4,12),runs):
        assert r['backend']=='cpu' and r['diagnostic_only'] and len(r['cpus'])==limit
        assert [z['call'] for z in r['calls']]==list(range(4))
        assert [z['cold'] for z in r['calls']]==[True,False,False,False]
        assert len({z['output_sha256'] for z in r['calls']})==1
        assert max(z['abs_gpu_loss_gap'] for z in r['calls'])<.001
        r['warm_seconds']=median(z['seconds'] for z in r['calls'][1:])
        r['warm_cpu_cores']=median(z['avg_cores'] for z in r['calls'][1:])
    history=[json.loads(v) for v in (ROOT/'u1-recovery-20261212/probe01/events.jsonl').read_text().splitlines()]
    probe=next(e for e in history if e['event']=='synchronized')
    assert history[0]['config_sha256']==x['config_sha256'] and history[0]['mujoco']==x['solver']
    assert probe['batch']==16 and probe['window']==128 and probe['x64'] and probe['accepted'] and probe['step_before']==0
    return dict(at=now(),scope='diagnostic CPU repeated fixed step, training progress not affected',runs=runs,
                speedup=x['warm_seconds']/y['warm_seconds'],same_cpu_output=x['calls'][0]['output_sha256']==y['calls'][0]['output_sha256'],
                previous_gpu_probe=dict(separate_ema_sync=True,update_s=probe['update_s'],loss=probe['loss']),
                host_use_during_gpu_compilation=measure())
if __name__=='__main__':print(json.dumps(merged(sys.argv[1]),allow_nan=False))
