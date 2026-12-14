"""Single readout after W2 emits the first test and the following training event."""
from fu_snapshot import *
from history import events
from signals96 import Changes,MODIFY,CLOSE,MOVED
import math
def capture():
    checkcpu()
    prev=read(PUB14/'W2-100.json')
    m=read(STATE/'jobs/W2.json')
    assert m['run_id']==prev['run_id']
    root=ROOT/'runs'/m['run_id']
    folder=ROOT/m['output_path'];logs=folder/('logs_'+m['job']);log,=logs.glob('run_*')
    ch=Changes();ch.add(log,MODIFY|CLOSE|MOVED);ch.add(root,MODIFY|CLOSE|MOVED)
    while True:
        assert read(STATE/'jobs/W2.json')['status']=='training' and not (root/'exit.json').exists()
        ds=events(logs)
        if 'time' in ds.get(101,{}) and 'Test/Max_deg_ema' in ds[100]:break
        changes=list(ch.take())
        assert all(w>=0 for w,_,_ in changes)
    assert all(math.isfinite(ds[i]['Loss/Train_Total']) for i in range(102))
    r=ds[100]
    metrics={k:x for k,x in r.items() if k.startswith('Test/')}
    assert all(math.isfinite(x) for x in metrics.values())
    text=(root/'console.log').read_text(errors='replace').split('[Epoch 100] Running test set evaluation (MJX)...')[-1]
    calls=re.findall(r'\[\s*(\d+)/9\]\s+(\S+?)\.\.\.\s+@\d+:',text)
    assert [int(n) for n,_ in calls]==list(range(1,10))*2 and calls[:9]==calls[9:]
    hashes={}
    for k in ['last','best_test']:
        x=log/(k+'_params.pkl')
        assert sha(x)==sha(folder/(m['job']+'_params_'+k+'.pkl'))
        hashes[k]=sha(x)
    assert hashes['last']==prev['checkpoint_sha256']
    t=ds[101]['time']-ds[1]['time']
    info=dict(at=now(),run_id=m['run_id'],epoch=100,training_continued_at=101,post_test_loss=ds[101]['Loss/Train_Total'],
        full_rollout_tasks_per_variant=[task for _,task in calls[:9]],test=metrics,hashes=hashes,
        cycle_1_to_101_seconds=t,e100_to_101_seconds=ds[101]['time']-ds[100]['time'],events_per_hour_at_first_cycle=360000/t,
        formal_completion=False,first_cycle_includes_evaluation_compilation=True)
    write(PUB14/'W2-first-test.json',info)
    print(info)
if __name__=='__main__':capture()
