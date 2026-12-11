"""Compare archived file identities and check any extra test-detail export without writing there."""
import csv, json, sys
from datetime import datetime,timezone,timedelta
from pathlib import Path
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from release_eval import digest,save
from compare_runs import read,j,OUT,F21

def verify(run,work):
    old=work/'forensics/protected-before.json'
    new=work/'forensics/protected-after.json'
    before={x[0]:x[1:] for x in j(old)}
    after={x[0]:x[1:] for x in j(new)}
    original=run.parent/'NA-S1-20261210-2203/forensics/protected-after.json'
    assert digest(original)==digest(old)
    same=sum(after.get(k)==row for k,row in before.items())
    assert same==len(before)==1737
    added=[]
    for name in sorted(set(after)-set(before)):
        f=run/name
        size,ns,h=after[name]
        assert digest(f)==h
        item=dict(path=name,bytes=size,mtime=datetime.fromtimestamp(ns/1e9,timezone(timedelta(hours=8))).isoformat(),
                  sha256=h,creator=None,used_for_acceptance=False)
        if name=='NA-R2-weight-spWRrjM9/test_detail.tsv':
            path,=(f.parent/'code/NeuralActuator/outputs/logs_weight_all').glob('run_*/events.out.tfevents.*')
            assert digest(path)==j(F21/'evidence/r2_incident.json')['source_sha256']['TensorBoard_events']
            events={}
            for event in LegacyEventFileLoader(str(path)).Load():
                if event.HasField('summary'):
                    for v in event.summary.value:
                        if not v.HasField('simple_value'):continue
                        series=events.setdefault(event.step,{})
                        series[v.tag]=float(v.simple_value)
                        if v.tag=='Loss/Train_Total':series['time']=event.wall_time
            rows=read(f)
            assert [int(r['epoch']) for r in rows]==sorted(step for step,raw in events.items() if 'Test/Max_deg' in raw)
            count=0
            for row in rows:
                e=int(row['epoch'])
                assert int(row['window'])==128 and e<2000
                for k,v in row.items():
                    if k in ('epoch','window'):continue
                    assert float(v)==events[e][k],(e,k)
                    count+=1
            item.update(rows=len(rows),columns=len(rows[0]),matching_event_fields=count,
                        first_epoch=int(rows[0]['epoch']),last_epoch=int(rows[-1]['epoch']),
                        scalar_stream_sha256=digest(path))
        added.append(item)
    data=dict(prior_sha256=digest(old),post_sha256=digest(new),prior=len(before),post=len(after),
              same_size_mtime_and_sha256=same,changes_to_old_files=0,additional_files=added,
              exclusions=['.git','__pycache__'])
    save(OUT/'materials/protection.json',data)
    print(data)

if __name__=='__main__':
    verify(*(Path(p).resolve() for p in sys.argv[1:]))
