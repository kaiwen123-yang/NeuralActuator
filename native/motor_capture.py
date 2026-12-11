"""Capture one immutable R2-M set. Final and periodic 'last' have different filenames."""
import datetime as dt
import tempfile
import sys
import re
from pathlib import Path
from motor_xi_cpu import CFG, save, sha, stamp
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def when(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='milliseconds')

def capture(root, final=False):
    job, = root.glob('NA-R2-motor-*')
    queue, = root.glob('motor-queue-*')
    src = job/'code/NeuralActuator'
    out = src/'outputs'
    logdir, = (out/'logs_motor_condition').glob('run_*')
    assert (queue/'order.txt').read_text().strip() == 'motor'
    assert sha(src/'configs/motor_condition.yaml') == CFG
    if final:
        assert (queue/'queue.exit').read_text().strip() == '0'
        assert (job/'produced.sha256').is_file()
    else:
        assert not (queue/'queue.exit').exists() and not (job/'produced.sha256').exists()
    snap = Path(tempfile.mkdtemp(dir=root, prefix='R2M-XI-'+stamp()[:19].replace('-','').replace('T','-').replace(':','')+'-'))
    print(snap, flush=True)
    (snap/'weights').mkdir()
    cap = dict(snapshot=snap.name, run=job.name, queue=queue.name, started=stamp(),
               stage='terminal' if final else 'periodic', files={})
    files = {}
    for k in ('best_train', 'best_test', 'last'):
        stem = 'motor_condition_params' + ('' if final and k=='last' else '_'+k)
        srcfile = out/(stem+'.pkl')
        twin = logdir/(k+'_params.pkl')
        dst = snap/'weights'/srcfile.name
        files[k] = (srcfile, twin, srcfile.stat().st_mtime_ns, twin.stat().st_mtime_ns)
        with dst.open('xb') as f:
            f.write(srcfile.read_bytes())
        dst.chmod(0o444)
    for k, (p, twin, ns, ns2) in files.items():
        dst = snap/'weights'/p.name
        assert sha(dst)==sha(twin)==sha(p)
        assert p.stat().st_mtime_ns==ns and twin.stat().st_mtime_ns==ns2
        cap['files'][k] = dict(file=p.name, bytes=dst.stat().st_size, sha256=sha(dst),
                               source_modified=when(ns/1e9), dual_source_match=True, copy_verified=True)
    cap['read_verified']=stamp()
    if final:
        cap['periodic_last_sha256']=sha(out/'motor_condition_params_last.pkl')
    save(snap/'capture.json', cap)
    console = (job/'train.log').read_text(errors='replace')
    periodic = [int(x) for x in re.findall(r'\[Epoch (\d+)\] Last checkpoint saved', console)]
    tb = EventAccumulator(str(logdir), size_guidance={'scalars':0}).Reload()
    meta = {}
    for k,(p,twin,ns,_) in files.items():
        tag = 'Condition/Test_Accuracy_J3' if k=='best_test' else 'Loss/Train_Total'
        times = [e for e in tb.Scalars(tag) if e.wall_time<=ns/1e9+.001]
        if k=='last':
            event=times[-1] if final else next(e for e in times if e.step==periodic[-1])
        else:
            event=(min if k=='best_train' else max)(times,key=lambda e:e.value)
        assert abs(ns/1e9-event.wall_time)<(900 if final and k=='last' else 30), (k,event,ns)
        meta[k]=dict(inferred_zero_based_epoch=event.step, event=tag, value=event.value,
                     recorded=when(event.wall_time), mtime_minus_event_s=round(ns/1e9-event.wall_time,4))
    save(snap/'epoch-mapping.json', meta)
    return snap

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('Use a single R1 root to take a periodic snapshot, assertions required')
    capture(Path(sys.argv[1]).resolve())
