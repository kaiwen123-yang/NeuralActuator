"""Read the R2-F launch evidence and GPU ownership without importing the trainer."""
from pathlib import Path
import sys, csv, json, subprocess, hashlib, math, datetime as dt
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

def command(*args):
    return subprocess.check_output(args,text=True).strip()

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def main(q,output):
    root=q.parent
    job,=root.glob('NA-R2-free-*')
    assert (q/'order.txt').read_text().strip()=='free' and not (q/'queue.exit').exists()
    src=job/'code/NeuralActuator'
    assert command('git','-C',src,'rev-parse','HEAD')=='3926da3d8631fbe7d7f42ac6f6d116608a001d03'
    assert not command('git','-C',src,'diff','--name-only','HEAD','--','.')
    assert sha(q/'recheck/tasks.tsv')==sha(root/'verified/r1/tasks.tsv')
    assert 'Synchronized GPU matrix multiplication passed' in (q/'free.log').read_text()
    unit='na-r2-free-original.service'
    props=command('systemctl','--user','show',unit,'-p','ControlGroup,MainPID,ActiveState,SubState,NRestarts,MemoryHigh,MemoryMax,MemorySwapMax,RuntimeMaxUSec')
    service=dict(row.split('=',1) for row in props.splitlines())
    cg=Path('/sys/fs/cgroup'+service.pop('ControlGroup'))
    assert cg.name==unit and service['ActiveState']=='active' and service['NRestarts']=='0'
    gpu=command('nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits')
    assert len(gpu.splitlines())==1
    pid,mem=map(int,gpu.split(','))
    assert str(pid) in (cg/'cgroup.procs').read_text().split()
    proc=Path('/proc')/str(pid)
    assert proc.joinpath('cwd').resolve()==src.resolve()
    name='no_load_no_gripper'
    assert (proc/'cmdline').read_bytes().split(b'\0')[1:6]==[b'train_actuator_diffsim.py',b'--train_config',b'configs/no_load_no_gripper.yaml',b'--seed',b'0']
    logdir,=(src/'outputs'/('logs_'+name)).glob('run_*')
    events,=logdir.glob('events.out*')
    train={}
    val={}
    for event in LegacyEventFileLoader(str(events)).Load():
        for v in event.summary.value:
            if v.tag in ('Loss/Train_Total','Loss/Val_Total'):
                assert math.isfinite(v.simple_value)
                (train if v.tag=='Loss/Train_Total' else val)[event.step]=v.simple_value
    assert list(train)==list(range(len(train))) and len(train)>10 and 10 in val
    hashes={}
    for key in ['best_train','best_val']:
        h=sha(src/'outputs'/(name+'_params_'+key+'.pkl'))
        assert h==sha(logdir/(key+'_params.pkl'))
        hashes[key]=h
    with (q/'native-process.tsv').open() as f:
        samples=[r for r in csv.DictReader(f,delimiter='\t') if r['job']==name]
    assert samples
    telemetry={k:dict(min=min(int(r[k]) for r in samples),max=max(int(r[k]) for r in samples),
                      latest=int(samples[-1][k])) for k in ('process_gpu_MiB','rss_MiB','available_ram_MiB','swap_free_MiB')}
    pane=command('tmux','display-message','-pt','na-dev2-free','#{session_name} #{session_attached} #{pane_current_command} #{pane_dead}')
    assert pane=='na-dev2-free 0 tail 0'
    audit=json.loads((job/'raw_audit/summary.json').read_text())
    meta=dict(at=dt.datetime.now().astimezone().isoformat(timespec='seconds'),run=job.name,queue=q.name,
              stage='R2-F',current=name,waiting='no_load_with_gripper',seed=0,batch=16,rollout=128,
              source=command('git','-C',src,'rev-parse','HEAD'),tmux=pane,service=service,
              pid=pid,queue_pid=int((q/'queue.pid').read_text()),gpu_processes=1,gpu_process_MiB=mem,
              job_samples=len(samples),telemetry=telemetry,latest_gpu=(q/'free-gpu.csv').read_text().splitlines()[-1],
              cgroup_events={k:int(x) for k,x in (line.split() for line in (cg/'memory.events').read_text().splitlines())},
              cgroup_peak_bytes=int((cg/'memory.peak').read_text()),files_hashed=audit['local_files_hashed'],
              configs={k:sha(src/'configs'/(k+'.yaml')) for k in (name,'no_load_with_gripper')},
              training_sha256=sha(src/'train_actuator_diffsim.py'),r1_tasks_sha256=sha(q/'recheck/tasks.tsv'),
              observed_train_events=len(train),last_zero_epoch=max(train),last_train_loss=train[max(train)],
              start_train_loss=train[0],validation=val,checkpoint_hashes_at_observation=hashes)
    assert not any(meta['cgroup_events'][k] for k in ['oom','oom_kill']) and meta['files_hashed']==485
    with output.open('x') as f:json.dump(meta,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(meta,indent=2))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    main(*(Path(x).resolve() for x in sys.argv[1:]))
