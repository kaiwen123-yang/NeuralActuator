"""Read-only D54 observation. Run from the project root, using py310/bin/python -B.
No polling, signals, policy changes, trainer imports or recovery writes.
"""
import csv,datetime,json,os,re,subprocess as sp,time
from pathlib import Path
import psutil

ROOT=Path(os.environ.get('NA_ROOT','.')).resolve()
STATE=ROOT/'state'
PUB=ROOT/'reports'
def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}
def table(p):
    if not p.is_file():return []
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def last_lines(path):
    if not path.is_file():return ''
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-65536))
        return f.read().decode(errors='replace')

def inspect():
    gpu={}
    for line in sp.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
        raw,mem=line.split(',',1)
        try:
            pid=int(raw)
            p=psutil.Process(pid)
            if p.name()=='python' and any(Path(v).name.startswith(('train_actuator','evaluate_actuator')) for v in p.cmdline()):
                gpu[Path(p.cwd())]=(pid,int(mem.strip()),'libmujoco.so.3.10.0' in Path('/proc',str(pid),'maps').read_text())
        except (psutil.NoSuchProcess,ProcessLookupError,FileNotFoundError):continue
    result={}
    for path in sorted((STATE/'jobs').glob('*.json')):
        c=path.stem;m=read(path)
        if not m.get('run_id'):continue
        d=ROOT/'runs'/m['run_id'];p=PUB/'r2'/c
        assert d.resolve()==d and d.parent==ROOT/'runs'
        progress=read(p/'progress.json') if read(p/'manifest.json').get('run_id')==m['run_id'] else {}
        if progress.get('at','')<m.get('created_at',''):progress={}
        last=last_lines(d/'console.log')
        terminal=bool(re.search(r'(?m)^Done\.\s*$',last))
        stop='EARLY STOPPING: Target reached!' in last
        exit_info=read(d/'exit.json')
        pid,mib,mjx310=gpu.get(d/'code/NeuralActuator',(None,None,None))
        status=m['status']
        # A final Done is a model-computation marker, not a process success receipt.
        if terminal and status=='training' and pid and not exit_info:status='done_waiting_for_exit'
        if terminal and m.get('training_exit_code') not in (None,0):status='done_with_nonzero_exit'
        trained=re.findall(r'\|\s*(\d+)/(\d+)\s+\[',last)
        recent=table(p/'tests.tsv') if progress.get('test_count') else []
        rows=[row for row in recent if row.get('epoch') and int(row['epoch'])<=progress.get('last_test_epoch',-1)]
        cur=rows[-1] if rows else {}
        result[c]=dict(run_id=m['run_id'],status=status,entry=m['status'],training_exit=m.get('training_exit_code'),
          training_verified=m.get('training_verified'),evaluation_exit=m.get('evaluation_exit_code'),
          pid=pid,process_mib=mib,solver310_mapped=mjx310,done_printed=terminal,early_stop_printed=stop,
          log_age_s=round(time.time()-(d/'console.log').stat().st_mtime,1) if (d/'console.log').exists() else None,
          progress_counter=int(trained[-1][0]) if trained else None,observed_epoch=progress.get('epoch'),
          first_windows=progress.get('first_logged_epoch_per_window'),all_logged_losses_finite=progress.get('all_logged_train_finite'),
          missing_training_events=progress.get('missing_train_events'),test_count=progress.get('test_count'),
          latest_test_epoch=int(cur['epoch']) if cur else None,
          max_deg=float(cur['Test/Max_deg']) if cur else None,grip_mm=float(cur['Test/Grip_mm']) if cur.get('Test/Grip_mm') not in (None,'NA') else None,
          best_full_max_deg=progress.get('best_logged_max_deg'),best_epoch=progress.get('best_logged_test_epoch'))
    tz=datetime.timezone(datetime.timedelta(hours=8))
    return dict(at=datetime.datetime.now(tz).isoformat(timespec='seconds'),jobs=result,
       s1_stage=read(PUB/'parallel/s1-20261212/restart.json').get('stage'),
       dispatch=read(PUB/'parallel/mixing-20261212/feedback.json').get('reason'),
       verified=sum(1 for v in result.values() if v['entry']=='complete' and v['training_verified'] and v['training_exit']==0 and v['evaluation_exit']==0))
if __name__=='__main__':print(json.dumps(inspect(),allow_nan=False,indent=2))
