"""Session-bound, per-process GPU and host memory telemetry. Do not export other processes."""
import os, time, sys, csv, subprocess
from pathlib import Path
from datetime import datetime, timezone, timedelta
import psutil
pid=int(sys.argv[1]); parent=psutil.Process(pid)
r=Path(sys.argv[2]).resolve()
assert str(r) in parent.cmdline() and any(a.endswith('offline/serial.sh') for a in parent.cmdline())
with (r/'native-process.tsv').open('x',buffering=1) as f:
    w=csv.writer(f,delimiter='\t',lineterminator='\n')
    w.writerow(['time','job','process_gpu_MiB','rss_MiB','available_ram_MiB','swap_free_MiB'])
    while parent.is_running():
        try:
            children={x.pid:x for x in parent.children(recursive=True)}
            cmd=['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits']
            rows=subprocess.check_output(cmd,text=True).strip().splitlines()
            for line in rows:
                p,used=line.split(', ')
                if int(p) not in children or not used.isdigit():continue
                proc=children[int(p)]; args=proc.cmdline()
                job=Path(next((x for x in args if x.endswith('.yaml')),next((x for x in args if x.endswith('.py')),'runtime'))).stem
                w.writerow([datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),job,int(used),
                            proc.memory_info().rss//2**20,psutil.virtual_memory().available//2**20,psutil.swap_memory().free//2**20])
        except (psutil.NoSuchProcess,psutil.ZombieProcess,subprocess.CalledProcessError):pass
        time.sleep(2)
