"""One SSH session. Publish on inotify events only. No background schedule or polling."""
from pathlib import Path
import subprocess as sp,json,sys
KIT=Path(__file__).resolve().parents[1]
def main():
    command='cd /root/autodl-tmp/neuralactuator-server96 && exec py310/bin/python -B -u project/server96/signals96.py'
    proc=sp.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','d54',command],
                  stdout=sp.PIPE,stdin=sp.DEVNULL,cwd=KIT,text=True,encoding='utf-8')
    previous=None
    try:
        for line in proc.stdout:
            event=json.loads(line)
            assert event['event'] in ('state_change','training_progress','queue_exit')
            if event==previous:continue
            previous=event
            print(event,flush=True)
            r=sp.run([sys.executable,'-B','server96/collect.py','--push'],cwd=KIT)
            print('collection and publication exit',r.returncode,flush=True)
            if event['end']:break
    finally:
        proc.stdout.close()
    raise SystemExit(proc.wait())
if __name__=='__main__':main()
