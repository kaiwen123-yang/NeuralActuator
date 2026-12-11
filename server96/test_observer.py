"""Isolated filesystem event tests, with no GPU or training and no access to live state."""
from pathlib import Path
import os,sys,tempfile,subprocess as sp,shutil,json
here=Path(__file__).resolve().parent
def check():
    with tempfile.TemporaryDirectory(prefix='observer-unit-') as temp:
        root=Path(temp)
        for folder in ('reports/r0','state/jobs','daily'):
            (root/folder).mkdir(parents=True)
        shutil.copyfile(here.parent/'reports/server96/r0/jobs.json',root/'reports/r0/jobs.json')
        env=dict(os.environ,NA_ROOT=str(root),PYTHONDONTWRITEBYTECODE='1')
        with sp.Popen([sys.executable,'-u',here/'watch.py'],env=env,stdout=sp.PIPE,text=True) as proc:
            assert proc.stdout.readline()
            assert (root/'reports/status.tsv').read_text().count('\n')==16
            with sp.Popen([sys.executable,'-u',here/'signals96.py'],env=env,stdout=sp.PIPE,text=True) as sub:
                assert not json.loads(sub.stdout.readline())['end']
                (root/'state/queue.exit').write_text('2\n')
                last=json.loads(sub.stdout.readline())
                assert last['end'] and last['event']=='queue_exit'
                assert sub.wait(timeout=10)==0
            assert proc.wait(timeout=10)==0
        assert len(list((root/'daily').glob('*.md')))==1
        assert not (root/'reports/server_queue_exit.json').exists()
        print('Observer, daily document and event-only subscription tests passed')
if __name__=='__main__':check()
