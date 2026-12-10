"""Run with Windows Python. Relay the reviewed Linux branch through the existing gh login.
No token, device identifier, raw logs, dataset or checkpoint crosses into a Git commit here.
"""
from pathlib import Path
import subprocess, json, sys, re, time
repo='kaiwen123-yang/NeuralActuator'
url='https://github.com/'+repo+'.git'
branch='codex/dev2-native-20261210'
ref='refs/heads/'+branch
platform='dev2-ubuntu-lan:research/NeuralActuator'
seed='3554a8920aab04fd163617612570aa161c795651'
def run(*cmd):
    return subprocess.check_output(cmd,text=True,encoding='utf8').strip()
def git(*args):return run('git','-C',str(cache),*args)
def api(path):return json.loads(run('gh','api',f'repos/{repo}/'+path))
def verify(head):
    assert api('git/ref/heads/'+branch)['object']['sha']==head
    data=api(f'git/trees/{head}?recursive=1')
    assert not data['truncated']
    remote={x['path']:(x['sha'],x['mode']) for x in data['tree'] if x['type']=='blob'}
    local={line.split('\t',1)[1]:(line.split()[2],line.split()[0]) for line in git('-c','core.quotepath=false','ls-tree','-r',head).splitlines()}
    assert local==remote,'Remote tree mismatch'
    print('VERIFIED',repo,branch,head,len(local),'blobs,',sum(k.startswith('reports/dev2/') for k in local),'new-platform report files')
def publish():
    if not cache.exists():run('git','init','--bare','-q',str(cache))
    assert git('rev-parse','--is-bare-repository')=='true'
    git('fetch','--no-tags',platform,ref+':'+ref)
    head=git('rev-parse',ref)
    git('merge-base','--is-ancestor',seed,head)
    changes=git('diff','--name-only',seed,head).splitlines()
    for k in changes:
        assert k.startswith(('reports/dev2/','native/')) or re.fullmatch(r'daily/\d{4}-\d\d-\d\d.md',k) or k in {'README.md','CODEX_START.md','WSL.md','NeuralActuator_PiPER_H.md','offline/README.md','offline/remaining.py','offline/final_tables.py','offline/test_stages.py'},k
        assert Path(k).suffix in {'.tsv','.md','.json','.txt','.py','.sh','.png','.mp4','.diff','.patch','.sha256'},k
        assert int(git('cat-file','-s',head+':'+k))<40_000_000,k
        if Path(k).suffix in {'.json','.md','.txt','.tsv','.diff','.patch','.py','.sh','.sha256'}:
            s=git('show',head+':'+k)
            assert not re.search(r'/home/[A-Za-z_][A-Za-z0-9_.-]*/|GPU-[a-f0-9]{8}-|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY|https://[^/\s]+:[^/\s]+@',s,re.I),k
    for attempt in range(4):
        try:
            cur=git('ls-remote',url,ref).split()
            if cur:
                if cur[0]==head:break
                git('merge-base','--is-ancestor',cur[0],head)
            git('-c','credential.helper=','-c','credential.helper=!gh auth git-credential',
                '-c','http.version=HTTP/1.1','-c','http.postBuffer=67108864','push',url,head+':'+ref)
            break
        except subprocess.CalledProcessError:
            if attempt==3:raise
            time.sleep(2+attempt*2)
    verify(head)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    cache=Path(sys.argv[1]).resolve()
    if len(sys.argv)>2 and sys.argv[2]=='verify':verify(git('rev-parse',ref))
    else:publish()
