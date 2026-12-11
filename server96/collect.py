"""Run on the publisher PC. Fetch only sanitized tables, manifests, charts and daily notes."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,io,json,re,subprocess as sp,tarfile,os
KIT=Path(__file__).resolve().parents[1]
BRANCH='codex/server96-original-reproduction'
def git(*args):
    return sp.check_output(['git',*args],cwd=KIT,text=True,encoding='utf-8').strip()
def allowed(n):
    p=PurePosixPath(n)
    if '.part.' in n or not re.fullmatch(r'[a-zA-Z0-9_./-]+',n) or '..' in p.parts or n.startswith('/') or any(s.startswith('.') for s in p.parts):return False
    if n.startswith('daily/'):return bool(re.fullmatch(r'daily/20\d\d-\d\d-\d\d-server96-tracking.md',n))
    if not n.startswith(('reports/r0/','reports/r1/','reports/r2/','reports/diagnostic/','reports/parallel/')) and n not in (
            'reports/status.tsv','reports/dispatch.json','reports/server_queue_exit.json','reports/comparison.tsv','reports/overview.png'):return False
    return p.suffix in ('.tsv','.json','.jsonl','.png','.mp4') or n=='reports/r0/requirements.txt'
def target(n):
    return KIT/('reports/server96/'+n[8:] if n.startswith('reports/') else n)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(n,data):
    if n.endswith(('.png','.mp4')):
        assert data.startswith(b'\x89PNG') if n.endswith('.png') else data[4:8]==b'ftyp'
    else:
        text=data.decode('utf-8')
        assert not re.search(r'(?i)PRIVATE KEY|authorization:|(?:github_pat_|gh[pousr]_)[a-zA-Z0-9_]{20,}|(?:password|token|secret)\s*[:=]|/root/|[a-z]+://\S+@',text),n
        if n.endswith('.json'):json.loads(text)
        if n.endswith('.jsonl'):
            for l in text.splitlines():json.loads(l)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='d54')
    parser.add_argument('--root',default='/root/autodl-tmp/neuralactuator-server96')
    parser.add_argument('--push',action='store_true')
    args=parser.parse_args()
    assert git('branch','--show-current')==BRANCH
    assert re.fullmatch(r'/[a-zA-Z0-9_/-]+',args.root)
    assert not git('diff','--cached','--name-only')
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',args.host]
    prefix='cd '+args.root+' && '
    listing=sp.check_output(ssh+[prefix+'find reports daily -type f -size -25M -exec sha256sum {} +'],text=True,encoding='utf-8')
    changes={}
    for s in listing.splitlines():
        h,n=s.split('  ',1)
        if not allowed(n):continue
        f=target(n)
        assert f.resolve().is_relative_to(KIT) and not f.is_symlink()
        if not f.is_file() or digest(f)!=h:changes[n]=h
    changed=[]
    for i in range(0,len(changes),30):
        keys=list(changes)[i:i+30]
        cmd=prefix+'tar -cf - -- '+' '.join(keys)
        raw=sp.check_output(ssh+[cmd])
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            for m in t:
                assert m.isfile() and m.name in keys and m.size<25*2**20
                path=target(m.name)
                b=t.extractfile(m).read()
                if hashlib.sha256(b).hexdigest()!=changes[m.name]:
                    print('Changed while collecting, defer',m.name)
                    continue
                verify(m.name,b)
                path.parent.mkdir(exist_ok=True,parents=True)
                tmp=path.with_suffix(path.suffix+'.part')
                tmp.write_bytes(b)
                tmp.replace(path)
                changed.append(path.relative_to(KIT).as_posix())
    print('Fetched',len(changed),'files')
    if args.push:
        assert git('remote','get-url','--push','origin').removesuffix('.git') in (
            'https://github.com/kaiwen123-yang/NeuralActuator','git@github.com:kaiwen123-yang/NeuralActuator')
        from report import render
        status=KIT/'reports/server96/STATUS.md'
        summary=render().encode('utf-8')
        verify('STATUS.md',summary)
        status.write_bytes(summary)
        remote=git('ls-remote','--heads','origin',BRANCH).split()[0]
        assert remote==git('rev-parse','HEAD'), 'Review branch divergence before publishing'
        sums={s.split('  ',1)[1]:s.split('  ',1)[0] for s in listing.splitlines()}
        permitted=set()
        for n,h in sums.items():
            if allowed(n) and target(n).is_file() and digest(target(n))==h:
                verify(n,target(n).read_bytes())
                permitted.add(target(n).relative_to(KIT).as_posix())
        permitted.add('reports/server96/STATUS.md')
        paths=sorted(permitted)
        for i in range(0,len(paths),80):git('add','--',*paths[i:i+80])
        staged=git('diff','--cached','--name-only').splitlines()
        assert set(staged)<=set(paths)
        if staged:git('commit','-m','Record D54 verified experiment milestones and Beijing working log')
        if remote!=git('rev-parse','HEAD'):git('push','origin','HEAD:refs/heads/'+BRANCH)
        assert git('ls-remote','--heads','origin',BRANCH).split()[0]==git('rev-parse','HEAD')
        print('Confirmed',git('rev-parse','HEAD'))
if __name__=='__main__':main()
