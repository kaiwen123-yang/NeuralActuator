"""Companion to the current WSL process. No trainer start, restart, or system schedule.

Run on Windows, with --publish only for the named NeuralActuator branch. The
companion cannot send weights, camera images, videos, configs or raw records.
"""
import argparse, datetime, json, os, re, subprocess, time, traceback, hashlib, sys
from pathlib import Path
from contextlib import contextmanager
import msvcrt

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
ROOT=REPO.parent/'private02'
DEST=REPO.parent/'deliverables02'
REPORT=REPO/'reports/piper5080-r2'
BRANCH='codex/piper-h-5080'
REMOTE='https://github.com/kaiwen123-yang/NeuralActuator.git'
MODES={'fixed':'circle_cw_05','moving':'pick_empty_08'}
SPECIAL=(100,500,1000,2000,5000,10000,20000,30000)
def check(b,why):
    if not b:raise RuntimeError(why)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,o):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n',encoding='utf8')
    os.replace(tmp,p)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def wsl_path(p):
    p=p.resolve()
    return '/mnt/'+p.drive[0].lower()+'/'+p.relative_to(p.anchor).as_posix()
def cli(*cmd):
    print(now(),cmd,flush=True)
    return subprocess.run(cmd,cwd=REPO,stdin=subprocess.DEVNULL,check=True)
def linux(*argv):
    cli("wsl.exe","-d","Ubuntu-22.04","--cd",wsl_path(HERE),"--","bash","local.sh",args.data,*map(str,argv))
def git(*argv):
    return subprocess.check_output(["git","-C",str(REPO),*argv],stdin=subprocess.DEVNULL,timeout=120).decode('utf8').strip()
def checked_branch():
    check(git('branch','--show-current')==BRANCH and git('remote','get-url','--push','origin')==REMOTE,'checkout changed')
    check(not git('status','--porcelain','--','piper5080','native'),'program has local changes')
    check(git('rev-parse','HEAD:piper5080')==tree,'reviewed controller code changed')
def remote_head():
    for protocol in ('HTTP/2','HTTP/1.1'):
        try:
            line=git('-c','http.version='+protocol,'ls-remote','origin','refs/heads/'+BRANCH)
            check(len(line.split())==2 and line.split()[1]=='refs/heads/'+BRANCH,'unknown branch')
            return line.split()[0]
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if protocol=='HTTP/1.1':raise

def push_verified(local,base):
    for protocol in ('HTTP/2','HTTP/1.1'):
        checked_branch()
        check(git('rev-parse','HEAD')==local,'head changed')
        tip=remote_head()
        if tip==local:return
        check(tip==base and git('rev-parse',local+'^')==base,'unrelated remote or local advance')
        try:
            git('-c','http.version='+protocol,'push','origin',local+':refs/heads/'+BRANCH)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            print(now(),'checking publication after interrupted transport',protocol,flush=True)
        tip=remote_head()
        if tip==local:return
        check(tip==base,'remote changed during transmission')
    raise RuntimeError('no confirmed publication')

def publish(dirs,reason):
    if not args.publish:return
    checked_branch()
    remote=remote_head()
    current=git('rev-parse','HEAD')
    if current!=remote:
        # The only permissible retry is a single unpushed result commit of this companion.
        check(git('rev-parse','HEAD^')==remote and last.get('own_commit')==current,'unrelated local changes or remote advance')
        push_verified(current,remote)
        remote=current
    names=[]
    for dirname in dirs:
        allowed={'progress':['README.md','learning.png','tests.tsv','status.json','loss.tsv'],
                 'snapshot':['README.md','by_method.tsv','by_trial.tsv','checkpoint.json','fixed_scores.json','moving_scores.json','history.tsv'],
                 'final':['README.md','status.json','fixed_best_test.json','moving_best_test.json','fixed_best_val.json','moving_best_val.json']}
        kind=dirname if dirname in ('progress','final') else 'snapshot'
        check(kind!='snapshot' or re.fullmatch(r'e[0-9]{6}',dirname),'snapshot name')
        if kind in ('snapshot','final'):
            allowed[kind].extend(['windows.md','windows.tsv','windows_by_trial.tsv'])
        for name in allowed[kind]:
            path=REPORT/dirname/name
            check(path.is_file() and path.resolve().parent.parent==REPORT and path.stat().st_size<5000000,'invalid output')
            if name=='learning.png':
                check(path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'),'chart')
            else:
                s=path.read_text(encoding="utf8")
                check(not re.search(r'[/\\]home[/\\]|[/\\]Users[/\\]|PRIVATE KEY|github_pat_|gh[pousr]_[\w-]{20,}|piper-p3a-|ssh-|https?://[^/ ]+@',s,re.I),'private content')
                if name.endswith('.json'):json.loads(s)
            names.append(path.relative_to(REPO).as_posix())
    check(not git('diff','--cached','--name-only'),'occupied index')
    git('add','--',*names)
    if git('diff','--cached','--name-only','--',*names):
        git('diff','--cached','--check','--',*names)
        git('commit','--only','-m','PiPER H 5080: '+reason,'--',*names)
    local=git('rev-parse','HEAD')
    last['own_commit']=local
    write(receipt,last)
    checked_branch()
    push_verified(local,remote)
    print(now(),'published and verified',local,flush=True)

def render(name,tag,e):
    key=MODES[name]
    file=DEST/f'{key}_{tag}_e{e:06d}.json'
    if not file.exists():
        linux('render',args.run,key,tag,e)
    receipt=read(file)
    movie=file.with_suffix('.mp4')
    check(movie.is_file() and hashlib.sha256(movie.read_bytes()).hexdigest()==receipt['sha256'],'video verification')

def finalize(points):
    finals=REPORT/'final'
    finals.mkdir(exist_ok=True)
    for n in MODES:
        e=read(run/n/'best_test.json')['epoch']
        render(n,'best_test',e)
    result_dir=run/'ending_cpu'
    if not result_dir.exists():
        linux('rescore',args.run,'ending_cpu','best_test','best_val')
    for n in MODES:
        for tag in ('best_test','best_val'):
            v=read(result_dir/f'{n}_{tag}.json')
            check(v['checkpoint_sha256']==hashlib.sha256((run/n/(tag+'.pkl')).read_bytes()).hexdigest(),'final checksum')
            write(finals/f'{n}_{tag}.json',v)
    linux('prefix',args.run,'best')
    write(finals/'status.json',points)
    md=['# PiPER H · 训练终点','','[七个时间窗口与逐轴对照](windows.md)','',
        '下表使用 5080 上按原版测试准则保存的 RAW 参数。达到预算也会产生终点，是否满足误差阈值见单独列。逐段计分，测试集参与选模。','',
        '| 组 | 最后轮 | 终止原因 | 选模轮 | 最优记录的六轴均值 | 单指 | 该记录达标 |',
        '|---|---:|---|---:|---:|---:|---|']
    for n in MODES:
        f=points[n];b=read(run/n/'best_test.json');v=b['scores']['segmented']
        a=read(run/n/('test_%06d.json'%b['epoch']))['pass_all']
        md.append(f"| {n} | {f['epoch']} | {f['reason']} | {b['epoch']} | {v['mean_arm_deg']:.6f}° | {v['mae'][6]:.6f} mm | {a} |")
    md.extend(['','各组 best_test 与 best_val 的 RAW 和 EMA 复算结果来自 CPU，独立保存，不替换 GPU 数值。视频本机留存。',''])
    (finals/'README.md').write_text('\n'.join(md),encoding='utf8')

def inspect():
    status={n:read(run/n/'status.json') for n in MODES}
    finish={n:read(run/n/'finish.json') for n in MODES if (run/n/'finish.json').exists()}
    completed=len(finish)==2
    latest={n:int(s['epoch'])//100*100 for n,s in status.items()}
    code=int(exit_file.read_text().strip()) if exit_file.exists() and exit_file.read_text().strip() else None
    if not all(latest.values()):return False
    changed=last.get('latest')!=latest or (completed and not last.get('finished')) or (code is not None and last.get('exit')!=code)
    if changed:
        dirs=['progress']
        ready=[]
        for ep in SPECIAL:
            tag=f'at_{ep:06d}'
            if ep in last.get('archived',[]) or not all(latest[n]>=ep and (run/n/(tag+'.npz')).exists() for n in MODES):
                continue
            if ep in (100,500,1000,2000,5000,10000,20000,30000):
                for n in MODES:render(n,tag,ep)
            linux('snapshot',args.run,ep)
            linux('prefix',args.run,ep)
            dirs.append(f'e{ep:06d}')
            ready.append(ep)
        if completed and not last.get('finished'):
            finalize(finish)
            dirs.append('final')
        linux('dashboard',args.run)
        last['latest']=latest
        last['finished']=completed
        last['exit']=code
        last['archived']=sorted(set(last.get('archived',[])+ready))
        last['updated']=now()
        pending=sorted(set(last.get('pending',[])+dirs))
        last['pending']=pending
        write(receipt,last)
    target=max(latest.values())
    due=(target>=last.get('posted',0)+1000 or len(last.get('pending',[]))>1 or code is not None or completed)
    if due and last.get('pending'):
        publish(last['pending'],f"track fixed {latest['fixed']} and moving {latest['moving']}" + (' final' if completed else ''))
        last['posted']=target
        last['pending']=[]
        write(receipt,last)
    return code is not None or completed
def main():
    global args,run,receipt,exit_file,last,tree
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data',help="WSL path to v2 dataset")
    ap.add_argument('--run',default='primary02')
    ap.add_argument('--log',default='fit02')
    ap.add_argument('--publish',action='store_true')
    ap.add_argument('--once',action='store_true')
    args=ap.parse_args()
    check(args.run.isidentifier() and args.log.isidentifier(),'unexpected job ID')
    os.environ['GIT_TERMINAL_PROMPT']='0'
    run=ROOT/args.run
    receipt=run/'companion.json'
    exit_file=ROOT/(args.log+'.exit')
    tree=git('rev-parse','HEAD:piper5080')
    lock=(run/'companion.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    last=read(receipt) if receipt.exists() else dict(posted=0)
    if args.publish:checked_branch()
    if not args.publish:
        linux('dashboard',args.run)
        return
    print(now(),'running companion for',args.run,'publishing',args.publish,flush=True)
    failures=0
    while not (run/'END_COMPANION').exists():
        try:
            if inspect() or args.once:break
            failures=0
        except Exception:
            traceback.print_exc()
            failures+=1
            if args.once or failures>=3:raise
        # Local file consumer only, bounded by the lifetime of this training job.
        # No restart, scheduler, or system power changes.
        time.sleep(20 if failures==0 else 60)
    print(now(),'end companion',last,flush=True)

if __name__=='__main__':main()
