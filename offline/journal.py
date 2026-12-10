"""File-event companion to ONE existing queue. No scheduler, timeouts or polling."""
from pathlib import Path
import os,sys,ctypes,struct,select,subprocess,shutil,re,json,tempfile,traceback,hashlib
from datetime import datetime,timezone,timedelta
from inventory import KIT,git,save
from eval_chain import JOBS
from verify_remote import verify,remote_head

CN=timezone(timedelta(hours=8))
REMOTE='git@github.com:kaiwen123-yang/NeuralActuator.git'
EXPLAIN={'weight':'OMX 载荷首训及微调','sensor':'OMX 六向测力','free':'OMX 两种空载',
         'motor':'OMX 第 3 轴工况','so101':'SO-101 六任务','franka':'Franka 五载荷',
         'subsets':'OMX 举持与抓放子集','so101_extended':'SO-101 十任务扩展'}
SAFE=re.compile(r'^[a-zA-Z0-9_.-]+$')
def check_tree(folder):
    files=[]
    for f in sorted(folder.rglob('*')):
        assert not f.is_symlink(),f
        if f.is_dir():continue
        rel=f.relative_to(folder)
        assert all(SAFE.fullmatch(s) and s not in ('.','..') for s in rel.parts)
        assert f.suffix in {'.json','.tsv','.md','.png'} and f.stat().st_size<15_000_000,rel
        if f.suffix=='.png':
            assert f.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
        else:
            text=f.read_text()
            assert not re.search(r'/home/|/mnt/|LAPTOP-|GPU-[a-f0-9]{8}-|gh[pousr]_[a-zA-Z0-9]{20}|password=|Authorization:|api_key=',text,re.I),rel
        files.append(rel)
    return files
def run(cmd):
    print(' '.join(map(str,cmd)),flush=True)
    subprocess.run(cmd,cwd=KIT,check=True)
def deliver(tag,body,folder=None):
    """Publish only generated artifacts and the matching daily entry on an unchanged main checkout."""
    assert SAFE.fullmatch(tag) and '..' not in tag
    files=check_tree(folder) if folder is not None else []
    assert not re.search(r'/home/|/mnt/|LAPTOP-|GPU-[a-f0-9]{8}-|gh[pousr]_[a-zA-Z0-9]{20}|password=|Authorization:',body,re.I)
    now=datetime.now(CN)
    date=now.date().isoformat()
    assert git(KIT,'branch','--show-current')=='main'
    assert git(KIT,'remote','get-url','--push','origin')=='https://github.com/kaiwen123-yang/NeuralActuator.git'
    assert not git(KIT,'status','--porcelain'), 'Working tree has changes. Keep pending receipt locally.'
    initial=git(KIT,'rev-parse','HEAD')
    assert remote_head()==initial
    daily=KIT/'daily'/f'{date}.md'
    assert not daily.is_symlink() and daily.resolve().parent==KIT/'daily'
    note=daily.read_text() if daily.exists() else f'# {date} · NeuralActuator 离线实验\n'
    if '<!-- '+tag+' -->' in note:return
    target=KIT/'reports/phase1/results'/tag
    assert target.resolve().is_relative_to(KIT) and not target.exists()
    include=[str(daily.relative_to(KIT))]
    for rel in files:
        dst=target/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(folder/rel,dst)
        include.append(str(dst.relative_to(KIT)))
    note+=f'\n<!-- {tag} -->\n## {now:%H:%M} · {tag}\n\n{body}\n'
    if files: note+=f'\n[本次指标与证据](../reports/phase1/results/{tag}/)\n'
    daily.write_text(note)
    assert git(KIT,'rev-parse','HEAD')==initial
    run(['git','add','--',*include])
    assert set(git(KIT,'diff','--cached','--name-only').splitlines())==set(include)
    run(['git','commit','--only','-m',f'Record NeuralActuator {tag} on {date}','--',*include])
    assert git(KIT,'rev-parse','HEAD^')==initial
    publish_commit(initial,git(KIT,'rev-parse','HEAD'))

def publish_commit(initial,commit):
    # Retry only the exact generated commit. A concurrent update is never overwritten.
    for attempt in range(4):
        current=remote_head()
        if current==commit:break
        if current!=initial:raise RuntimeError('Remote main moved. Local commit retained.')
        if git(KIT,'rev-parse','HEAD')!=commit:raise RuntimeError('Local branch changed.')
        ssh=['git','-c','core.sshCommand=ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10','push',REMOTE]
        cmd=['git','push','https://github.com/kaiwen123-yang/NeuralActuator.git'] if attempt==2 else ssh
        try:
            run(cmd+[commit+':refs/heads/main'])
            break
        except subprocess.CalledProcessError:
            if attempt==3 and remote_head()!=commit:raise
    for i in range(3):
        try:
            verify()
            break
        except (subprocess.CalledProcessError,AssertionError):
            if i==2:raise
    try:run(['git','fetch','--no-tags','origin','main'])
    except subprocess.CalledProcessError:print('Tracking ref refresh failed after remote content verification.')

def issue(base,tag,body,folder=None):
    receipts=base/'receipts'
    receipts.mkdir(exist_ok=True)
    path=receipts/(tag+'.md')
    if path.exists():return
    path.write_text(body+'\n')
    try:
        deliver(tag,body,folder)
        (receipts/(tag+'.verified')).write_text(git(KIT,'rev-parse','HEAD')+'\n')
    except Exception:
        # Never reset or stage somebody else's work, retry by inspecting the retained receipt.
        (receipts/(tag+'.failed')).write_text(traceback.format_exc())
        traceback.print_exc()

def daily_on_output(base,stage,chain,job,step,loss):
    """First real epoch record of a new workday only. Existing hand-written entries are retained."""
    assert chain in JOBS and job in JOBS[chain] and 0<=step and 0<=loss<float('inf')
    date=datetime.now(CN).date().isoformat()
    if (KIT/'daily'/f'{date}.md').is_file():return
    title='原版从头训练与微调' if stage=='R2' else '去重并对齐标签的独立训练'
    body=(f'{stage}（{title}）的 {chain} 链用于{EXPLAIN[chain]}。当前训练项为 {job}。'
          f'当日本次实际日志写出处于第 {step} 轮，批次总损失为 {loss:.5g}。'
          '该数字为训练事件，整链验收仍待完成。继续使用本机 GPU 和既定早停条件，保留本地原始日志和模型。'
          '未开展实机实验。链结束时单列实际检查点、测试与失败记录。')
    issue(base,stage+'-'+date+'-'+job,body)

def extract(text):
    return [(int(n),float(v)) for n,v in re.findall(r'Epoch (\d+): Loss=([0-9]+(?:\.[0-9]+)?) ',text)]

def completed(q,chain):
    from progress import snapshot
    run,=q.parent.glob('NA-R2-'+chain+'-*')
    receipt,=run.glob('evaluated-*/complete.json')
    root=receipt.parent
    entries=json.loads((root/'checkpoints.json').read_text())
    assert {e['job'] for e in entries}==set(JOBS[chain])
    folder=q/'export'/chain
    folder.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(root/'checkpoints.json',folder/'checkpoints.json')
    desc=[]
    for e in entries:
        name=e['job'];variant=e['variant']
        assert name in JOBS[chain] and variant in ('raw','ema')
        data=root/name/variant
        sub=folder/name/variant
        sub.mkdir(exist_ok=True,parents=True)
        for pat in ('*.tsv','*_eval.json'):
            for f in data.glob(pat):shutil.copyfile(f,sub/f.name)
        if variant=='raw':
            snapshot(q,chain,name,folder/name/'training')
            stats=json.loads((folder/name/'training/progress.json').read_text())
            desc.append(f"- {name} 完成 {stats['observed_updates']} 个有记录的训练轮次，按 {e['selection']} 选取检查点并复核 {e['tasks']} 条任务。")
    tag='R2-'+chain
    body=f'R2（原配置训练）的 {chain} 链用于{EXPLAIN[chain]}。原作者脚本已正常退出，文件 SHA-256 和各轨迹指标通过检查。\n\n'+'\n'.join(desc)
    body+='\n\n测试集参与原版选模。继续按依赖执行剩余训练与独立对照，最终逐表比较时保留该限制。'
    issue(q,tag,body,folder)
def watch(q,pid):
    """Wake up only on writes under the queue directory or when its own shell exits."""
    import ctypes as c
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert any(a.endswith(b'offline/serial.sh') for a in cmd) and os.fsencode(q.parent) in cmd
    libc=c.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC)
    if hasattr(os,'pidfd_open'):
        pidfd=os.pidfd_open(pid)
    else:
        # Conda's Python was built with older Linux headers.
        assert os.uname().machine=='x86_64'
        pidfd=libc.syscall(434,pid,0)
    assert fd>=0 and pidfd>=0
    assert libc.inotify_add_watch(fd,os.fsencode(q),2|8|128|256)>=0
    jobs={};offsets={};buf={}
    for chain in JOBS:
        log=q/(chain+'.log')
        if log.exists():
            matches=re.findall(rb'^Training ([A-Za-z0-9_]+)$',log.read_bytes(),re.M)
            jobs[chain]=matches[-1].decode() if matches else JOBS[chain][0]
            offsets[chain]=log.stat().st_size
    seen=set()
    def sync():
        for line in (q/'events.tsv').read_text().splitlines():
            if line in seen:continue
            cols=line.split('\t')
            if len(cols)!=3:continue
            dt,chain,result=cols;seen.add(line)
            if chain in JOBS and result=='evaluated':
                try:completed(q,chain)
                except Exception:traceback.print_exc()
            if (chain in JOBS and ('fail' in result or 'required' in result)) or (chain=='queue' and result!='exit=0'):
                assert re.fullmatch(r'[a-z0-9_=]+',result)
                issue(q,'R2-'+chain+'-halt',f'R2 原版训练或复核在 {chain} 阶段中止，状态为 {result}。保留本地原始错误、参数和训练日志，暂停后续依赖。需要核对首个错误后再继续，不报告未生成的成绩。')
    sync()
    print('Attached to the active training output',q.name,flush=True)
    try:
        while True:
            ready,_,_=select.select([fd,pidfd],[],[])
            if pidfd in ready:
                sync();return
            blob=os.read(fd,65536);pos=0;names=set()
            while pos<len(blob):
                _,_,_,n=struct.unpack_from('iIII',blob,pos);pos+=16
                names.add(blob[pos:pos+n].split(b'\0')[0].decode());pos+=n
            if 'events.tsv' in names:sync()
            for name in names:
                k=name.removesuffix('.log')
                if k not in JOBS or name!=k+'.log':continue
                with (q/name).open('rb') as file:
                    file.seek(offsets.get(k,0));chunk=file.read();offsets[k]=file.tell()
                new=buf.get(k,b'')+chunk
                lines=new.split(b'\n');buf[k]=lines.pop()[-4096:]
                for line in lines:
                    if re.fullmatch(rb'Training [a-z0-9_]+',line):jobs[k]=line.split()[-1].decode()
                    for step,value in extract(line.decode(errors='replace')):
                        daily_on_output(q,'R2',k,jobs.get(k,JOBS[k][0]),step,value)
    finally:
        os.close(fd);os.close(pidfd)
if __name__=='__main__':watch(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
