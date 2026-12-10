"""Scan all previous project source, documents, media and saved run logs at bounded offsets."""
import ast, csv, hashlib, io, json, os, re, subprocess, sys
from pathlib import Path
from datetime import datetime,timezone,timedelta
from PIL import Image
kit=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(kit/'offline'))
from inventory import save,tab
def sha(b):return hashlib.sha256(b).hexdigest()
def inspect(r,out):
    rev='a25f8737a87924de18b58d609f067615f2fb14b3'
    def git(*args):return subprocess.check_output(['git','-C',str(kit),*args])
    rows=[];logs=[];heads={}; alerts=[]
    for name in git('ls-tree','-r','--name-only',rev).decode().splitlines():
        p=Path(name)
        if not (p.parts[0] in ['native','offline','daily'] or name.startswith('reports/dev2/') or name.endswith('.md')):continue
        b=git('show',rev+':'+name)
        rec=dict(file=name,bytes=len(b),sha256=sha(b))
        if p.suffix=='.mp4':
            subprocess.run(['ffmpeg','-threads','1','-nostdin','-v','error','-xerror','-i','pipe:0','-f','null','-'],input=b,check=True)
            rec['check']='full_decode'
        elif p.suffix=='.png':
            with Image.open(io.BytesIO(b)) as image:image.load();rec['check']=str(image.size)
        else:
            s=b.decode('utf8');rec['lines']=len(s.splitlines())
            if p.suffix=='.json':json.loads(s);rec['check']='parsed'
            if p.suffix=='.tsv':
                vals=list(csv.reader(io.StringIO(s),delimiter='\t'));rec['check']=str(len(vals)-1)+' data rows'
            if p.suffix=='.py':
                a=ast.parse(s);rec['check']=str(sum(isinstance(n,ast.FunctionDef)for n in ast.walk(a)))+' functions'
            if p.suffix=='.sh':subprocess.run(['bash','-n'],input=b,check=True);rec['check']='bash -n'
            if p.suffix=='.md':heads[name]=[l for l in s.splitlines() if l.startswith('#')]
        rows.append(rec)
    base=r.parent
    for d,sub,files in os.walk(base):
        d=Path(d)
        sub[:]=[x for x in sub if d/x!=r/'review/failures' and x not in {'.git','__pycache__'} and (d!=base or x not in {'.na-py310','cache','compat','tools'})]
        for fn in sorted(files):
            f=d/fn
            if f.is_symlink() or not f.is_file():continue
            if not (f.suffix in ['.log','.exit','.out','.err','.jsonl'] or fn in ['log.txt','events.tsv','native-process.tsv','gpu-all.csv','order.txt','runtime.txt','gpu.txt','gpu_check.txt','environment.txt','revision.txt','status'] or fn.startswith('events.out.tfevents') or fn.endswith('-gpu.csv')):continue
            if f.name=='old-unit.log':continue
            n=f.stat().st_size
            with f.open('rb')as stream:b=stream.read(n)
            assert len(b)==n
            name=str(f.relative_to(base))
            if fn.startswith('events.out.tfevents'):name=str(Path(name).parent/'tensorboard.events');s=''
            else:s=b.decode('utf8','replace')
            errs=[k for k in ['Traceback (most recent call last)','RESOURCE_EXHAUSTED','Out of memory','CUDA_ERROR_NO_DEVICE','CUDA_ERROR_OUT_OF_MEMORY','killed process','No space left','cuInit 804','Driver/library version mismatch','/dev/dxg unavailable','unexpected eof','curl: (','Loss=nan'] if k.lower() in s.lower()]
            rec=dict(file=name,bytes_read=n,sha256=sha(b),records=len(s.splitlines()),alerts=' | '.join(errs) or 'none')
            logs.append(rec)
            if errs:
                alerts.append(rec)
                loc=r/'review/failures'/f.relative_to(base)
                loc.parent.mkdir(parents=True,exist_ok=True)
                if not loc.exists():loc.write_bytes(b)
    out.mkdir(exist_ok=True,parents=True)
    tab(out/'repository.tsv',rows);tab(out/'log_index.tsv',logs)
    save(r/'review/doc-headers.json',heads)
    summary=dict(before=rev,asof=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        scoped_repo_files=len(rows),documents=len(heads),logs=len(logs),log_bytes=sum(x['bytes_read']for x in logs),
        scope='Native and offline tools, dev2 report assets, daily files, all project Markdown, and experiment logs. Live files read to the observed byte boundary. Setup libraries excluded.',alerts=len(alerts))
    save(out/'scope.json',summary)
    print(summary);print([(x['file'],x['alerts']) for x in alerts])
if __name__=='__main__':inspect(*[Path(x).resolve()for x in sys.argv[1:]])
