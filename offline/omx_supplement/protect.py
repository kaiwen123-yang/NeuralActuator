from pathlib import Path
import os,sys,hashlib,json
root=Path(os.environ['R1'])
paths=[]
for p in sorted(root.rglob('*')):
 if not p.is_file() or '.git' in p.parts or '__pycache__' in p.parts:continue
 paths.append(p)
records=[]
for p in paths:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 records.append((str(p.relative_to(root)),p.stat().st_size,p.stat().st_mtime_ns,h.hexdigest()))
dest=Path(os.environ['X'])/'forensics'/('protected-'+sys.argv[1]+'.json')
dest.write_text(json.dumps(records,ensure_ascii=False,indent=1))
print('files',len(paths),'total bytes',sum(x[1] for x in records),'sha256',hashlib.sha256(dest.read_bytes()).hexdigest())
