"""Build a self-contained local HTML report with relative local media. No public raw records."""
import argparse, html, json, shutil
from pathlib import Path
import numpy as np
from recordings import ROOT,Split,require,sha
from report import GR,RUN,OLD,REPORT,archived,LABELS
from curves import rows,task,OUT
from movies import NAMES
from snapshot import read

def angles(x):
    out=x*np.array([180/np.pi]*6+[1000.])
    return [list(map(float,np.round(v,4))) if np.isfinite(v).all() else None for v in out]

def datasets(step):
    records={}
    for g in GR:
        samples=Split(g,'test')
        with np.load(OLD/g/'at_000500.npz',allow_pickle=False) as a, np.load(RUN/g/'at_000000.npz',allow_pickle=False) as b0, np.load(RUN/g/f'at_{step:06d}.npz',allow_pickle=False) as b:
            for tr in samples.items:
                k=tr['id']
                q=tr['state']
                valid=np.isfinite(b[k+'_q']).all(1)
                starts=b[k+'_start']
                require(np.array_equal(starts,a[k+'_start']) and np.array_equal(starts,b0[k+'_start']),'origin')
                require(np.all(np.diff(tr['t'])==17000000),'time axis')
                records[k]=dict(label=GR[g]+' · '+task(k),group=g,frames=len(q),actual=angles(q),
                     A=angles(a[k+'_q']),B0=angles(b0[k+'_q']),B=angles(b[k+'_q']),
                     reset=np.flatnonzero(starts).tolist(),steps=int((valid&~starts).sum()))
    return records

def main(step):
    path=REPORT/f'at_{step:03d}';src=Path(__file__).resolve().parent
    audit=read(REPORT/f'checks_{step:03d}.json')
    data=datasets(step)
    videos=[]
    if step==500 and (OUT/'videos.json').exists():
        full=read(OUT/'videos.json')
        require(sha(OUT/full['file'])==full['sha256'],'main video hash')
        for v in full['clips']:
            key=v['trial'];g=v['group']
            require(v['B_prediction']==audit[g]['prediction_sha256'] and sha(OUT/v['file'])==v['sha256'],'clip source')
            videos.append(dict(key=key,name=v['file'],poster=NAMES[key]+'.png',title=data[key]['label'],
                          seconds=float(v['probe']['duration']),missing=v['missing_camera']))
    validation=read(REPORT/'replay.json')['groups'] if (REPORT/'replay.json').exists() and step==500 else {}
    payload=dict(step=step,scores=rows(path/'by_method.tsv'),trial=data,videos=videos,validation=validation)
    s=(src/'local.html').read_text().replace('%%DATA%%',json.dumps(payload,ensure_ascii=False,allow_nan=False,
                    separators=(',',':')).replace('</','<\\/'))
    require(len(data)==12,'incomplete report')
    for name in ['trend.png','trials.png']:
        shutil.copyfile(path/name,OUT/name)
    dest=OUT/'index.html'
    temp=dest.with_suffix('.writing')
    temp.write_text(s)
    temp.replace(dest)
    print('Verified local report',len(data),step,len(videos),dest.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int,choices=[100,500])
    main(p.parse_args().step)
