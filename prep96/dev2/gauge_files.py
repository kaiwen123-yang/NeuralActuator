"""Table VI bench-file preparation. Reads recorded ASCII values only. No serial interface."""
from pathlib import Path
import csv, re, sys, math, json, hashlib
from decimal import Decimal
from collections import Counter
TASKS={a+'_push_'+b:('X' if b=='front' else 'Z') for a in ('low','mid','high') for b in ('front','top')}
LENGTHS=(100,300,600)
def check(x,why):
    if not x:raise ValueError(why)
def reading(value):
    # The pinned reader defaults to 3 decimals. Expect one complete scalar in a field.
    check(isinstance(value,str) and re.fullmatch(r'[+-]?\d+\.\d{3}',value),'incomplete or ambiguous scalar')
    x=float(Decimal(value))
    check(math.isfinite(x) and x!=-999,'invalid gauge reading')
    return x
def verify(meta,raw):
    check(meta.get('task') in TASKS,'unknown trial')
    check(meta.get('unit')=='N' and meta.get('sign') in (-1,1) and type(meta.get('sign')) is int,'unverified units/polarity')
    check(meta.get('axis')==TASKS[meta['task']],'wrong axis')
    check(meta.get('source') in ('synthetic','recorded'),'unknown origin')
    check(type(meta.get('tare_N')) in (float,int) and math.isfinite(meta['tare_N']),'unknown tare')
    check(type(meta.get('max_age_ns')) is int and meta['max_age_ns']>=0,'age budget')
    for key in ('calibration','clock_map','mount','trajectory','instrument'):
        check(re.fullmatch('[0-9a-f]{64}',str(meta.get(key+'_sha256',''))),'missing evidence '+key)
    check(raw,'empty')
    prev=last=-1;seen=set();out=[]
    for r in raw:
        sample=int(r['sample_ns']);episode=int(r['frame_ns'])
        check(sample>prev and episode>last and sample<=episode and episode-sample<=meta['max_age_ns'],'stale/future/nonmonotonic')
        check(r['id'] and r['id'] not in seen,'missing or repeated sample')
        seen.add(r['id']);prev=sample;last=episode
        val=(reading(r['value'])-meta['tare_N'])*meta['sign']
        check(math.isfinite(val),'nonfinite force')
        out.append(val)
    return dict(task=meta['task'],origin=meta['source'],frames=len(out),axis=meta['axis'],
      available_lengths=[n for n in LENGTHS if len(out)>=n],scored=False,hardware_accepted=False)
def evidence(meta_path,raw_path):
    meta=json.loads(meta_path.read_text())
    check(hashlib.sha256(raw_path.read_bytes()).hexdigest()==meta['raw_sha256'],'input checksum')
    with raw_path.open() as f:return verify(meta,list(csv.DictReader(f,delimiter='\t')))
def forms(d):
    d.mkdir(exist_ok=False)
    meta=dict(task=None,unit=None,sign=None,axis=None,source=None,tare_N=None,max_age_ns=None,
              **{k+'_sha256':None for k in ('mount','instrument','trajectory','clock_map','calibration','raw')})
    (d/'gauge.template.json').write_text(json.dumps(meta,indent=2)+'\n')
    (d/'gauge.template.tsv').write_text('id\tsample_ns\tframe_ns\tvalue\n')
    with (d/'table_vi.tsv').open('w') as f:
        f.write('task\taxis_for_full\twindow\tstate\tactual_height_mm\tcalibration\ttrajectory\tmodel\tmae_N\n')
        for t,a in TASKS.items():
            for n in LENGTHS:f.write(f'{t}\t{a}\t{n}\tunrun\tNA\tNA\tNA\tNA\tNA\n')
    n=0
    for task,axis in TASKS.items():
        test={k:'0'*64 for k in meta if k.endswith('_sha256')}
        test.update(task=task,axis=axis,unit='N',tare_N=0.,sign=1,max_age_ns=5,source='synthetic')
        records=[dict(sample_ns=i*10,frame_ns=i*10+1,id=str(i),value='-0.125') for i in range(600)]
        check(verify(test,records)['available_lengths']==list(LENGTHS),'window mismatch')
        check(verify(test,records[:599])['available_lengths']==[100,300],'short window not rejected')
        for change,delta in [({'unit':'kg'},{}),({'sign':0},{}),({'axis':'Y'},{}),({'calibration_sha256':None},{}),
              ({},{'value':'-999.000'}),({},{'value':'1.2'}),({},{'value':'1.999 0.000'}),({},{'value':'NaN'}),
              ({},{'id':'1'}),({},{'sample_ns':10}),({},{'sample_ns':22}),({},{'sample_ns':12})]:
            try:verify({**test,**change},records[:2]+[{**records[2],**delta}])
            except ValueError:n+=1
            else:raise RuntimeError('negative case accepted')
    check(n==72,'negative coverage')
    (d/'gauge_checks.json').write_text(json.dumps(dict(synthetic=True,nominal=6,short=6,rejections=n,
       paper_rows=6,planned_windows=18,hardware_trials=0,scores=0),indent=2)+'\n')
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='templates':forms(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='check':print(json.dumps(evidence(Path(sys.argv[2]),Path(sys.argv[3]))))
    else:raise SystemExit('templates <new_directory> | check <metadata.json> <samples.tsv>')
