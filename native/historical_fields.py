"""P0-F: inspect existing local files only. No SDK imports, sockets, live devices or raw data export."""
from pathlib import Path
import sys, csv, json, hashlib, math, collections, struct
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'offline'))
from inventory import save,tab
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()
def data_rows(f):
    if f.is_file():
        with f.open(encoding='utf-8-sig',newline='')as a:yield from csv.DictReader(a)
def feedback(p):
    counts=collections.Counter();last={};bad=0;short=0;other=0
    for row in data_rows(p/'feedback.csv'):
        kind=row['kind'];counts[kind]+=1
        stamp=int(row['mono_ns'])
        if kind in last and stamp<=last[kind]:bad+=1
        last[kind]=stamp
        if kind not in ('arm','grip'):other+=1;continue
        size=24 if kind=='arm' else 8
        if len(bytes.fromhex(row['raw_hex']))!=size:short+=1
    tx=collections.Counter(row['can_id'].lower() for row in data_rows(p/'tx.csv'))
    f=p/'commands.jsonl'
    actions=collections.Counter(json.loads(x)['kind'] for x in f.open() if x.strip()) if f.is_file() else collections.Counter()
    return dict(angles=counts['arm'],gripper=counts['grip'],other_rx=other,bad_length=short,bad_clock=bad,
                commands=sum(actions.values()),arm_cmd=actions['arm'],gripper_cmd=actions['grip'],tx_frames=sum(tx.values()),
                arm_tx=sum(tx[hex(i)] for i in range(0x155,0x158)))
def run(research,out):
    out.mkdir(exist_ok=False,parents=True)
    main=research/'pi-q12-data';blue=main/'blue_red_direct_20261124_50_v1'; four=main/'four_colors_direct_20261124_50_v1'
    meta=read(blue/'alignment_manifest.json');idx={x['directory']:x for x in read(blue/'index.json')}
    assert len(idx)==len(meta['episodes'])==50 and len({a['raw_directory'] for a in meta['episodes']})==50
    seen=set();details=[]; labels=collections.Counter()
    for i,ep in enumerate(meta['episodes']):
        k=ep['directory'];p=blue/k;raw=Path(ep['raw_directory']).resolve()
        assert raw.is_relative_to(main) and p.resolve()==(four/k).resolve()
        seen.add(raw)
        def load(name):return np.load(p/(name+'.npy'),allow_pickle=False)
        obs=load('state');act=load('actions');timeline=load('policy_timestamps_ns');valid=load('valid_action_starts')
        assert obs.shape==act.shape==(idx[k]['frames'],7) and len(timeline)==len(obs) and np.isfinite(obs).all() and np.isfinite(act).all()
        assert (np.diff(timeline)>0).all()
        with (p/'row_sources.jsonl').open() as f:
            n=0
            for l in f:
                item=json.loads(l);n+=1
                labels[(item['arm_action_source'],item['gripper_action_source'],item['future_offset_ns'])]+=1
        assert n==len(obs)
        rec=feedback(raw);m=read(raw/'run.json')
        assert m['kind']=='teach' and rec['angles']>0 and rec['gripper']>0
        rec['run_minus_csv_arm']=m['joint_groups']-rec['angles'];rec['run_minus_csv_grip']=m['gripper_frames']-rec['gripper']
        assert m['initial'].get('drives') and m['final'].get('drives')
        details.append(dict(example=i+1,split=ep['split'],collection=raw.parent.name.split('_')[-1],frames=len(obs),
           valid_starts=len(valid),clock_min_ms=np.min(np.diff(timeline))/1e6,clock_max_ms=np.max(np.diff(timeline))/1e6,**rec))
    tab(out/'demonstrations.tsv',details)
    print('accepted',len(details),labels,flush=True)
    def add(items):
        return dict(files=len(items),**{k:sum(m[k] for m in items) for k in ['angles','gripper','other_rx','bad_length','bad_clock','commands','arm_cmd','gripper_cmd','tx_frames','arm_tx']})
    groups={'frozen_raw':add(details)}
    for label,root in [('other_field_or_checks',main),('policy_field',research/'pi05-blue-red50-deploy/field')]:
        rows=[feedback(f.parent)for f in root.rglob('feedback.csv') if f.parent.resolve() not in seen]
        groups[label]=add(rows);print(label,groups[label],flush=True)
    plain=[];unique=set()
    for label,root in [('calibration',main),('H0',research/'dog-and-arm/results/raw_large/hardware')]:
        for i,p in enumerate(sorted(root.rglob('raw_can.csv'))):
            digest=sha(p);duplicate=digest in unique;unique.add(digest)
            z=collections.Counter();bad=0;lo=0;hi=0;neg=0;flag=0;nonzero=0
            for x in data_rows(p):
                if x['is_rx'] not in ('1','True') or x['is_error'] not in ('0','False'):continue
                fid=int(x['id'],0);d=bytes.fromhex(x['data_hex']);z[fid]+=1
                if len(d)!=8:bad+=1;continue
                if 0x251<=fid<=0x256:
                    hi+=1;vel,cur,pos=struct.unpack('>hhi',d);neg+=int(cur<0)
                elif 0x261<=fid<=0x266:
                    lo+=1;volt,temp,motor,flags,bus=struct.unpack('>HhbBH',d);nonzero+=int(bus!=0);flag+=int(fid==0x262 and flags&4!=0)
            plain.append(dict(source=label,file=i+1,duplicate=int(duplicate),frames=sum(z.values()),high=hi,low=lo,high_all_axes=int(all(z[n]for n in range(0x251,0x257))),
                   low_all_axes=int(all(z[n]for n in range(0x261,0x267))),high_current_signbit=neg,low_bus_current_nonzero=nonzero,j2_overcurrent_flags=flag,
                   joint_groups_upper=min(z[n]for n in range(0x2a5,0x2a8)),gripper=z[0x2a8],invalid_length=bad))
    tab(out/'raw_availability.tsv',plain)
    incident=[]
    for code in ['180655','180843','180951','181434','181701','192429']:
        p,=main.glob('*/20261124_'+code+'*/run.json');m=read(p);raw=feedback(p.parent)
        for key in ['initial','final']:
            a=m.get(key)
            if not a:continue
            j=a['drives'][1]
            incident.append(dict(date='2026-11-24',window=code,point=key,q2_degrees=round(math.degrees(a['q_rad'][1]),3),**{k:j[k]for k in ('driver_overcurrent','driver_error_status','stall_status','driver_enable_status')},
                arm_status=a['arm']['arm_status'],motion_status=a['arm']['motion_status'],angle_records=raw['angles'],grip_records=raw['gripper'],tx=raw['tx_frames']))
    tab(out/'j2.tsv',incident)
    report=dict(stage='P0-F file inventory only',splits=dict(collections.Counter(d['split']for d in details)),
        counts=dict(collections.Counter(d['collection']for d in details)),policy_rows=sum(d['frames'] for d in details),
        source_types=[dict(arm=k[0],gripper=k[1],offset_ns=k[2],rows=n)for k,n in labels.items()],feedback=groups,raw_files=len(plain),unique_raw_files=len(unique),
        archives={label:{k:sum(row[k]for row in plain if row['source']==label and not row['duplicate'])for k in ['high','low','high_all_axes','low_all_axes','high_current_signbit','low_bus_current_nonzero','j2_overcurrent_flags']}for label in ['H0','calibration']},
        limits='File inspection only. Raw bytes are not a calibrated signal. No device or service was queried.')
    save(out/'summary.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':run(*(Path(p).resolve()for p in sys.argv[1:]))
