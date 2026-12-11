"""Read-only PiPER H log codecs and segment-local nine-frame validation. No device APIs."""
import argparse, csv, json, math, struct
from pathlib import Path
from collections import deque
from bisect import bisect_left

import numpy as np

RAD = math.pi/180000
QIDS = (0x2a5,0x2a6,0x2a7)
AIDS = (0x155,0x156,0x157)
SIZES = dict(q_rad=6, width_m=1, goal_rad=6, goal_width_m=1, velocity_rad_s=6,
             current_A=6, voltage_V=6, motor_C=6, driver_C=6, drive_status=6,
             arm_status=1, fault_word=1, gripper_status=1)

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def read_jsonl(path):
    with Path(path).open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def decode(fid, b):
    """Nominal wire resolutions only. Disputed fields are kept separate."""
    require(len(b)==8,'DLC')
    if fid in QIDS+AIDS:
        return dict(joints_rad=[x*RAD for x in struct.unpack('>ii',b)])
    if fid in (0x2a8,0x159):
        x,e,status,mode=struct.unpack('>ihBB',b)
        return dict(width_m=x*1e-6 if mode==0 else None,raw_value=x,mode_or_zero=mode,
                    effort_counts=e,status=status)
    if 0x251<=fid<=0x256:
        vel,u,pos=struct.unpack('>hHi',b)
        return dict(axis=fid-0x250,motor_rad_s=vel*.001,current_u16=u,
                    current_i16=struct.unpack('>h',b[2:4])[0],position_counts=pos)
    if 0x261<=fid<=0x266:
        v,d,m,s,bus=struct.unpack('>HhbBH',b)
        return dict(axis=fid-0x260,voltage_V=v*.1,driver_C=d,motor_C=m,status=s,
                    bus_current_counts=bus,overcurrent=bool(s&4))
    if fid==0x2a1:
        return dict(ctrl=b[0],arm_status=b[1],mode=b[2],teach=b[3],motion=b[4],
                    trajectory=b[5],fault_word=int.from_bytes(b[6:],'big'))
    raise ValueError('unsupported frame')

def joint6(payload):
    require(len(payload)==24,'arm group length')
    return [v*RAD for v in struct.unpack('>6i',payload)]

def decode_feedback(row):
    b=bytes.fromhex(row['raw_hex'])
    if row['kind']=='arm':
        x=joint6(b)
    else:
        require(row['kind']=='grip','feedback type')
        x=[decode(0x2a8,b)['width_m']]
        require(x[0] is not None,'gripper mode')
    return x

def quality(stamps,expected_ns=None):
    x=np.asarray(stamps,dtype=np.int64)
    dt=np.diff(x)
    positive=dt[dt>0]
    period=float(np.median(positive)) if positive.size else None
    limit=expected_ns or period
    return dict(n=len(x),backwards=int(sum(dt<0)),same_time=int(sum(dt==0)),
                median_ms=None if not period else round(period/1e6,6),
                hz=None if len(x)<2 or x[-1]<=x[0] or np.any(dt<0) else round((len(x)-1)*1e9/int(x[-1]-x[0]),4),
                max_ms=None if not positive.size else round(float(max(positive))/1e6,6),
                gap_candidates=int(sum(dt>1.5*limit)) if limit else 0)

def command_value(cmd,frames):
    arm=cmd['kind']=='arm'
    require(arm or cmd['kind']=='grip','command type')
    ids=AIDS if arm else (0x159,)
    require(tuple(int(z['can_id'],0) for z in frames)==ids,'missing, duplicate or reordered TX')
    require(cmd['result']=='host_submitted' and len(frames)==cmd['frames'],'command result')
    t=cmd['start_ns']
    payload=[]
    for r in frames:
        require(r['command_id']==cmd['id'] and r['result']=='host_submitted' and not r['error'],'TX provenance')
        require(t<=int(r['start_ns'])<=int(r['end_ns'])<=cmd['submitted_ns'],'TX order')
        t=int(r['end_ns'])
        payload.append(bytes.fromhex(r['data']))
        require(len(payload[-1])==8,'TX DLC')
    if arm:
        target=joint6(b''.join(payload))
        request=cmd['actual']
    else:
        target=[decode(0x159,payload[0])['width_m']]
        request=[cmd['actual']]
    require(None not in target and len(request)==len(target) and
            all(abs(a-b)<=(RAD if arm else 1e-6)+1e-12 for a,b in zip(target,request)),'target versus transmitted value')
    return target

def pair_index(submitted_ns,starts,next_submit=None,max_delay_ns=None):
    """Earliest complete RX starting after TX. No claim that the command took effect."""
    k=bisect_left(starts,submitted_ns)
    if k==len(starts) or next_submit is not None and starts[k]>=next_submit:return None
    if max_delay_ns is not None and starts[k]-submitted_ns>max_delay_ns:return None
    return k

def omx36(goal,q,aperture_mm,current_mA,vel,volt,temp,goal_mm):
    """Exact feature order of the pinned OMX build_features. No PiPER interpolation."""
    require(all(len(a)==5 for a in (goal,q,current_mA,vel,volt,temp)),'OMX shape')
    x=np.concatenate((goal,q[:4],[aperture_mm],current_mA,vel,volt,temp,[goal_mm],
                      np.subtract(goal[:4],q[:4]),[goal_mm-aperture_mm]))
    require(x.shape==(36,) and np.isfinite(x).all(),'bad features')
    return x

def windows(records,max_gap_ns):
    """Yield complete chronological histories, without fill or a cross-episode join."""
    require(type(max_gap_ns) is int and max_gap_ns>0,'max_gap_ns')
    buf=deque(maxlen=9)
    for row in records:
        key=tuple(row[k] for k in ('session','boot','episode','segment'))
        if buf and (key!=buf[-1][0] or not 0<row['t_ns']-buf[-1][1]['t_ns']<=max_gap_ns):
            buf.clear()
        if row['valid'] is not True:
            buf.clear()
            continue
        buf.append((key,row))
        if len(buf)==9:
            yield [e[1] for e in buf]

def validate(meta, records):
    """Integrity checks on converted, single-episode JSONL. Never certifies a physical calibration."""
    require(meta['format']=='piper_h/1' and meta['model']=='piper_h','model')
    require(meta['clock']=='monotonic_ns','clock')
    require(meta['source'] in ('test','live','historical'),'source')
    require(meta['force_kind'] in ('none','mass_interval','sensor_xyz','gauge_axis'),'force type')
    require(meta['joint_order']==['joint'+str(i) for i in range(1,7)],'axis order')
    identity=('session','boot','episode','segment')
    require(all(meta[k] for k in identity),'identity')
    gap=meta['max_gap_ns']
    require(type(gap) is int and gap>0,'sample gap')
    require(all(type(meta['max_age_ns'][s]) is int and meta['max_age_ns'][s]>0 for s in SIZES),'age policy')
    prev=None
    last_sources={}
    last_sent={}
    for r in records:
        require(all(meta[k]==r[k] for k in identity),'cross-session')
        t=r['t_ns']
        require(type(t) is int and t>=0 and (prev is None or 0<t-prev<=gap),'clock discontinuity')
        prev=t
        require(r['valid'] is True and r['cmd_source']=='host_submitted','missing sent command')
        require(r['tx_id'] and r['grip_tx_id'] and r['wire_verified'] is True,'missing TX link')
        for key,n in SIZES.items():
            v=r[key]
            require(isinstance(v,list) and len(v)==n and all(type(x) in (int,float) and math.isfinite(x) for x in v),'invalid '+key)
            ages=r['source_ns'][key]
            require(len(ages)==n and all(type(a) is int and 0<=a<=t and t-a<=meta['max_age_ns'][key] for a in ages),'stale/future '+key)
            require(key not in last_sources or all(y>=x for x,y in zip(last_sources[key],ages)),'source time regression')
            if key in last_sources and key in ('q_rad','width_m'):
                require(all(y>x for x,y in zip(last_sources[key],ages)),'replayed feedback')
            last_sources[key]=ages
            if key in meta.get('bounds',{}):
                lo,hi=meta['bounds'][key]
                require(all(lo[i]<=z<=hi[i] for i,z in enumerate(v)),'bounds '+key)
        for k in ('drive_status','arm_status','gripper_status','fault_word'):
            require(all(type(x) is int and 0<=x<=(65535 if k=='fault_word' else 255) for x in r[k]),'invalid flag')
        require(not r['fault_word'][0] and not any(x&0xbf for x in r['drive_status']) and not (r['gripper_status'][0]&0x3f),'fault present')
        require(r['fault_free_verified'] is True,'unresolved status')
        for k,channel in [('tx','goal_rad'),('grip_tx','goal_width_m')]:
            a,b=r[k+'_ns']
            ident=(k,r[k+'_id'])
            sig=(a,b,tuple(r[channel]))
            require(last_sent.setdefault(ident,sig)==sig,'reused command identifier')
            require(0<=a<=b<=min(r['source_ns'][channel])<=t and all(e==b for e in r['source_ns'][channel]),'TX clock')
        require(0<=r['rx_first_ns']<=min(r['source_ns']['q_rad'])<=max(r['source_ns']['q_rad'])<=r['rx_last_ns']<=t,'RX clock')
        f=r.get('force_N')
        if meta['force_kind']=='none':
            require(f is None,'unexpected labels')
        else:
            require(r.get('force_source')==meta['force_kind'] and r.get('reference_id') and meta.get('force_frame')=='base_link','force provenance')
            require(isinstance(f,list) and len(f)==3 and all(type(x) in (int,float) and math.isfinite(x) and x!=-999 for x in f),'invalid force')
            require(r.get('reference_valid') is True and r.get('force_t_ns')==t,'unaligned force')
            if meta['force_kind']=='mass_interval':
                require(meta.get('measured_mass_kg',0)>0 and r.get('support_verified') is True,'mass evidence')
            else:
                require(meta.get('reference_calibration'),'force calibration')
    n=sum(1 for _ in windows(records,gap))
    require(n>0 and n==len(records)-8,'no full continuous history')
    evidence=['firmware','sdk_revision','urdf_sha256','clock_map','mount_calibration','current_calibration',
              'velocity_calibration','gripper_mapping','raw_manifest_sha256','bounds','task','split_provenance']
    missing=[x for x in evidence if not meta.get(x)]
    return dict(frames=len(records),windows=n,missing=missing,source=meta['source'],
                ready_for_manual_review=meta['source']=='live' and not missing,training_authorized=False)

def history9(records,meta):
    """Named (9,n) arrays for review only. Original gripper motor telemetry stays missing."""
    validate(meta,records)
    for w in windows(records,meta['max_gap_ns']):
        x={k:np.array([r[k] for r in w]) for k in SIZES}
        x['arm_error_rad']=x['goal_rad']-x['q_rad']
        x['aperture_error_m']=x['goal_width_m']-x['width_m']
        x['t_ns']=np.array([r['t_ns'] for r in w],dtype=np.int64)
        yield x

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('segment',type=Path)
    p.add_argument('--out',type=Path,help='new local JSONL of named nine-frame arrays')
    a=p.parse_args()
    meta=json.loads((a.segment/'metadata.json').read_text())
    data=list(read_jsonl(a.segment/'frames.jsonl'))
    result=validate(meta,data)
    if a.out:
        with a.out.open('x') as f:
            for i,w in enumerate(history9(data,meta)):
                print(json.dumps(dict(indices=list(range(i,i+9)),channels={k:v.tolist() for k,v in w.items()}),allow_nan=False),file=f)
    print(json.dumps(result))
