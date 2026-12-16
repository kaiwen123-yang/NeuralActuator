"""Offline PiPER H fixed-jaw dataset builder. Does not connect to a robot."""
import argparse,csv,json,hashlib,os,gzip,struct
from pathlib import Path
from collections import Counter
import numpy as np
from piper_offline import read_jsonl,require
from piper_targets import verify_source,target_rows,align
from piper_passive import read_log,build,group,check_link,window_indices,STATE,HIGH,LOW,SOURCES
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path,record):
    with path.open('x',encoding='utf8') as f:
        json.dump(record,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
def save(path,**data):
    with path.open('xb') as f:
        np.savez_compressed(f,**data)
    with np.load(path,allow_pickle=False) as reread:
        require(all(np.array_equal(data[k],reread[k]) for k in data),"archive mismatch")
def read_episode(p,row):
    meta=verify_source(p)
    ctrl=json.loads((p/'controller.json').read_text())
    require(ctrl['motion_complete'] and not ctrl['simulated'] and ctrl['episode']==row and
            ctrl['logger_exit']==0,"incomplete")
    clock=np.asarray(meta["clock_pairs"],dtype=np.int64)
    with (p/"tx.csv").open() as f:tx=list(csv.DictReader(f))
    require(len(tx)==ctrl['submitted'], "tx count")
    delta=check_link(p,recorded_tx=len(tx))
    commands=list(read_jsonl(p/"commands.jsonl"))
    require(clock[0,2]<=commands[0]["start_ns"] and commands[-1]["submitted_ns"]<=clock[-1,0],"command out of time")
    if row['id']=='base_01':
        rate=commands.pop(0)
        init=tx.pop(0)
        require(rate['kind']=='rate' and rate['actual']==3 and rate['result']=='host_submitted'
                and int(init['can_id'],0)==0x151 and init['data']=='0101030000000000'
                and init['result']=='host_submitted' and not init['error'] and init['command_id']==rate['id']
                and rate['start_ns']<=int(init['start_ns'])<=int(init['end_ns'])<=rate['submitted_ns']<=commands[0]['start_ns'],"setup")
    issued=target_rows(commands,tx)
    a,g=issued['arm'],issued['grip']
    require(len(a)==row['samples'] and len(g)==1 and abs(g[0][3][0]-.020)<1e-10 and
            tx[0]['data']=='00004e2003e80100' and g[0][1]<a[0][0],"motion scope")
    require(all(int(c[2])==i for i,c in enumerate(a)),"order")
    goals=np.array([c[3] for c in a])
    require(np.allclose(goals,[c['requested'] for c in commands if c['kind']=='arm'],atol=1.e-10,rtol=0),"SDK clamping")
    trace=np.rint(np.rad2deg(goals)*1000).astype(int).tolist()
    require(hashlib.sha256(json.dumps(trace).encode()).hexdigest()==row['plan_sha256'],"off plan")
    data,counts=read_log(p/'passive.csv.gz')
    require(sum(counts.values())==meta['packets'] and meta['dropped']==0,"count")
    x,report=build(data,clock)
    return meta,delta,clock,a,g,goals,data,x,report

def convert(p,row,dest):
    meta,delta,clock,a,g,goals,data,x,report=read_episode(p,row)
    offset=clock[:,1]-(clock[:,0]+clock[:,2])//2
    uncertainty=int(np.ptp(offset)+np.max(clock[:,2]-clock[:,0]))
    start=np.asarray([v[0] for v in a],dtype=np.int64)
    sent=np.asarray([v[1] for v in a],dtype=np.int64)
    query=start[1:]
    # Each command-aligned row looks back from just before the next request.
    # No positions from future commands or interpolated motor samples.
    times={k:np.asarray([v[0] for v in data[k]],dtype=np.int64) for k in SOURCES}
    kernel={}
    cuts=np.zeros(len(query),bool)
    for k in SOURCES:
        t=times[k]
        wall=np.asarray([v[1] for v in data[k]],dtype=np.int64)
        kernel[k]=wall-offset[np.searchsorted(clock[:,2],t,"right")-1]
        for stamps in (wall,t):
            dt=np.diff(stamps)
            jumps=t[1:][dt>1.5*np.median(dt)]
            jumps=jumps[(jumps>=sent[0])&(jumps<query[-1])]
            cuts[np.searchsorted(query,jumps,'right')]=True
    ids=[]
    for keys,span in ((STATE,3_000_000),(HIGH,4_000_000)):
        grp=group(data,keys,span)
        prev=np.searchsorted(times[keys[-1]][grp[:,-1]],query,'left')-1
        require(prev.min()>=0,"missing group")
        ids.append(grp[prev])
    ids.append(np.column_stack([np.searchsorted(times[k],query,'left')-1 for k in LOW]))
    idx=np.column_stack(ids)
    require(idx.min()>=0,"missing source")
    src=np.column_stack([times[k][idx[:,i]] for i,k in enumerate(SOURCES)])
    wire=np.column_stack([kernel[k][idx[:,i]] for i,k in enumerate(SOURCES)])
    require(np.all(src<query[:,None]),"non-causal")
    age=query[:,None]-wire+uncertainty
    valid=(wire[:,:14].min(axis=1)-uncertainty>=sent[:-1]) & (np.diff(sent)<=75_000_000)
    valid &= (age<=np.repeat([10_000_000,20_000_000,75_000_000],[8,6,6])).all(axis=1)
    valid &= (age>=0).all(axis=1)
    valid &= (query-g[0][1]<=15_000_000_000)
    valid[1:] &= (np.diff(src[:,:14],axis=0)>0).all(axis=1)
    hist=window_indices(valid,9,cuts)
    next_ok=window_indices(valid,10,cuts)
    # Decode selected groups from original frames without recourse to grid resampling.
    def fields(k,fmt):
        v=np.asarray([struct.unpack(fmt,b) for _,_,b in data[k]],dtype=np.int64)
        return v[idx[:,SOURCES.index(k)]]
    q=np.deg2rad(np.column_stack([fields(k,">ii") for k in STATE[4:7]])/1000)
    pose=np.column_stack([fields(k,">ii") for k in STATE[1:4]])
    grip=fields(STATE[7],">ihBB")
    ctrl=fields(STATE[0],">6BH")
    speed,current,mpos=np.stack([fields(k,">hhi") for k in HIGH],axis=-1).transpose(1,0,2)
    volts,drive,motor,flags,bus=np.stack([fields(k,">HhbBH") for k in LOW],axis=-1).transpose(1,0,2)
    require((flags==64).all() and (ctrl[:,1]==0).all() and (ctrl[:,6]==0).all() and
            (grip[:,2]==64).all() and (grip[:,3]==0).all(),"flags")
    require(np.all((grip[:,0]>=18800)&(grip[:,0]<=21200)),"width")
    n=len(query)
    res=dict(t_ns=query,request_ns=start[:-1],submitted_ns=sent[:-1],source_ns=src,
             source_ids=np.array(SOURCES),kernel_mono_est_ns=wire,age_upper_ns=age,
             q_rad=q,goal_rad=goals[:-1],error_rad=goals[:-1]-q,
             width_m=grip[:,0:1]*1.e-6,goal_width_m=np.full((n,1),g[0][3][0]),
             grip_submitted_ns=np.full(n,g[0][1],np.int64),grip_effort_counts=grip[:,1],
             current_i16=current,current_u16=(current&65535),current_A_sdk=current*.001,
             motor_rad_s=speed*.001,motor_position_counts=mpos,driver_C=drive,
             motor_C=motor,drive_status=flags,voltage_V=volts*.1,bus_current_counts=bus,
             controller=ctrl,grip_status=grip[:,2],end_xyz_m=pose[:,:3]*1.e-6,
             end_rpy_rad=np.deg2rad(pose[:,3:]*.001),valid=valid,segment=np.cumsum(cuts),
             history9=hist,history9_next=next_ok,position8=window_indices(valid,8,cuts),
             force_valid=np.zeros((n,3),dtype=bool))
    # Keep the 60 Hz view separate. An observation with mixed targets cannot enter a window.
    earliest=x['t_ns']-np.max(x['kernel_age_ns'][:,:14],axis=1)-uncertainty
    ok,ii=align(x['t_ns'],earliest,a,75_000_000)
    ok_grip,jj=align(x['t_ns'],earliest,g,15_000_000_000)
    ok &= ok_grip & (x['t_ns']<=sent[-1]) & (abs(x['grip_width_m']-.020)<=.0012)
    h=x['history9']
    fh=h[ok[h].all(axis=1)]
    k=window_indices(ok,10,np.r_[True,(np.diff(x["block"])!=0)|(np.diff(x["grid_index"])!=1)])
    grid=dict(x)
    grid.pop('history9')
    grid.pop('position8')
    # Target index -1 is a missing value. The separate goal table contains only submissions.
    grid.update(valid=ok,arm_source_row=np.where(ok,ii,-1),goal_table_rad=goals,
                arm_submitted_ns=sent,arm_request_ns=start,grip_goal_table_m=np.array(g[0][3]),
                grip_submitted_ns=np.array(g[0][1]),history9=fh,history9_next=k,
                force_valid=np.zeros((len(ok),3),dtype=bool))
    for ix in (hist,next_ok):
        require(len(ix)>0 and valid[ix].all() and (np.diff(res['segment'][ix],axis=1)==0).all(),"window")
    span=np.ptp(np.degrees(q[valid]),axis=0)
    movement=np.abs(row["peak_mdeg"])/1000
    require(np.all(span[movement>0]>movement[movement>0]*.65),"response too small")
    require(np.max(np.abs(np.degrees(q[-1])))<.22,"return position")
    path=dest/row['split']/row['id']
    path.mkdir(parents=True,exist_ok=False)
    save(path/'command.npz',**res)
    save(path/'grid60.npz',**grid)
    info=dict(id=row['id'],family=row['family'],split=row['split'],capture_seconds=meta['seconds_requested'],
              frames=meta['packets'],checked_frames=sum(len(data[k]) for k in SOURCES),tx=delta['tx_packets'],
              arm_targets=len(a),grip_targets=len(g),intervals=n,matched=int(valid.sum()),history9=len(hist),
              history9_next=len(next_ok),rows60=int(ok.sum()),history9_60=len(fh),history9_next_60=len(k),
              breaks=int(cuts.sum()),grip_median_mm=float(np.median(grip[:,0])/1000),
              max_abs_error_deg=float(np.max(np.abs(np.rad2deg(goals[:-1]-q)[valid]))),
              max_command_gap_ms=float(np.diff(sent).max()/1e6),motion_span_deg=span.round(4).tolist(),
              relative_root=str(path.relative_to(dest)),raw_file_sha256=meta["sha256"],
              command_sha256=sha(path/'command.npz'),grid_sha256=sha(path/'grid60.npz'))
    dump(path/'metadata.json',dict(**info,raw_session=p.name,design=row,force_reference=None,
                                 gripper_target_semantics="constant explicitly submitted within episode",
                                 training_authorized=False,source='real',timebase='monotonic_ns'))
    return info

def finish(root,dest,rows):
    require(len(rows)>0,'empty export')
    require(len({r['raw_file_sha256'] for r in rows})==len(rows),"duplicate recordings")
    with (dest/'manifest.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row,allow_nan=False)+'\n')
    public=[{k:v for k,v in r.items() if 'sha256' not in k and 'relative' not in k} for r in rows]
    with (dest/'metrics.tsv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=public[0].keys(),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(public)
    keys='capture_seconds frames checked_frames tx arm_targets grip_targets intervals matched history9 history9_next rows60 history9_60 history9_next_60 breaks'.split()
    def group_total(rr):
        return dict(episodes=len(rr),**{k:sum(x[k] for x in rr) for k in keys})
    report=dict(total=group_total(rows),splits={s:group_total([r for r in rows if r['split']==s]) for s in ['train','validation','test']},
                families={s:group_total([r for r in rows if r['family']==s]) for s in ['base','wrist','combined']},
                max_command_gap_ms=max(r['max_command_gap_ms'] for r in rows),
                axis_peak_span_deg=np.array([r['motion_span_deg'] for r in rows]).max(axis=0).tolist(),
                motor_effort_calibrated=False,grip_motion_varied=False,force_reference=False,trained=False)
    dump(dest/'summary.json',report)
    print(report['total'])
    return report

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("destination",type=Path)
    opt=p.parse_args()
    opt.destination.mkdir(parents=True,exist_ok=False)
    design=json.loads((opt.root/'design.json').read_text())
    rows=[]
    for row in design['rows']:
        files=list((opt.root/'raw'/row['id']).glob('*/controller.json'))
        if not files:continue
        require(len(files)==1,"ambiguous capture")
        if not json.loads(files[0].read_text())['motion_complete']:continue
        info=convert(files[0].parent,row,opt.destination)
        print(row['id'],info['matched'],info['history9_next'],flush=True)
        rows.append(info)
    finish(opt.root,opt.destination,rows)
