"""Offline PiPER H expanded air-motion dataset builder. Does not connect to a robot."""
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
    if commands[0]['kind']=='rate':
        rate=commands.pop(0)
        init=tx.pop(0)
        require(rate['kind']=='rate' and rate['actual']==5 and rate['result']=='host_submitted'
                and int(init['can_id'],0)==0x151 and init['data']=='0101050000000000'
                and init['result']=='host_submitted' and not init['error'] and init['command_id']==rate['id']
                and rate['start_ns']<=int(init['start_ns'])<=int(init['end_ns'])<=rate['submitted_ns']<=commands[0]['start_ns'],"setup")
    issued=target_rows(commands,tx)
    a,g=issued['arm'],issued['grip']
    require(len(a)==row['samples'] and len(g)>=1 and abs(g[0][3][0]-.020)<1e-10 and
            tx[0]['data']=='00004e2003e80100' and g[0][1]<a[0][0],"motion scope")
    require(all(int(c[2])==i for i,c in enumerate(a)),"order")
    goals=np.array([c[3] for c in a])
    require(np.allclose(goals,[c['requested'] for c in commands if c['kind']=='arm'],atol=1.e-10,rtol=0),"SDK clamping")
    jaw_source=np.searchsorted([v[1] for v in g],[v[0] for v in a[1:]]+[int(clock[-1,0])],"right")-1
    require(jaw_source.min()>=0 and len(np.unique(jaw_source))==len(g),"missing gripper target")
    qgrip=np.array([j[3][0] for j in g])[jaw_source]
    trace=np.column_stack([np.rint(np.rad2deg(goals)*1000),np.rint(qgrip*1e6)]).astype(int).tolist()
    require(hashlib.sha256(json.dumps(trace).encode()).hexdigest()==row['plan_sha256'],"off plan")
    data,counts=read_log(p/'passive.csv.gz')
    require(sum(counts.values())==meta['packets'] and meta['dropped']==0,"count")
    x,report=build(data,clock,step_ns=17_000_000)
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
    grip_sent=np.array([r[1] for r in g],dtype=np.int64)
    grip_values=np.array([r[3] for r in g],dtype=float)
    grip_idx=np.searchsorted(grip_sent,query,"left")-1
    require(grip_idx.min()>=0,"uncommanded grip")
    valid &= (wire[:,7]-uncertainty>=grip_sent[grip_idx])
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
    require(np.all((grip[:,0]>=13000)&(grip[:,0]<=42000)),"width")
    n=len(query)
    res=dict(t_ns=query,request_ns=start[:-1],submitted_ns=sent[:-1],source_ns=src,
             source_ids=np.array(SOURCES),kernel_mono_est_ns=wire,age_upper_ns=age,
             q_rad=q,goal_rad=goals[:-1],error_rad=goals[:-1]-q,
             width_m=grip[:,0:1]*1.e-6,goal_width_m=grip_values[grip_idx],
             grip_submitted_ns=grip_sent[grip_idx],grip_effort_counts=grip[:,1],
             current_i16=current,current_u16=(current&65535),current_A_sdk=current*.001,
             motor_rad_s=speed*.001,motor_position_counts=mpos,driver_C=drive,
             motor_C=motor,drive_status=flags,voltage_V=volts*.1,bus_current_counts=bus,
             controller=ctrl,grip_status=grip[:,2],end_xyz_m=pose[:,:3]*1.e-6,
             end_rpy_rad=np.deg2rad(pose[:,3:]*.001),valid=valid,segment=np.cumsum(cuts),
             history9=hist,history9_next=next_ok,position8=window_indices(valid,8,cuts),
             force_valid=np.zeros((n,3),dtype=bool))
    # Also align to the released OMX nominal 17 ms sampling period. Do not
    # interpolate, and distinguish an available target from one that already
    # preceded every selected fast observation at its kernel timestamp.
    grid=dict(x)
    gt=x['t_ns']
    earliest=gt-np.max(x['kernel_age_ns'][:,:14],axis=1)-uncertainty
    ok_fast,_=align(gt,earliest,a,75_000_000)
    ok_jaw,_=align(gt,earliest,g,60_000_000_000)
    armok,ai=align(gt,gt,a,75_000_000)
    jawok,gi=align(gt,gt,g,60_000_000_000)
    ok=armok & jawok & (gt<=sent[-1])
    cut17=np.r_[True,(np.diff(x["block"])!=0)|(np.diff(x["grid_index"])!=1)]
    strict=ok & ok_fast & ok_jaw
    hist17=window_indices(ok,9,cut17)
    next17=window_indices(ok,10,cut17)
    strict17=window_indices(strict,10,cut17)
    grid.update(valid=ok,post_command=strict,arm_source_row=np.where(ok,ai,-1),goal_table_rad=goals,
                arm_submitted_ns=sent,arm_request_ns=start,grip_goal_table_m=grip_values,
                grip_source_row=np.where(ok,gi,-1),grip_submitted_ns=grip_sent,
                history9=hist17,history9_next=next17,post_command_history9_next=strict17,
                position8=window_indices(ok,8,cut17),force_valid=np.zeros((len(ok),3),dtype=bool))
    for ix in (hist,next_ok):
        require(len(ix)>0 and valid[ix].all() and (np.diff(res['segment'][ix],axis=1)==0).all(),"window")
    span=np.ptp(np.degrees(q[valid]),axis=0)
    motion=np.ptp(np.degrees(goals),axis=0)
    meaningful=motion>1.
    require(np.all(span[meaningful]>motion[meaningful]*.70),"response too small")
    require(np.max(np.abs(np.degrees(q[-1])))<.31,"return position")
    require(np.allclose(x['t_ns'][next17][:,1:]-x['t_ns'][next17][:,:-1],17000000,rtol=0,atol=0),"grid time")
    if np.ptp(grip_values)>.005:
        require(np.ptp(grip[:,0])>np.ptp(grip_values)*1e6*.70,"jaw sweep not measured")
    with (p/'wrist.csv').open() as f:
        frames=np.array([[int(t[k]) for k in ("image_index","obs_ns","joint_ns","width_ns","ros_header_ns")]
                         for t in csv.DictReader(f)],dtype=np.int64)
    require(len(frames)>1 and np.all(np.diff(frames[:,1])>0) and np.all(np.diff(frames[:,0])==1),"image timeline")
    for channel in (res,grid):
        query_t=channel['t_ns']
        wi=np.searchsorted(frames[:,1],query_t,"right")-1
        keep=(wi>=0) & (query_t-frames[np.maximum(0,wi),1]<=150_000_000)
        channel.update(wrist_index=np.where(keep,wi,-1))
    path=dest/row['split']/row['id']
    path.mkdir(parents=True,exist_ok=False)
    save(path/'command.npz',**res)
    save(path/'nad17.npz',**grid)
    save(path/'wrist_clock.npz',index=frames[:,0],obs_ns=frames[:,1],joint_ns=frames[:,2],
         width_ns=frames[:,3],ros_header_ns=frames[:,4])
    info=dict(id=row['id'],family=row['family'],split=row['split'],capture_seconds=meta['seconds_requested'],
              frames=meta['packets'],checked_frames=sum(len(data[k]) for k in SOURCES),tx=delta['tx_packets'],
              arm_targets=len(a),grip_targets=len(g),intervals=n,matched=int(valid.sum()),history9=len(hist),
              history9_next=len(next_ok),rows17=int(ok.sum()),history9_17=len(hist17),history9_next_17=len(next17),strict_next_17=len(strict17),rgb=len(frames),rgb_matched=int((res['wrist_index'][valid]>=0).sum()),
              breaks=int(cuts.sum()),grid_breaks=int(cut17.sum()),width_span_mm=round(float(np.ptp(grip[:,0])/1e3),4),grip_median_mm=float(np.median(grip[:,0])/1000),
              max_abs_error_deg=float(np.max(np.abs(np.rad2deg(goals[:-1]-q)[valid]))),
              max_command_gap_ms=float(np.diff(sent).max()/1e6),motion_span_deg=span.round(4).tolist(),
              relative_root=str(path.relative_to(dest)),raw_file_sha256=meta["sha256"],
              command_sha256=sha(path/'command.npz'),grid_sha256=sha(path/'nad17.npz'))
    dump(path/'metadata.json',dict(**info,raw_session=p.name,design=row,force_reference=None,
                                 gripper_target_semantics="time-stamped submitted aperture, held until changed",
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
    keys='capture_seconds frames checked_frames tx arm_targets grip_targets intervals matched history9 history9_next rows17 history9_17 history9_next_17 strict_next_17 breaks grid_breaks rgb rgb_matched'.split()
    def group_total(rr):
        return dict(episodes=len(rr),**{k:sum(x[k] for x in rr) for k in keys})
    report=dict(total=group_total(rows),splits={s:group_total([r for r in rows if r['split']==s]) for s in ['train','validation','test']},
                families={s:group_total([r for r in rows if r['family']==s]) for s in sorted({r['family'] for r in rows})},
                max_command_gap_ms=max(r['max_command_gap_ms'] for r in rows),
                axis_peak_span_deg=np.array([r['motion_span_deg'] for r in rows]).max(axis=0).tolist(),
                motor_effort_calibrated=False,grip_motion_varied=True,force_reference=False,trained=False)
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
