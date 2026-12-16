"""Offline-only review of the supervised J1 out-and-return trial on 2026-12-16."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import json
import os
import struct
import numpy as np
from piper_offline import command_value, require, read_jsonl
from piper_passive import build, check_link, group, read_log, stats, window_indices, STATE, HIGH
from piper_targets import verify_source, align


def analyze(root, out):
    meta=verify_source(root)
    ctrl=json.loads((root/"controller.json").read_text())
    require(ctrl["motion_complete"] and not ctrl["simulated"] and not ctrl["gripper_commanded"]
            and ctrl["logger_exit"]==0,"not the completed arm-only session")
    commands=list(read_jsonl(root/"commands.jsonl"))
    with (root/"tx.csv").open() as f:
        tx=list(csv.DictReader(f))
    require(len(tx)==ctrl["submitted"]==664 and len(commands)==222,"unexpected traffic")
    delta=check_link(root,recorded_tx=len(tx))
    by_id=defaultdict(list)
    for row in tx:
        by_id[row["command_id"]].append(row)
        require(row["result"]=="host_submitted" and not row["error"],"submission failure")
    mode=commands.pop(0)
    require(mode["kind"]=="rate" and mode["actual"]==3 and mode["frames"]==1
            and tx[0]["command_id"]==mode["id"] and int(tx[0]["can_id"],0)==0x151
            and bytes.fromhex(tx[0]["data"])==bytes([1,1,3,0,0,0,0,0]),"unexpected setup")
    require(all(c["id"]==str(k) and c["kind"]=="arm" and c["source"]=="single_J1"
                for k,c in enumerate(commands)), "identity")
    require(all(int(r["command_id"])==i//3 for i,r in enumerate(tx[1:])),"interleaved controller")
    targets=np.degrees([command_value(c,by_id[c["id"]]) for c in commands])
    np.testing.assert_allclose(targets,np.degrees([c["requested"] for c in commands]),atol=1e-9,rtol=0)
    desired=targets[:,0]
    u=np.linspace(0.,1.,81)
    leg=np.round(3*u**3*(10-15*u+6*u**2),3)
    np.testing.assert_allclose(desired,np.r_[np.zeros(20),leg,np.full(20,3.),leg[-2::-1],np.zeros(20)],atol=1e-9)
    require(not np.any(targets[:,1:]), "unexpected targets outside J1")
    start=np.array([c["start_ns"] for c in commands],dtype=np.int64)
    sent=np.array([c["submitted_ns"] for c in commands],dtype=np.int64)
    clock=np.array(meta["clock_pairs"],dtype=np.int64)
    require(clock[0,2] < mode["start_ns"] <= mode["submitted_ns"] < start[0] < sent[-1] < clock[-1,0]
            and np.all(sent[:-1]<start[1:]),"unbounded interval")
    data,counts=read_log(root/"passive.csv.gz")
    require(sum(counts.values())==meta["packets"] and not meta["dropped"],"recorder loss")
    x,report=build(data,clock)
    offset=clock[:,1]-(clock[:,0]+clock[:,2])//2
    uncertainty=int(np.ptp(offset)+np.max(clock[:,2]-clock[:,0]))
    def times(k):
        host,wall=map(np.array,zip(*[(t,w) for t,w,_ in data[k]]))
        index=np.searchsorted(clock[:,2],host,"right")-1
        require(index.min()>=0,"clock map")
        return host,wall-offset[index]
    hi=group(data,HIGH,4_000_000)
    st=group(data,STATE,3_000_000)
    def observations(keys,ix):
        # The last frame must already be available. Never bridge a command in flight.
        end=times(keys[-1])[0][ix[:,-1]]
        first=times(keys[0])[1][ix[:,0]]-uncertainty
        last_index=np.searchsorted(end,start[1:],"left")-1
        require(last_index.min()>=0,"missing prior group")
        return end,first,last_index
    se,sb,si=observations(STATE,st)
    he,hb,hi_idx=observations(HIGH,hi)
    same=(sb[si]>=sent[:-1]) & (hb[hi_idx]>=sent[:-1])
    age=start[1:]-np.minimum(sb[si],hb[hi_idx])
    same &= (age<=20_000_000) & (np.diff(sent)<=75_000_000)
    order=window_indices(same,9)
    require(np.all(se[si]<start[1:]) and np.all(he[hi_idx]<start[1:]),"lookahead")
    q=np.column_stack([np.array([struct.unpack(">ii",v) for _,_,v in data[k]])[st[:,i]]
                       for i,k in enumerate(STATE[4:7],4)])/1000
    width=np.array([struct.unpack(">i",b[:4])[0] for _,_,b in data[0x2a8]])/1000
    pose=np.column_stack([np.array([struct.unpack(">ii",v) for _,_,v in data[k]])[st[:,i]]
                          for i,k in enumerate(STATE[1:4],1)])/1000
    speed,current,encoder=np.array([struct.unpack(">hhi",v) for _,_,v in data[0x251]]).T
    motor_t,motor_kernel=times(0x251)
    # 60 Hz diagnostic: select the position target before the earliest relevant
    # frame. Reject bins containing a new transmission or a stale goal.
    issued=[(c["start_ns"],c["submitted_ns"],c["id"],c["actual"]) for c in commands]
    first=x["t_ns"]-np.max(x["kernel_age_ns"][:,:14],axis=1)-uncertainty
    ok,matched=align(x["t_ns"],first,issued,75_000_000)
    ok &= x["t_ns"]<=sent[-1]
    win=x["history9"]
    full=win[ok[win].all(axis=1)]
    # Interpret the synchronized error relative to the last complete target.
    # This number includes physical response time and is not a learned-model error.
    idx=np.searchsorted(sent,sb,side="right")-1
    measured=(sb>=sent[0]) & (se<=sent[-1]) & (np.searchsorted(start,se,side="right")-1==idx)
    err=q[measured,0]-desired[idx[measured]]
    plateau=(sb>=sent[100]) & (se<start[120])
    final=sb>sent[-1]
    require(final.any() and plateau.any() and len(err)>0, "missing phase")
    spans=[(sent[j]-sent[i])/1e9 for i,j in ((20,100),(100,120),(120,200))]
    def relative(ns):
        return (ns-sent[0])/1e9
    def phase(a,b):
        use=(motor_kernel>=sent[a]) & (motor_t<sent[b])
        return dict(samples=int(use.sum()),signed_current_mA_median=float(np.median(current[use])),
                    motor_speed_rad_s_median=float(np.median(speed[use])*.001),
                    current_counts_range=[int(current[use].min()),int(current[use].max())])
    summary=dict(protocol="PiPER H J1 only, one no-payload sweep, 3 percent MOVE_J rate",
                 trials=1, logged_seconds=meta["seconds_requested"], nominal_leg_seconds=[4,1,4],
                 requested_peak_deg=3,actual_leg_seconds=spans,
                 command_span_seconds=(sent[-1]-sent[0])/1e9,
                 command_intervals_ms=stats(np.diff(sent)*1e-6),command_groups=len(sent),
                 position_tx=len(tx)-1,speed_setup_tx=1,gripper_tx=0,
                 controller_ack_per_command=False,link_delta=delta,
                 peak_deg=float(q[:,0].max()),minimum_deg=float(q[:,0].min()),
                 plateau_deg=stats(q[plateau,0]),plateau_shortfall_deg=round(3-np.median(q[plateau,0]),6),
                 final_deg=q[-1].tolist(),final_peak_abs_deg=float(np.abs(q[final]).max()),
                 other_axes_peak_abs_deg=float(np.abs(q[:,1:]).max()),gripper_mm=stats(width),
                 unique_J1_readings=len(np.unique(q[:,0])),max_flange_y_mm=float(pose[:,1].max()),
                 max_flange_z_span_mm=float(np.ptp(pose[:,2])),
                 max_controller_yaw_deg=float(pose[:,5].max()),
                 tracking=dict(samples=int(len(err)),abs_error_deg=stats(np.abs(err)),
                               MAE_deg=float(np.abs(err).mean()),RMSE_deg=float(np.sqrt(np.mean(err**2)))),
                 motor_J1=dict(outward=phase(20,100),hold=phase(100,120),inward=phase(120,200),
                               onboard_position_range=[int(encoder.min()),int(encoder.max())]),
                 captured_frames=meta["packets"],socket_drops=meta["dropped"],
                 checked_feedback_frames=sum(len(v) for v in data.values()),
                 complete_states=len(st),complete_motor_groups=len(hi),rows_60Hz=report["rows"],
                 breaks_60Hz=report["breaks_at_60hz"],feedback_history9=report["history9"],
                 grid_60Hz_eligible_arm_only_rows=int(ok.sum()),grid_60Hz_eligible_arm_only_history9=len(full),
                 command_grid=dict(possible=len(si),matched=int(same.sum()),history9=len(order),
                                   max_age_ms=float(age[same].max()*1e-6) if same.any() else None),
                 kernel_to_reader_ms=report["kernel_to_reader_ms"],status=report["flags_all_samples"],
                 force_reference=False,gripper_target_available=False,full_training_windows=0)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    (out/"result.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    with (out/"feedback.npz").open("xb") as f:
        np.savez_compressed(f,**x,arm_matched_grid=np.flatnonzero(ok),arm_command_index=matched[ok],
                            command_deg=targets,submitted_ns=sent,command_start_ns=start,strict_history9=full,
                            tick_history9=order,tick_ok=same,tick_state_group=si,tick_motor_group=hi_idx,
                            state_end_ns=se,state_start_lower_bound_ns=sb,state_q_deg=q,motor_group_end_ns=he,
                            motor_group_start_lower_bound_ns=hb,state_raw_index=st,high_raw_index=hi)
    with (out/"plot_arrays.npz").open("xb") as f:
        np.savez_compressed(f,t=relative(se),q=q[:,0],u=relative(sent),goal=desired,
                            m=relative(motor_t),i=current,w=speed*.001,yt=pose[:,1],limit=relative(sent[[20,100,120,200]]))
    return summary


if __name__=="__main__":
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    print(json.dumps(analyze(a.root,a.out),indent=2))
