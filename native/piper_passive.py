"""Offline review of PiPER H passive.csv.gz. No target inference or model calls."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import numpy as np

from piper_offline import decode, require

STATE = tuple(range(0x2A1, 0x2A9))
HIGH = tuple(range(0x251, 0x257))
LOW = tuple(range(0x261, 0x267))
SOURCES = STATE + HIGH + LOW
# Engineering screens for this logger only, in received monotonic time.
# They are neither drive tolerances nor a validated control period.
MAX_AGE = (10_000_000, 20_000_000, 75_000_000)
MAX_SPAN = (3_000_000, 4_000_000)


def read_log(path):
    data = defaultdict(list)
    ids = Counter()
    last_ns = drops = 0
    with gzip.open(path, "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            t, wall = int(r["mono_ns"]), int(r["kernel_wall_ns"])
            require(t > last_ns and wall > 0, "non-monotone receive clock or missing timestamp")
            last_ns = t
            drops = max(drops, int(r["rx_dropped_total"]))
            cid = int(r["can_id_raw"], 0)
            require(0 <= cid <= 0x7ff, "flagged or extended frame")
            b = bytes.fromhex(r["hex"])
            require(int(r["dlc"]) == len(b) <= 8, "DLC")
            ids[cid] += 1
            if cid in SOURCES:
                require(len(b) == 8, "short feedback")
                data[cid].append((t, wall, b))
    require(not drops, "socket overflow")
    require(all(len(data[k]) >= 2 for k in SOURCES), "missing feedback stream")
    return data, ids


def group(data, keys, span):
    # Match from each first ID to each immediately following ID. Do not use
    # a sample twice, cross another group start, or bridge a large gap.
    times = {k: np.array([r[0] for r in data[k]], dtype=np.int64) for k in keys}
    first = times[keys[0]]
    deadline = np.minimum(first + span, np.r_[first[1:] - 1, first[-1] + span])
    cols = [np.arange(len(first))]
    valid = np.ones(first.shape, dtype=bool)
    prev = first
    for k in keys[1:]:
        ts = times[k]
        j = np.searchsorted(ts, prev, side="right")
        valid &= j < len(ts)
        j = np.minimum(j, len(ts)-1)
        prev = ts[j]
        valid &= prev <= deadline
        valid &= np.searchsorted(ts, deadline, side="right") - np.searchsorted(ts, first) == 1
        cols.append(j)
    return np.column_stack(cols)[valid]


def latest(available, query):
    # -1 means nothing has arrived yet. Never backfill from the next packet.
    return np.searchsorted(available, query, side="right") - 1


def window_indices(valid, length, cut=None):
    require(len(valid) >= length, "recording too short")
    mask = np.lib.stride_tricks.sliding_window_view(valid, length).all(axis=1)
    if cut is not None:
        # A cut at i prevents an interval that started earlier from including i.
        block = np.cumsum(cut)
        mask &= block[length-1:] == block[:len(mask)]
    return np.flatnonzero(mask)[:, None] + np.arange(length)


def stats(values):
    return dict(zip(("min", "median", "p99", "max"),
                    np.percentile(values, [0, 50, 99, 100]).round(6).tolist()))


def check_link(root, *, recorded_tx=0):
    pre, post = [json.loads((root / (n + ".json")).read_text())[0] for n in ("before","after")]
    require(pre["ifindex"] == post["ifindex"], "interface changed")
    for net in (pre, post):
        info = net["linkinfo"]["info_data"]
        require(net["ifname"] == "can0" and "UP" in net["flags"] and
                info["state"] == "ERROR-ACTIVE" and info["bittiming"]["bitrate"] == 1_000_000,
                "link state or bitrate changed")
    delta = {direction + "_" + k: post["stats64"][direction][k] - pre["stats64"][direction][k]
             for direction in ("rx", "tx") for k in ("packets", "errors", "dropped")}
    require(delta["rx_packets"] > 0 and delta["tx_packets"] == recorded_tx and
            all(v == 0 for k, v in delta.items() if not k.endswith("_packets")),
            "unexplained TX traffic, drops or errors")
    return delta


def build(data, clock=None, *, step_ns=None):
    ts = {k: np.array([r[0] for r in data[k]], dtype=np.int64) for k in SOURCES}
    ticks = {}
    for k in SOURCES:
        wall = np.array([r[1] for r in data[k]], dtype=np.int64)
        dt = np.diff(ts[k])
        ticks[hex(k)] = dict(n=len(wall), hz=round((len(wall)-1)*1e9/(int(ts[k][-1])-int(ts[k][0])), 5),
                             host_ms=stats(dt / 1e6), kernel_ms=stats(np.diff(wall) / 1e6),
                             gaps_over_1p5_median=int(sum(dt > 1.5*np.median(dt))))
    # Grid anchored to the start of this recording, with a legacy 60 Hz default and optional integer-ns grid.
    left = min(x[0] for x in ts.values())
    right = max(x[-1] for x in ts.values())
    require(0 < right - left < 125_000_000_000, "invalid segment duration")
    if step_ns is None:
        t = left + np.arange((right-left)*60//10**9+1, dtype=np.int64)*10**9//60
    else:
        require(type(step_ns) is int and step_ns > 0, "positive grid period")
        t = np.arange(left, right+1, step_ns, dtype=np.int64)
    selections = []
    sizes = []
    for keys, span in zip((STATE, HIGH), MAX_SPAN):
        indices = group(data, keys, span)
        require(len(indices) > 0, "no ordered feedback groups")
        sizes.append(len(indices))
        j = latest(ts[keys[-1]][indices[:, -1]], t)
        selections.append(np.where(j[:, None] >= 0, indices[np.maximum(j, 0)], -1))
    selections.append(np.column_stack([latest(ts[k], t) for k in LOW]))
    sel = np.column_stack(selections)
    src = np.column_stack([ts[k][np.maximum(sel[:,i], 0)] for i,k in enumerate(SOURCES)])
    age = t[:,None] - src
    lim = np.repeat(MAX_AGE, [8, 6, 6])
    valid = ((sel >= 0) & (age >= 0) & (age <= lim)).all(axis=1)
    valid[1:] &= (~valid[:-1]) | (np.diff(src[:, :14], axis=0)>0).all(axis=1)
    # Screen both clocks, including stalls that fall between two grid ticks.
    cut = np.zeros(len(t), dtype=bool)
    delays = []
    kernel_age = None
    if clock is not None:
        require(np.all(clock[:, 2] >= clock[:, 0]) and np.all(np.diff(clock[:, 2]) > 0),
                "clock bracket")
        offset = clock[:,1] - (clock[:,0]+clock[:,2])//2
        require(np.ptp(offset) < 1_000_000, "wall-clock jump")
        kernel_age = np.zeros_like(src)
    for i,k in enumerate(SOURCES):
        wall = np.array([r[1] for r in data[k]], dtype=np.int64)
        for stamps in (ts[k], wall):
            dt = np.diff(stamps)
            require(np.all(dt>0), "non-monotone stream")
            gap = ts[k][1:][dt>1.5*np.median(dt)]
            cut[np.searchsorted(t, gap[gap<=t[-1]])] = True
        if clock is not None:
            j = latest(clock[:,2], ts[k])
            require(np.all(j>=0), "no preceding clock pair")
            lag = ts[k] - wall + offset[j]
            require(np.min(lag)>=-100_000, "inconsistent clocks")
            delays.append(lag)
            kernel_age[:,i] = age[:,i] + lag[np.maximum(sel[:,i],0)]
    if clock is not None:
        valid &= (kernel_age <= lim).all(axis=1)
    which = np.flatnonzero(valid)
    require(len(which) >= 9, "no usable history")
    remap = np.cumsum(valid) - 1
    out = dict(t_ns=t[valid], source_ns=src[valid], source_ids=np.array(SOURCES),
               grid_index=which, block=np.cumsum(cut)[valid],
               history9=remap[window_indices(valid, 9, cut)],
               position8=remap[window_indices(valid, 8, cut)])
    if kernel_age is not None:
        out["kernel_age_ns"] = kernel_age[valid]
    require(len(out["history9"]) > 0, "no contiguous nine-sample segment")
    # Inspect every status record, including between grid samples.
    status = [decode(0x2a1, b) for _,_,b in data[0x2a1]]
    grip = [decode(0x2a8, b) for _,_,b in data[0x2a8]]
    lo = [[decode(k, b) for _,_,b in data[k]] for k in LOW]
    hi = [[decode(k, b) for _,_,b in data[k]] for k in HIGH]
    require(all(r["width_m"] is not None for r in grip), "non-width gripper frame")
    require(all(r["arm_status"] == 0 and r["fault_word"] == 0 for r in status)
            and all(r["status"] & 0xbf == 0 for axis in lo for r in axis)
            and all(r["status"] & 0xbf == 0 for r in grip), "status change or fault, inspect raw data")

    # The array stores feedback only. Unknown targets, efforts and labels have no columns.
    picks = sel[valid].T
    joints = [np.array([decode(k,b)["joints_rad"] for _,_,b in data[k]]) for k in STATE[4:7]]
    out["q_rad"] = np.column_stack([x[j] for x,j in zip(joints, picks[4:7])])
    pose = [np.array([struct.unpack(">ii",b) for _,_,b in data[k]]) for k in STATE[1:4]]
    state = np.column_stack([x[j] for x,j in zip(pose, picks[1:4])])
    out.update(end_m=state[:,:3]*1e-6, rpy_rad=np.deg2rad(state[:,3:]*1e-3))
    for name in ("width_m", "effort_counts", "status"):
        out["grip_"+name] = np.array([r[name] for r in grip])[picks[7]]
    for name in ("ctrl", "mode", "motion", "teach", "arm_status", "fault_word"):
        out[name] = np.array([r[name] for r in status])[picks[0]]
    for group_rows, fields, which_cols in (
            (hi, ("current_i16", "current_u16", "motor_rad_s", "position_counts"), picks[8:14]),
            (lo, ("voltage_V", "motor_C", "driver_C", "status", "bus_current_counts"), picks[14:])):
        for name in fields:
            key = "drive_status" if name == "status" else name
            out[key] = np.column_stack([np.array([r[name] for r in axis])[j]
                                         for axis,j in zip(group_rows, which_cols)])
    require(all(np.isfinite(a).all() for a in out.values()), "non-finite output")
    require(np.all(out["source_ns"] <= out["t_ns"][:, None]), "future source")
    ranges = {}
    for key in ("q_rad", "grip_width_m", "end_m", "rpy_rad", "current_i16",
                "motor_rad_s", "voltage_V", "driver_C", "motor_C"):
        x = out[key]
        ranges[key] = [x.min(axis=0).tolist(), x.max(axis=0).tolist()]
    ages = {name: stats(age[valid, sl].max(axis=1)*1e-6)
            for name,sl in zip(("state","motor","driver"),(slice(8),slice(8,14),slice(14,20)))}
    summary = dict(streams=ticks, grid_hz=60 if step_ns is None else 1e9/step_ns, grid_total=len(t),
                   state_groups=sizes[0], motor_groups=sizes[1],
                   rows=len(which), first_grid_index=int(which[0]),
                   discarded_after_start=int(len(t)-len(which)-which[0]),
                   history9=len(out["history9"]), position8=len(out["position8"]),
                   age_ms=ages, ranges=ranges, flags_all_samples=dict(
                       controller={k:sorted({r[k] for r in status}) for k in status[0]},
                       drive=[sorted({r["status"] for r in axis}) for axis in lo],
                       gripper=sorted({r["status"] for r in grip})),
                   no_future_sources=True, actual_command_recorded=False,
                   external_force_reference=False, eligible_training_windows=0,
                   authorization_to_move=False, readiness="feedback_only")
    summary["breaks_at_60hz" if step_ns is None else "grid_breaks"] = int(cut.sum())
    summary["host_intervals_screened"] = sum(v["gaps_over_1p5_median"] for v in ticks.values())
    if kernel_age is not None:
        delay = np.concatenate(delays)
        summary["kernel_to_reader_ms"] = stats(delay/1e6)
        summary["delayed_over_5ms"] = int((delay>5_000_000).sum())
        summary["kernel_age_ms"] = {name:stats(kernel_age[valid,sl].max(axis=1)*1e-6)
                                    for name,sl in zip(("state","motor","driver"),
                                                       (slice(8),slice(8,14),slice(14,20)))}
    return out, summary


def review(root, dest):
    delta = check_link(root)
    path = root / "passive.csv.gz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = None
    if (root / "session.json").exists():
        meta = json.loads((root / "session.json").read_text())
        require(digest == meta["sha256"], "raw hash")
    else:
        require(digest == (root / "packed.sha256").read_text().split()[0], "legacy hash")
    data, counts = read_log(path)
    if meta:
        require(sum(counts.values()) == meta["packets"] and meta["dropped"] == 0, "frame count")
    require(not any(counts[k] for k in (0x155,0x156,0x157,0x159)), "observed goal frame")
    out, summary = build(data, np.asarray(meta["clock_pairs"],dtype=np.int64) if meta else None)
    summary.update(link_delta=delta, total_rx=sum(counts.values()),
                   frames_by_id={hex(k):v for k,v in sorted(counts.items())}, socket_drops=0)
    if meta:
        clock = np.asarray(meta["clock_pairs"],dtype=np.int64)
        offset = clock[:,1] - (clock[:,0]+clock[:,2])//2
        summary["max_clock_bracket_us"] = float((clock[:,2]-clock[:,0]).max()/1e3)
        summary["offset_span_ms"] = float(np.ptp(offset)/1e6)
    dest.mkdir(parents=True, exist_ok=False, mode=0o700)
    with (dest / "feedback.npz").open("xb") as f:
        np.savez_compressed(f, **out)
    with (dest / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    with (dest / "inputs.sha256").open("x") as f:
        for file in (path, root/"before.json", root/"after.json", dest/"feedback.npz", dest/"summary.json"):
            print(hashlib.sha256(file.read_bytes()).hexdigest(), " "+os.path.relpath(file, dest), file=f)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    r = review(a.root, a.out or a.root/"review")
    print(json.dumps({k:v for k,v in r.items() if k not in ("streams","ranges","frames_by_id")},indent=2))
