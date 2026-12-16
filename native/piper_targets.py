"""Offline-only join of a single recorder session with independent controller receipts."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from piper_offline import command_value, read_jsonl, require
from piper_passive import build, check_link, latest, read_log


def target_rows(commands, tx):
    by_id = defaultdict(list)
    for r in tx:
        by_id[r["command_id"]].append(r)
    issued = {"arm": [], "grip": []}
    seen = set()
    last = -1
    for cmd in commands:
        ident, kind = cmd["id"], cmd["kind"]
        require(ident and ident not in seen and kind in issued, "duplicate or non-position command")
        require(cmd["source"] and cmd["requested"] is not None, "missing source or request")
        require(last <= cmd["start_ns"] <= cmd["submitted_ns"], "overlapping commands")
        last = cmd["submitted_ns"]
        seen.add(ident)
        value = command_value(cmd, by_id[ident])
        require(np.isfinite(value).all(), "non-finite target")
        issued[kind].append((cmd["start_ns"], last, ident, value))
    require(set(by_id) == seen and all(issued.values()), "orphan TX or missing channel")
    return issued


def align(t, first_rx, issued, age_limit_ns):
    require(type(age_limit_ns) is int and age_limit_ns>0, "target age")
    starts = np.array([r[0] for r in issued])
    ends = np.array([r[1] for r in issued])
    require(np.all(np.diff(ends)>0) and np.all(starts<=ends), "invalid command clock")
    # The entire feedback group must follow an already submitted goal. Ignore
    # a row if a new command started before the query, even if still in flight.
    j = latest(ends, first_rx)
    i = np.maximum(j,0)
    ok = (j>=0) & (t>=first_rx) & (latest(starts,t)==j) & (t-ends[i]<=age_limit_ns)
    return ok, i


def verify_source(root):
    meta = json.loads((root/"session.json").read_text())
    receipt = json.loads((root/"controller.json").read_text())
    require(receipt["boot"] == meta["boot"] and receipt["session"] == root.name
            and receipt["clock"] == "monotonic_ns" and receipt["device"] == meta["device"] == "can0",
            "session identity or clock")
    for name, expected in [("passive.csv.gz",meta["sha256"]),("commands.jsonl",receipt["commands_sha256"]),
                           ("tx.csv",receipt["tx_sha256"])]:
        require(hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, "input digest")
    return meta


def correlate(root, arm_ns, grip_ns, out):
    meta = verify_source(root)
    with (root/"tx.csv").open() as f:
        tx = list(csv.DictReader(f))
    commands = list(read_jsonl(root/"commands.jsonl"))
    issued = target_rows(commands, tx)
    check_link(root, recorded_tx=len(tx))
    data, counts = read_log(root/"passive.csv.gz")
    require(sum(counts.values())==meta["packets"] and not meta["dropped"],"capture incomplete")
    clock = np.asarray(meta["clock_pairs"],dtype=np.int64)
    require(clock[0,2]<=commands[0]["start_ns"] and commands[-1]["submitted_ns"]<=clock[-1,0],
            "command outside capture")
    x,_ = build(data,clock)
    # Use the kernel receive time estimate, minus the largest observed clock
    # bracket and offset range, not the time the process drained its backlog.
    t = x["t_ns"]
    offset = clock[:,1]-(clock[:,0]+clock[:,2])//2
    uncertainty = int(np.max(clock[:,2]-clock[:,0])+np.ptp(offset))
    first = t - np.max(x["kernel_age_ns"][:,:14],axis=1) - uncertainty
    joint, i = align(t,first,issued["arm"],arm_ns)
    grip, j = align(t,first,issued["grip"],grip_ns)
    valid = joint & grip
    # Reset linkage at any observation gap. Never lift a pre-gap target into a new block.
    grid_jump = np.diff(x["grid_index"])!=1
    start = np.r_[True,grid_jump | (np.diff(x["block"])!=0)]
    block_start = np.maximum.accumulate(np.where(start,first,0))
    for k,index in (("arm",i),("grip",j)):
        began = np.asarray([r[0] for r in issued[k]])[index]
        valid &= (block_start==block_start[0]) | (began>=block_start)
    win = x["history9"]
    candidate = win[valid[win].all(axis=1)]
    require(len(candidate)>0, "no continuous nine-step target coverage")
    out.mkdir(exist_ok=False,parents=True,mode=0o700)
    arrays = {"candidate_indices":candidate,"feedback_rows":np.flatnonzero(valid)}
    for k,index in (("arm",i),("grip",j)):
        chosen = [issued[k][u] for u in index[valid]]
        arrays[k+"_submission_ns"] = np.array([r[1] for r in chosen])
        arrays[k+"_command_id"] = np.array([r[2] for r in chosen],dtype=str)
        arrays[k+"_goal"] = np.array([r[3] for r in chosen])
    with (out/"candidates.npz").open("xb") as f:
        np.savez_compressed(f,**x,**arrays)
    result = dict(complete_rows=int(valid.sum()),candidate_windows=len(candidate),
                  arm_max_age_ns=arm_ns,grip_max_age_ns=grip_ns,
                  controller_acceptance_verified=False,labels_verified=False,
                  training_authorized=False,eligible_training_windows=0)
    (out/"targets.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm-max-age-ns",type=int,required=True)
    p.add_argument("--grip-max-age-ns",type=int,required=True)
    a = p.parse_args()
    print(json.dumps(correlate(a.root,a.arm_max_age_ns,a.grip_max_age_ns,a.out)))
