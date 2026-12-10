"""OMX R1 measured-state evaluation. Default is a read-only plan. Run on an idle WSL R1.
Requires a trusted, pinned checkout and the original R1 environment. No robot interfaces.
Python 3.10+, numpy, PyYAML. --run-new also needs the author's installed inference deps.
"""
from pathlib import Path
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
import yaml

REV = "3926da3d8631fbe7d7f42ac6f6d116608a001d03"
SPEC = {
    "weight_all": (9, 7239, "omx_weight_all_ema.pkl",
                   "e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b",
                   "661dcce5c756e32e6eca565d11f26ac1c4b3333655b793183659bd7784cfad69"),
    "force_sensor": (12, 7798, "omx_force_sensor.pkl",
                    "edceee654507303227c2247217bf643aa316103e0b8b32b6df45c32c603b3776",
                    "a09b50080df7d03b6e5a17f5920b720b1a3cb543a24debee0202f9d2119fbc9a"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(src):
    jobs = []
    for group, (count, total, name, _, cfgsha) in SPEC.items():
        cfg = src/"configs"/(group+".yaml")
        if sha(cfg) != cfgsha:
            raise ValueError(f"Unexpected config {cfg.name}")
        jobspec = yaml.safe_load(cfg.read_text())["test_datasets"]
        steps = 0
        for task, rel in jobspec.items():
            with (src/rel).open(newline="") as f:
                n = sum(1 for _ in csv.DictReader(f))-1
            if n <= 0:
                raise ValueError(task)
            steps += n
            jobs.append((group, task, rel, n, name))
        if len(jobspec) != count or steps != total:
            raise ValueError((group, len(jobspec), steps))
    return jobs


def read_inputs(src, rel):
    with (src/rel).open(newline="") as f:
        rows = list(csv.DictReader(f))[:-1]
    def cols(fields):
        return np.array([[float(r[k]) for k in fields] for r in rows])
    t = cols(["timestamp"]).ravel()
    raw = cols(["force_x", "force_y", "force_z"])
    vel = cols(["vel1", "vel2", "vel3", "vel4"])
    if not all(np.isfinite(a).all() for a in (raw, t, vel)) or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid CSV inputs")
    return t, raw, vel


def score(path, inputs, measured, weight):
    t, raw, vel = inputs
    ref = np.where(raw == -999, 0., raw)
    with np.load(path, allow_pickle=False) as d:
        if ("sim_q" in d) == measured:
            raise ValueError("Wrong NPZ mode")
        pred, truth, gate = [d[k].astype(float) for k in ("force_pred", "force_gt", "gate")]
    if pred.shape != ref.shape or truth.shape != ref.shape or gate.shape != (len(t),):
        raise ValueError("Mismatched arrays")
    if not all(np.isfinite(a).all() for a in (pred, truth, gate)) or np.any((gate < 0) | (gate > 1)):
        raise ValueError("Invalid force or gate")
    np.testing.assert_allclose(truth, ref, rtol=1e-5, atol=1e-5)
    err = np.abs(pred-ref)
    on = np.linalg.norm(ref, axis=1) > .01
    g = gate > .5
    def mean(a):
        return float(a.mean()) if a.size else None
    result = dict(xyz_N=mean(err), Fz_N=mean(err[:,2]), positive=int(on.sum()),
                  tp=int((on & g).sum()), fn=int((on & ~g).sum()),
                  gate_on_nonpositive=int((~on & g).sum()), nonpositive=int((~on).sum()),
                  missing_z=int((raw[:,2] == -999).sum()), npz_sha256=sha(path))
    if not weight:
        return result
    tagged = ref[:,2] != 0
    slow = (np.max(abs(vel), axis=1)<.05) & tagged
    quiet = np.convolve(slow.astype(int), np.ones(11, dtype=int), mode="same") == 11
    edges = np.where(tagged[1:] != tagged[:-1])[0]+1
    events = []
    for i in edges:
        candidates = [j for j in range(1,len(t)-2) if abs(t[j]-t[i])<=.5
                      and g[j-1]!=tagged[i] and np.all(g[j:j+3]==tagged[i])]
        j = min(candidates, key=lambda j:abs(t[j]-t[i])) if candidates else None
        events.append(dict(on=bool(tagged[i]), reference_s=float(t[i]),
                           gate_s=None if j is None else float(t[j]),
                           delta_ms=None if j is None else float(1000*(t[j]-t[i]))))
    # Retrospective partition around nominal transitions. Never a causal online input.
    far = np.ones(len(t), dtype=bool)
    for i in edges:
        far &= abs(t-t[i]) > .5
    for label, mask in [("tagged",tagged), ("quiet_tagged",quiet), ("near_edge",~far),
                        ("tagged_far_from_edge",tagged & far), ("unmarked",~tagged)]:
        result[label] = dict(n=int(mask.sum()), Fz_N=mean(err[mask,2]))
    result["events"]=events
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("r1", type=Path, help="NA-R1-... directory")
    p.add_argument("--run-new", type=Path, help="Explicit opt-in, use a NEW sibling folder")
    args=p.parse_args()
    r=args.r1.resolve()
    src=r/"upstream/NeuralActuator"
    jobs=plan(src)
    print(f"Plan only until --run-new is provided. {len(jobs)} CSVs, {sum(x[3] for x in jobs)} steps.")
    if args.run_new is None:
        return
    dest=args.run_new.resolve()
    if dest.parent != r.parent or dest.exists() or dest.name.startswith("NA-R"):
        raise ValueError("Use a new non-NA-R directory next to the R1 run")
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=src,text=True).strip()!=REV:
        raise ValueError("Unverified checkout")
    subprocess.run(["git","diff","--exit-code","HEAD","--","."],cwd=src,check=True)
    for group, (_, _, name, expected, _) in SPEC.items():
        if sha(src/"checkpoints"/name) != expected:
            raise ValueError(f"Checkpoint mismatch for {group}")
    # Existing project queues hold this same advisory lock. Fail immediately if busy.
    with (r/".single-gpu-lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest.mkdir()
        env=dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false",PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH",None)
        env.pop("PYTHONHOME",None)
        results=[]
        for group,task,rel,n,name in jobs:
            print(group,task,n,flush=True)
            f=dest/(task+".npz")
            args0=[sys.executable,"-B","infer_actuator.py","--robot","omx","--checkpoint","checkpoints/"+name,
                   "--config","configs/"+group+".yaml","--csv",rel,"--force_only","--out",str(f)]
            with (dest/(task+".log")).open("x") as log:
                subprocess.run(args0,cwd=src,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            data=read_inputs(src,rel)
            roll=src/"outputs"/(group+"_rollouts")/(task+"_rollout.npz")
            result=dict(group=group,task=task,n=n,source=rel,csv_sha256=sha(src/rel),
                        checkpoint=name,checkpoint_sha256=SPEC[group][3],
                        force_only=score(f,data,True,group=="weight_all"),
                        rollout=score(roll,data,False,group=="weight_all"))
            results.append(result)
            (dest/(task+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        (dest/"paired.json").write_text(json.dumps(dict(rev=REV,results=results),indent=2,allow_nan=False)+"\n")
        print("Completed paired.json. Compare six contacts separately from their six reference files.")


if __name__=="__main__":
    main()
