"""Check R1 artifacts and report measured MAEs. No hardware, training or pass claim."""
from pathlib import Path
from statistics import fmean
import argparse
import json
import math
import numpy as np

COUNTS = {"weight_all":9, "force_sensor":12, "no_load_no_gripper":8,
          "no_load_with_gripper":2, "motor_condition":4, "so101_weight":6,
          "franka_lift_hold":5}

def number(x):
    if not isinstance(x,(float,int)) or not math.isfinite(x) or x < 0:
        raise ValueError(f"Invalid absolute error: {x}")
    return x

def check(run,mode):
    out = run/"upstream"/"NeuralActuator"/"outputs"
    audit = json.loads((run/"raw_audit"/"summary.json").read_text())
    if audit["local_files_hashed"] != 485:
        raise ValueError("Missing full 485-file audit")
    stats = json.loads((run/"weight_metrics"/"summary.json").read_text())["seven_task_equal_weight_N"]
    metrics = {name:number(stats[name]) for name in
               ("xyz_100_N","xyz_300_N","xyz_600_N","z_full_N","z_tagged_N")}
    checked = {}
    for name,n in COUNTS.items():
        if mode=="core" and name not in {"weight_all","force_sensor"}:
            continue
        result=json.loads((out/f"{name}_eval.json").read_text())
        tasks={k:v for k,v in result.items() if k!="AVERAGE" and not k.startswith("CLASSIFICATION_") and isinstance(v,dict) and "n_steps" in v}
        if len(tasks)!=n:
            raise ValueError(f"{name}: expected {n} tasks, found {len(tasks)}")
        for row in tasks.values():
            if row["n_steps"]<=0:
                raise ValueError(f"{name}: invalid rollout length")
            for key,value in row.items():
                if key.startswith(("J","Force")) and key!="ForceAxis":
                    number(value)
            if name in ("weight_all","force_sensor","so101_weight","franka_lift_hold"):
                number(row["Force@100"])
        checked[name]=len(tasks)
        if name=="force_sensor":
            for ref,label in ((False,"contact"),(True,"reference")):
                group=[v for k,v in tasks.items() if k.endswith("_ref")==ref]
                if len(group)!=6:
                    raise ValueError("Check the six contact/reference pairs")
                metrics["six_direction_"+label+"_100_N"]=fmean(number(r["Force@100"]) for r in group)
        if name=="weight_all":
            loaded=[v for k,v in tasks.items() if "no_force" not in k]
            if len(loaded)!=7:
                raise ValueError("Wrong payload subset")
            for h in (100,300,600):
                if not math.isclose(metrics[f"xyz_{h}_N"],fmean(r[f"Force@{h}"] for r in loaded),abs_tol=1e-5,rel_tol=1e-5):
                    raise ValueError(f"JSON vs NPZ mismatch at horizon {h}")
    with np.load(out/"pick_place_500g_measured.npz",allow_pickle=False) as data:
        pred=data["force_pred"]
        if pred.ndim!=2 or pred.shape[1]!=3 or len(pred)==0 or not np.isfinite(pred).all():
            raise ValueError("Invalid measured-state force-only prediction")
    return {"stage":"R1","mode":mode,"checked_task_counts":checked,
            "weight_and_direction_rollout_mae_N":metrics,"force_only_frames":len(pred),
            "scope":"Artifact checks only. Original-paper and release agreement require separate comparison."}

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("mode",choices=["core","all"])
    args=ap.parse_args()
    text=json.dumps(check(args.run,args.mode),indent=2,allow_nan=False)
    (args.run/"R1_summary.json").write_text(text+"\n")
    print(text)
