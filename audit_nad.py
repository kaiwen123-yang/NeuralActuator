"""Check pinned NAD identities and label coverage without a model or robot.
Only the optional --rollouts step imports numpy. All row numbers start at 1.
"""
from pathlib import Path
from collections import defaultdict
from statistics import fmean
import argparse, csv, hashlib, json, math

HERE = Path(__file__).resolve().parent
REV = "541a93aac4368e73883e86a51f31a7add6bde059"
WEIGHT = {f"pick_place_{m}g": f"data/weight/pick_place_object_{m}g/test/001.csv"
          for m in (200,300,400,500)}
WEIGHT.update({f"go_up_stay_{m}g": f"data/weight/go_up_and_stay_still_with_object_{m}g/test/001.csv"
               for m in (200,300,400)})
WEIGHT.update({"pick_place_no_force": "data/weight/pick_place_no_force/test/001.csv",
               "go_up_stay_no_force": "data/weight/go_up_and_stay_still_no_force/test/001.csv"})

def blob(path):
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def table(dest, data):
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def eval_rollouts(src, rollouts, out):
    import numpy as np
    metrics=[]
    for key,rel in WEIGHT.items():
        rec=rows(src/rel)[:-1]
        g=np.array([[float(r["force_"+ax]) for ax in "xyz"] for r in rec])
        on=(g[:,2]!=-999)&(g[:,2]!=0)
        g[g==-999]=0
        with np.load(rollouts/(key+"_rollout.npz"),allow_pickle=False) as d:
            pred=d["force_pred"]
            if pred.shape!=g.shape or not np.isfinite(pred).all() or not np.allclose(d["force_gt"],g,atol=1e-5):
                raise ValueError("Check force length, NaN, alignment or label mapping: "+key)
        err=np.abs(pred-g)
        line=dict(task=key,steps=len(g),tagged_steps=int(on.sum()))
        for n in (100,300,600):
            line[f"xyz_{n}_N"]=float(err[:n].mean())
            line[f"z_{n}_N"]=float(err[:n,2].mean())
        line.update(xyz_full_N=float(err.mean()),z_full_N=float(err[:,2].mean()),
                    z_tagged_N=float(err[on,2].mean()) if on.any() else None,
                    z_untagged_abs_N=float(np.abs(pred[~on,2]).mean()) if (~on).any() else None)
        metrics.append(line)
    table(out/"extra_metrics.csv",metrics)
    seven=[m for m in metrics if m["tagged_steps"]]
    if len(seven)!=7: raise ValueError("Expected 7 payload task types")
    return {k:fmean(r[k] for r in seven) for k in seven[0] if k.endswith("_N") and k!="z_untagged_abs_N"}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Official NeuralActuator directory containing data/")
    parser.add_argument("out",type=Path,help="A new or empty result directory")
    parser.add_argument("--full",action="store_true",help="Verify ALL 485 CSV blobs on disk")
    parser.add_argument("--rollouts",type=Path,help="Optional outputs/weight_all_rollouts directory")
    args=parser.parse_args()
    root=args.source
    out=args.out
    if out.exists() and any(out.iterdir()): raise FileExistsError("Use an empty results folder")
    out.mkdir(parents=True,exist_ok=True)
    manifest={}
    byhash=defaultdict(list)
    for line in (HERE/"csv_git_blobs.txt").read_text().splitlines():
        h,name=line.split("  ",1)
        byhash[h].append(name)
        manifest[name]=h
    cross={h:paths for h,paths in byhash.items() if len({Path(k).parent.name for k in paths})>1}
    check=set(manifest) if args.full else set(WEIGHT.values())|{p for v in cross.values() for p in v}|{
        p for p in manifest if p.startswith("data/force_sensor/") and "/test/" in p}
    for name in sorted(check):
        if blob(root/name)!=manifest[name]:
            raise ValueError("Unexpected CSV bytes, check pinned Git and line endings: "+name)
    summary=dict(manifest_revision=REV,manifest_paths=len(manifest),distinct_blobs=len(byhash),
                 local_files_hashed=len(check),cross_split_exact_matches=cross)
    labels=[]
    for key, rel in WEIGHT.items():
        data=rows(root/rel)
        z=[float(r["force_z"]) for r in data]
        valid=[n for n,v in enumerate(z) if math.isfinite(v) and v not in (-999,0)]
        i=valid[0] if valid else None
        rec=dict(task=key,rows=len(z),first_tagged_row=i+1 if i is not None else "",
                 first_tagged_s=round(float(data[i]["timestamp"]),6) if i is not None else "",
                 tagged_100=sum(n<100 for n in valid),tagged_300=sum(n<300 for n in valid),
                 tagged_600=sum(n<600 for n in valid),tagged_csv=len(valid),tagged_eval=sum(n<len(z)-1 for n in valid))
        labels.append(rec)
    table(out/"payload_windows.csv",labels)
    summary["tagged_in_seven_tasks"]={str(n):[sum(r[f"tagged_{n}"] for r in labels),7*n] for n in (100,300,600)}
    pairs=[]
    for axis in "xyz":
        for sign in ("plus","minus"):
            tag=f"force_{axis}_{sign}"
            a,b=(rows(root/"data"/"force_sensor"/(tag+suffix)/"test"/"001.csv") for suffix in ("","_ref"))
            n=min(len(a),len(b))
            diff=fmean(abs(float(a[i][f"goal_pos{j}"])-float(b[i][f"goal_pos{j}"])) for i in range(n) for j in range(1,6))
            pairs.append(dict(task=tag,contact_rows=len(a),ref_rows=len(b),paired_prefix=n,
                              goal_mae_rad=diff,mean_temp1_delta_C=round(fmean(float(t["temp1"]) for t in a)-fmean(float(t["temp1"]) for t in b),5)))
    table(out/"direction_pairs.csv",pairs)
    if args.rollouts:
        summary["seven_task_equal_weight_N"]=eval_rollouts(root,args.rollouts,out)
    txt=json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)
    (out/"summary.json").write_text(txt+"\n")
    print(txt)
if __name__=="__main__": main()
