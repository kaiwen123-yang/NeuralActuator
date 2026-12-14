"""Compare the matched 8/10 and 3/7 task subsets, without scoring either as a formal result."""
from pathlib import Path
from statistics import mean
import csv,hashlib,json
BASE=Path(__file__).resolve().parents[1]/"reports"
OUT=BASE/"server96/parallel/fu-20261214"
def tab(file):
    with file.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream,delimiter="\t"))
def build():
    source=tab(BASE/"dev2/r1/paper_cells.tsv")
    j=["J%d_deg"%i for i in range(1,5)]
    rows=[]
    for case,table,ver in [("F1","3","3.17.0"),("U1","5","3.10.0")]:
        names={r["task"] for r in source if r["table"]==table and r["reference"]=="paper"}
        if case=="F1":
            names-={"joint_sweep_motor15","pick_place_empty"}
            assert len(names)==8
        else:
            names={n for n in names if n.startswith("go_up_stay_")}
            assert names=={"go_up_stay_%dg"%n for n in (200,300,400)}
        metrics=j+["finger_mm"]+([] if case=="F1" else ["xyz_N"])
        paper=[r for r in source if r["reference"]=="paper" and r["table"]==table and r["task"] in names]
        for window in ("100","300","600"):
            def record(label,cells):
                assert set(cells)=={(n,k) for n in names for k in metrics}
                scores={k:mean(cells[n,k] for n in sorted(names)) for k in metrics}
                rows.append(dict(job=case,table=table,window=window,tasks=len(names),role=label,arm_deg=mean(scores[k] for k in j),
                                  **scores,diagnostic=True,formal=False))
            record("paper_subset",{(r["task"],r["metric"]):float(r["published"]) for r in paper if r["window"]==window})
            for role in ["best_test","last","public"]+(["W4"] if case=="F1" else []):
                folder=OUT/f"{case}-{role}-raw-{ver}"
                path=folder/"tasks.tsv"
                receipt=json.loads((folder/"check.json").read_bytes())
                assert receipt["complete"] and receipt["diagnostic_only"] and not receipt["exit"]
                assert hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==receipt["tasks_sha256"]
                data=[r for r in tab(path) if r["window"]==window and r["task"]!="go_up_and_stay_still_no_force"]
                assert len(data)==len(names) and all(r["n"]==window for r in data)
                record(role,{(r["task"].replace("go_up_and_stay_still_with_object_","go_up_stay_"),k):float(r[k])
                             for r in data for k in metrics})
    with (OUT/"paper-subsets.tsv").open("w",encoding="utf8",newline="") as out:
        t=csv.DictWriter(out,fieldnames=list(rows[-1]),delimiter="\t",lineterminator="\n",restval="NA")
        t.writeheader()
        t.writerows(rows)
if __name__=="__main__":build()
