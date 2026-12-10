"""Synthetic results only. Exercise positive and negative checks with no downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from check_r1 import COUNTS,check

def metadata(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))

def run_test():
    with TemporaryDirectory() as d:
        run=Path(d)
        out=run/"upstream"/"NeuralActuator"/"outputs"
        metadata(run/"raw_audit"/"summary.json",{"local_files_hashed":485})
        metrics={k:0.1 for k in ("xyz_100_N","xyz_300_N","xyz_600_N","z_full_N","z_tagged_N")}
        metadata(run/"weight_metrics"/"summary.json",{"seven_task_equal_weight_N":metrics})
        for name,n in COUNTS.items():
            rows={}
            for i in range(n):
                label=str(i)
                if name=="weight_all" and i<2: label+="_no_force"
                if name=="force_sensor" and i<6: label+="_ref"
                rows[label]={"n_steps":650,"J1":0.2,"Force@100":0.1,"Force@300":0.1,"Force@600":0.1}
            rows["AVERAGE"]={"n_steps":1000,"J1":0.2}
            metadata(out/f"{name}_eval.json",rows)
        np.savez(out/"pick_place_500g_measured.npz",force_pred=np.zeros((4,3)))
        assert len(check(run,"core")["checked_task_counts"])==2
        assert sum(check(run,"all")["checked_task_counts"].values())==46
        metrics["xyz_100_N"]=1.0
        metadata(run/"weight_metrics"/"summary.json",{"seven_task_equal_weight_N":metrics})
        try:
            check(run,"all")
        except ValueError as exc:
            assert "JSON vs NPZ" in str(exc)
        else:
            raise AssertionError("inconsistent metrics accepted")
    print("PASS. Synthetic R1 artifacts, both modes and mismatch rejection.")
if __name__=="__main__": run_test()
