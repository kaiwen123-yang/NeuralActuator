"""Local functional tests with real CSV references and deliberately synthetic NPZ predictions."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
from force_only_21 import read_inputs, plan, score, SPEC
from check_prefix import quiet_check

src=Path(sys.argv[1]).resolve()
jobs=plan(src)
assert len(jobs)==21 and sum(x[3] for x in jobs)==15037
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/"test.npz"
    for group,task,rel,n,name in jobs:
        data=read_inputs(src,rel)
        t,raw,vel=data
        assert len(t)==n
        ref=np.where(raw==-999,0.,raw)
        gate=(np.linalg.norm(ref,axis=1)>.01).astype(float)
        extra=dict(force_gt=ref,force_pred=ref,gate=gate)
        np.savez(f,**extra)
        measured=score(f,data,True,group=="weight_all")
        assert measured["Fz_N"]==0 and measured["xyz_N"]==0 and measured["fn"]==0
        json.dumps(measured,allow_nan=False)
        if task=="pick_place_500g":
            assert measured["quiet_tagged"]["n"]==52
            assert measured["tagged"]["n"]==262
            assert [x["delta_ms"] for x in measured["events"]]==[0.,0.]
        np.savez(f,sim_q=np.zeros((n,5)),**extra)
        assert score(f,data,False,group=="weight_all")["xyz_N"]==0
        try: score(f,data,True,group=="weight_all")
        except ValueError: pass
        else: raise AssertionError("Rollout accepted as measured")
        gate[0]=float("nan")
        np.savez(f,**extra)
        try: score(f,data,True,group=="weight_all")
        except ValueError: pass
        else: raise AssertionError("Non-finite gate accepted")
        np.savez(f,force_pred=ref,force_gt=ref+1,gate=np.zeros(n))
        try: score(f,data,True,group=="weight_all")
        except AssertionError: pass
        else: raise AssertionError("Wrong ground truth accepted")
q=quiet_check(src)
assert q["quiet_before_recorded_gate"]==24 and q["quiet_frames"]==52
print("PASS | 21 CSVs, 15037 steps. Synthetic predictions only. No model or robot used.")
