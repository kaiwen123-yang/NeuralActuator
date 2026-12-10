"""No hardware or networking, no model. Validate decoding and a synthetic metrics fixture."""
import struct, csv, tempfile
from pathlib import Path
import piper_rx as rx, audit_nad as nad
import numpy as np

def test():
    a=rx.decode(0x252,struct.pack(">hhi",-201,-800,370))
    assert a["joint"]==2 and a["signed_A_candidate"]==-.8 and a["unsigned_A_candidate"]==64.736
    assert a["motor_rad_candidate"]==.37 and a["velocity_rad_s_candidate"]==-.201
    b=rx.decode(0x266,struct.pack(">HhbBH",240,41,37,4,150))
    assert b["joint"]==6 and b["overcurrent"]==1 and b["bus_v"]==24
    assert rx.decode(0x251,bytes(7))["kind"]=="other"
    assert rx.decode(0x80000251,bytes(8))["kind"]=="other"
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for name,p in nad.WEIGHT.items():
            f=d/p
            f.parent.mkdir(parents=True)
            with f.open("w",newline="") as s:
                w=csv.writer(s)
                w.writerow(["force_x","force_y","force_z"])
                gt=np.zeros((605,3))
                for n in range(606):
                    z=-2 if n>=101 and "no_force" not in name else -999
                    w.writerow([-999,-999,z])
                    if z!=-999 and n<605: gt[n,2]=z
            pred=gt.copy()
            pred[:,2]+=0.6
            np.savez(d/(name+"_rollout.npz"),force_pred=pred,force_gt=gt)
        metrics=nad.eval_rollouts(d,d,d)
        assert abs(metrics["z_tagged_N"]-.6)<1e-9 and abs(metrics["xyz_100_N"]-.2)<1e-9
    print("PASS. Synthetic decoder and metric fixtures only.")
if __name__=="__main__": test()
