"""Decode recorded frames via installed pyAgxArm codecs without constructing a device."""
import argparse
import csv
import gzip
import json
import math
import struct
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from pyAgxArm.protocols.can_protocol.drivers.piper.default.parser import Codec
from pyAgxArm.protocols.can_protocol.drivers.effector.agx_gripper.default.parser import Codec as Gripper


def verify(roots):
    arm, grip = Codec(), Gripper()
    count = Counter()
    for root in roots:
        with gzip.open(root / "passive.csv.gz", "rt", newline="") as f:
            for row in csv.DictReader(f):
                cid = int(row["can_id_raw"], 0)
                data = bytearray.fromhex(row["hex"])
                m = SimpleNamespace()
                if 0x251 <= cid <= 0x256:
                    arm.decode_high_spd(m, data)
                    actual = (m.velocity, m.current, m.position)
                    expected = [v/1000 for v in struct.unpack(">hhi", data)]
                elif 0x261 <= cid <= 0x266:
                    arm.decode_low_spd(m, data)
                    v, d, temp, s, i = struct.unpack(">HhbBH", data)
                    actual = (m.vol, m.foc_temp, m.motor_temp, m.foc_status_code, m.bus_current)
                    expected = (v/10, d, temp, s, i/1000)
                elif cid == 0x2a1:
                    arm.decode_2A1_status(m, data)
                    actual = (m.ctrl_mode, m.arm_status, m.mode_feedback, m.teach_status,
                              m.motion_status, m.trajectory_num, m.err_code)
                    expected = struct.unpack(">6BH",data)
                elif 0x2a2 <= cid <= 0x2a4:
                    method,fields,scales = [
                        (arm.decode_2A2_end_pose_xy,("X_axis","Y_axis"),(1e-6,1e-6)),
                        (arm.decode_2A3_end_pose_zrx,("Z_axis","RX_axis"),(1e-6,math.pi/180000)),
                        (arm.decode_2A4_end_pose_ryrz,("RY_axis","RZ_axis"),(math.pi/180000,)*2)
                    ][cid-0x2a2]
                    method(m,data)
                    actual = [getattr(m,k) for k in fields]
                    expected = [v*s for v,s in zip(struct.unpack(">ii",data),scales)]
                elif 0x2a5 <= cid <= 0x2a7:
                    j = (cid-0x2a5)*2+1
                    getattr(arm, f"decode_{cid:X}_joint_{j}{j+1}")(m, data)
                    actual = [getattr(m, f"joint_{i}") for i in (j,j+1)]
                    expected = [math.radians(v/1000) for v in struct.unpack(">ii",data)]
                elif cid == 0x2a8:
                    grip.decode_2A8_gripper(m,data)
                    w, e, s, mode = struct.unpack(">ihBB", data)
                    if m.mode != "width" or mode != 0:
                        raise ValueError("gripper feedback mode")
                    actual, expected = (m.value,m.force,m.status_code),(w/1e6,e/1e3,s)
                else:
                    count["other"] += 1
                    continue
                if len(actual) != len(expected) or any(
                        not math.isclose(v,w,rel_tol=1e-10,abs_tol=1e-12) for v,w in zip(actual,expected)):
                    raise ValueError(f"SDK decode mismatch on {cid:#x}")
                count[f"{cid:#x}"] += 1
    if len(count.keys()-{"other"}) != 20:
        raise ValueError("missing expected ID")
    return dict(pyAgxArm=version("pyAgxArm"), python_can=version("python-can"),
                checked=sum(count.values())-count["other"], counts=dict(count),
                differing=0, hardware_calibration=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="+")
    print(json.dumps(verify(ap.parse_args().root), indent=2))
