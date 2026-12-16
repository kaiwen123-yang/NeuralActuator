"""Pure synthetic regression checks. No socket or hardware access."""
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest as ut
import numpy as np

from piper_passive import (SOURCES, STATE, HIGH, LOW, build, check_link,
                           group, latest, read_log, window_indices)
from piper_targets import align, correlate, target_rows


def make_log():
    data = {}
    for k in SOURCES:
        step = 5 if k in STATE else 10 if k in HIGH else 50
        delay = SOURCES.index(k)*100_000
        buf = bytes(8)
        if k in LOW:
            buf = struct.pack(">HhbBH",230,38,31,64,0)
        if k in HIGH:
            buf = struct.pack(">hhi",-3,-70,2)
        if k == 0x2a8:
            buf = struct.pack(">ihBB",7100,0,64,0)
        data[k] = [(t+delay, t+delay+1_000_000_000,buf)
                   for t in range(10_000_000, 810_000_000, step*1_000_000)]
    return data


class Passive(ut.TestCase):
    def test_causal(self):
        x,s = build(make_log())
        self.assertTrue(np.all(x["source_ns"]<=x["t_ns"][:,None]))
        self.assertTrue(np.all(x["current_i16"] == -70))
        self.assertTrue(np.all(x["current_u16"] == 65466))
        self.assertTrue(np.allclose(x["grip_width_m"],.0071))
        self.assertEqual(x["history9"].shape[1],9)
        self.assertEqual(x["position8"].shape[1],8)
        self.assertEqual(s["eligible_training_windows"],0)
        self.assertFalse({"goal_rad","force_N","current_A"} & set(x))

    def test_no_future(self):
        np.testing.assert_array_equal(latest([10,20,30],[1,9,10,29]),[-1,-1,0,1])

    def test_gap(self):
        data = make_log()
        del data[0x2a6][25]
        x,s = build(data)
        self.assertGreater(s["breaks_at_60hz"],0)
        self.assertTrue((np.diff(x["block"][x["history9"]])==0).all())

    def test_stale(self):
        data = make_log()
        data[0x262] = data[0x262][:4]
        x,_ = build(data)
        self.assertLessEqual(x["t_ns"][-1],data[0x262][-1][0]+75_000_000)

    def test_separate(self):
        valid = np.ones(20,dtype=bool)
        valid[10] = False
        np.testing.assert_array_equal(window_indices(valid,9)[:,0],[0,1,11])

    def test_bad_clock(self):
        with self.assertRaisesRegex(ValueError,"clock jump"):
            build(make_log(),np.array([[0,10**9,5],[20,2*10**9,25]]))

    def test_damaged_group(self):
        data = make_log()
        n = len(data[STATE[0]])
        data[STATE[2]].insert(3,data[STATE[2]][3])
        self.assertEqual(len(group(data,STATE,3_000_000)),n-1)

    def test_between_tick_fault(self):
        data = make_log()
        t,w,_ = data[0x2a1][1]
        data[0x2a1][1] = t,w,bytes([1,2,1,0,0,0,0,0])
        self.assertRaisesRegex(ValueError,"fault",build,data)

    def test_bad_gripper(self):
        data = make_log()
        t,w,b = data[0x2a8][5]
        data[0x2a8][5] = t,w,b[:-1]+bytes([1])
        self.assertRaisesRegex(ValueError,"width",build,data)

    def test_socket_drops(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"passive.csv.gz"
            with gzip.open(path,"wt") as f:
                f.write("mono_ns,kernel_wall_ns,rx_dropped_total,can_id_raw,dlc,hex\n")
                f.write("20,50,1,0x2a1,8,0000000000000000\n")
            self.assertRaisesRegex(ValueError,"overflow",read_log,path)

    def test_refuse_tx(self):
        with tempfile.TemporaryDirectory() as d:
            for i,k in enumerate(("before","after")):
                s = dict(packets=i,dropped=0,errors=0)
                net = dict(ifindex=5,ifname="can0",flags=["UP"],stats64=dict(rx=s,tx=s),
                           linkinfo=dict(info_data=dict(state="ERROR-ACTIVE",bittiming=dict(bitrate=1000000))))
                (Path(d)/(k+".json")).write_text(json.dumps([net]))
            self.assertRaises(ValueError,check_link,Path(d))

    def test_receiver_source(self):
        tree = ast.parse(Path(__file__).with_name("piper_listen.py").read_text())
        calls = {n.func.attr for n in ast.walk(tree)
                 if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
        self.assertIn("recvmsg",calls)
        self.assertFalse(calls & {"send","sendall","sendmsg","sendto","connect","enable","disable"})


class Targets(ut.TestCase):
    def fixture(self, root):
        rows = sorted((t,wall,fid,buf) for fid,pairs in make_log().items() for t,wall,buf in pairs)
        with gzip.open(root/"passive.csv.gz","wt",newline="") as f:
            w = csv.writer(f)
            w.writerow("mono_ns kernel_wall_ns rx_dropped_total can_id_raw dlc hex".split())
            for t,wall,fid,b in rows:
                w.writerow([t,wall,0,hex(fid),8,b.hex()])
        cmd = [dict(id=key,kind=key,source="fixture",requested=[0]*n,actual=[0]*n if n==6 else 0.,
                    result="host_submitted",frames=count,start_ns=t,submitted_ns=t+100)
               for key,n,count,t in (("arm",6,3,1000000),("grip",1,1,2000000))]
        tx = [dict(start_ns=c["start_ns"]+2*i,end_ns=c["start_ns"]+2*i+1,command_id=c["id"],
                   can_id=hex(0x155+i if c["kind"]=="arm" else 0x159),data="00"*8,
                   result="host_submitted",error="") for c in cmd for i in range(c["frames"])]
        (root/"commands.jsonl").write_text("".join(json.dumps(c)+"\n" for c in cmd))
        with (root/"tx.csv").open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(tx[0]))
            w.writeheader()
            w.writerows(tx)
        digest = lambda name:hashlib.sha256((root/name).read_bytes()).hexdigest()
        meta = dict(boot="test",device="can0",dropped=0,packets=len(rows),sha256=digest("passive.csv.gz"),
                    clock_pairs=[[0,1000000000,0],[900000000,1900000000,900000000]])
        ctrl = dict(session=root.name,boot="test",device="can0",clock="monotonic_ns",
                    commands_sha256=digest("commands.jsonl"),tx_sha256=digest("tx.csv"))
        (root/"session.json").write_text(json.dumps(meta))
        (root/"controller.json").write_text(json.dumps(ctrl))
        for i,k in enumerate(("before","after")):
            st = {n:dict(packets=i*c,dropped=0,errors=0) for n,c in (("tx",4),("rx",len(rows)))}
            net = dict(ifindex=5,ifname="can0",flags=["UP"],stats64=st,
                       linkinfo=dict(info_data=dict(state="ERROR-ACTIVE",bittiming=dict(bitrate=1000000))))
            (root/(k+".json")).write_text(json.dumps([net]))
        return cmd,tx

    def test_join(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            report = correlate(root,10**9,10**9,root/"output")
            self.assertFalse(report["training_authorized"])
            self.assertGreater(report["candidate_windows"],0)
            with np.load(root/"output/candidates.npz",allow_pickle=False) as v:
                self.assertTrue(np.all(v["arm_submission_ns"]<v["t_ns"][v["feedback_rows"]]))

    def test_in_flight_and_stale(self):
        t = np.array([8,12,19,32,60])
        ok,_ = align(t,t-1,[(8,10,"a",[]),(18,21,"b",[])],20)
        np.testing.assert_array_equal(ok,[False,True,False,True,False])

    def test_orphan_command(self):
        with tempfile.TemporaryDirectory() as d:
            cmd,tx = self.fixture(Path(d))
            self.assertRaises(ValueError,target_rows,cmd,tx[:-1])
            self.assertRaises(ValueError,target_rows,cmd[:1],tx)

    def test_wrong_boot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            p = root/"controller.json"
            p.write_text(json.dumps(dict(json.loads(p.read_text()),boot="other")))
            self.assertRaisesRegex(ValueError,"session identity",correlate,root,10**9,10**9,root/"bad")

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            (root/"tx.csv").write_text("")
            self.assertRaisesRegex(ValueError,"input digest",correlate,root,10**9,10**9,root/"bad")


if __name__ == "__main__":
    ut.main(verbosity=2)
