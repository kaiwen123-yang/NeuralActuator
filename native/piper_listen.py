"""Bounded Linux SocketCAN logger. Receive only. No SDK, ROS, interface setup or control."""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import time

FRAME = struct.Struct("=IB3x8s")
STAMP = getattr(socket, "SO_TIMESTAMPNS", 35)
DROPS = getattr(socket, "SO_RXQ_OVFL", 40)


def clock_pair():
    start = time.monotonic_ns()
    wall = time.time_ns()
    return [start, wall, time.monotonic_ns()]


def snapshot():
    return json.loads(subprocess.check_output(
        ["ip", "-j", "-s", "-d", "link", "show", "dev", "can0"], timeout=3))


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def listen(seconds, folder):
    if not 2 <= seconds <= 120 or struct.calcsize("@l") != 8:
        raise ValueError("Requires 64-bit Linux and 2 to 120 seconds")
    os.umask(0o077)
    before = snapshot()
    net = before[0]
    can = net["linkinfo"]["info_data"]
    if (net["ifname"] != "can0" or net["link_type"] != "can"
            or "UP" not in net["flags"] or can["state"] != "ERROR-ACTIVE"
            or can["bittiming"]["bitrate"] != 1_000_000):
        raise RuntimeError("Check can0. This tool never configures a device.")
    folder.mkdir(exist_ok=True, parents=True)
    name = dt.datetime.now().strftime("piper-p3a-%Y%m%d-%H%M%S-")
    root = Path(tempfile.mkdtemp(dir=folder, prefix=name))
    print(root, flush=True)
    save(root / "before.json", before)
    meta = {"version": 1, "seconds_requested": seconds, "device": "can0",
            "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "clock_ns_order": ["monotonic_before", "realtime", "monotonic_after"],
            "clock_pairs": [clock_pair()], "recorder_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest()}
    count = dropped = 0
    path = root / "passive.csv.gz"
    # Keep compression and hashing outside the receive loop. Use a bounded RAM spool.
    with tempfile.SpooledTemporaryFile(max_size=32<<20, mode="w+t", newline="", dir=root) as f:
        with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as s:
            s.setsockopt(socket.SOL_SOCKET, STAMP, 1)
            s.setsockopt(socket.SOL_SOCKET, DROPS, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            s.settimeout(0.25)
            s.bind(("can0",))
            w = csv.writer(f)
            w.writerow("mono_ns kernel_wall_ns rx_dropped_total can_id_raw dlc hex".split())
            start = time.monotonic_ns()
            end = start + seconds * 10**9
            next_pair = start + 10**9
            while time.monotonic_ns() < end:
                try:
                    msg, anc, flags, _ = s.recvmsg(FRAME.size, 128)
                except socket.timeout:
                    continue
                now = time.monotonic_ns()
                if len(msg) != FRAME.size or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                    raise RuntimeError("Incomplete SocketCAN frame or ancillary data")
                wall = None
                for level, tag, buf in anc:
                    if level == socket.SOL_SOCKET and tag == STAMP:
                        sec, ns = struct.unpack("@ll", buf[:16])
                        wall = sec * 10**9 + ns
                    if level == socket.SOL_SOCKET and tag == DROPS:
                        dropped = struct.unpack("=I", buf[:4])[0]
                cid, n, data = FRAME.unpack(msg)
                if wall is None or n > 8:
                    raise RuntimeError("Missing kernel timestamp or invalid classic CAN DLC")
                w.writerow((now, wall, dropped, hex(cid), n, data[:n].hex()))
                count += 1
                if now >= next_pair:
                    meta["clock_pairs"].append(clock_pair())
                    next_pair = now + 10**9
        meta["clock_pairs"].append(clock_pair())
        after = snapshot()
        f.seek(0)
        with gzip.open(path, "xt", newline="", compresslevel=3) as gz:
            shutil.copyfileobj(f, gz, length=1<<20)
    save(root / "after.json", after)
    meta.update(packets=count, dropped=dropped, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save(root / "session.json", meta)
    if not count or dropped or before[0]["ifindex"] != after[0]["ifindex"]:
        raise RuntimeError("Incomplete capture. Keep files for diagnosis only.")
    print("RX frames", count, "TX delta", after[0]["stats64"]["tx"]["packets"] -
          net["stats64"]["tx"]["packets"], flush=True)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--runs", type=Path, default=Path.home() / "research/NA-runs")
    args = parser.parse_args()
    listen(args.seconds, args.runs)
