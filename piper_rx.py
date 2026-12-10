"""Linux x86_64 / aarch64 SocketCAN RX only. No interface setup, SDK, send or enable.
Run 'python piper_rx.py capture can0 new.csv', Ctrl-C, then 'python piper_rx.py report new.csv'.
Data in columns named *_candidate MUST be compared to firmware and actual SDK.
"""
import argparse, csv, math, socket, struct, time
from collections import defaultdict
from pathlib import Path

FIELDS="mono_ns kernel_wall_ns rx_dropped_total can_id_raw dlc hex kind joint velocity_rad_s_candidate signed_A_candidate unsigned_A_candidate motor_rad_candidate bus_v foc_C motor_C flags_hex overcurrent bus_A_candidate".split()
FRAME=struct.Struct("=IB3x8s")
def decode(cid,raw):
    d=dict(can_id_raw=f"0x{cid:03X}",dlc=len(raw),hex=raw.hex(),kind="other")
    if len(raw)!=8 or cid>0x7ff: return d
    if 0x251<=cid<=0x256:
        vel,cur,pos=struct.unpack(">hhi",raw)
        d.update(kind="hi",joint=cid-0x250,velocity_rad_s_candidate=vel/1000,
                 signed_A_candidate=cur/1000,unsigned_A_candidate=(cur&0xffff)/1000,
                 motor_rad_candidate=pos/1000)
    elif 0x261<=cid<=0x266:
        voltage,drive_temp,motor_temp,flags,bus=struct.unpack(">HhbBH",raw)
        d.update(kind="lo",joint=cid-0x260,bus_v=voltage/10,foc_C=drive_temp,
                 motor_C=motor_temp,flags_hex=hex(flags),overcurrent=(flags>>2)&1,
                 bus_A_candidate=bus/1000)
    return d

def capture(dev,path):
    if struct.calcsize("@l")!=8: raise SystemExit("requires 64-bit Linux")
    stamp=getattr(socket,"SO_TIMESTAMPNS",35)
    drops=getattr(socket,"SO_RXQ_OVFL",40)
    with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as sock:
        sock.setsockopt(socket.SOL_SOCKET,stamp,1)
        sock.setsockopt(socket.SOL_SOCKET,drops,1)
        sock.bind((dev,))
        sock.settimeout(1.0)
        with path.open("x",newline="",buffering=1024*1024) as out:
            print("RX only, stop with Ctrl-C. This program does not stop other controllers.",flush=True)
            writer=csv.DictWriter(out,fieldnames=FIELDS)
            writer.writeheader()
            last=time.monotonic()
            lost=0
            try:
                while True:
                    try:
                        msg,anc,flags,_=sock.recvmsg(16,128)
                    except socket.timeout:
                        out.flush()
                        continue
                    now=time.monotonic_ns()
                    if len(msg)!=16 or flags & (socket.MSG_TRUNC|socket.MSG_CTRUNC):
                        raise RuntimeError("Incomplete CAN packet or control metadata")
                    wall=""
                    for level,tag,buf in anc:
                        if level!=socket.SOL_SOCKET: continue
                        if tag==stamp:
                            sec,nano=struct.unpack("@ll",buf[:16])
                            wall=sec*10**9+nano
                        if tag==drops: lost=struct.unpack("=I",buf[:4])[0]
                    ident,n,raw=FRAME.unpack(msg)
                    row=decode(ident,raw[:n])
                    writer.writerow(dict(row,mono_ns=now,kernel_wall_ns=wall,rx_dropped_total=lost))
                    if time.monotonic()-last>=1:
                        last=time.monotonic()
                        out.flush()
            except KeyboardInterrupt: print("Recording closed.")
def report(path):
    stamps=defaultdict(list)
    neg=defaultdict(int)
    faults=0
    lost=0
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            lost=max(lost,int(r["rx_dropped_total"]))
            if r["kind"] not in ("lo","hi"): continue
            k=(r["kind"],int(r["joint"]))
            stamps[k].append(int(r["mono_ns"]))
            neg[k]+=int(float(r["signed_A_candidate"] or 0)<0)
            faults+=int(r["overcurrent"] or 0)
    print("kind joint n rx_Hz p50_ms p99_ms max_ms sign_bit_rows")
    for tag in ("hi","lo"):
        for j in range(1,7):
            ts=stamps[(tag,j)]
            if len(ts)<2 or ts[-1]<=ts[0]:
                print(tag,j,len(ts),"insufficient")
                continue
            diffs=sorted((b-a)*1e-6 for a,b in zip(ts,ts[1:]))
            pct=lambda p:round(diffs[math.ceil(len(diffs)*p)-1],4)
            print(tag,j,len(ts),round((len(ts)-1)*1e9/(ts[-1]-ts[0]),2),pct(.5),pct(.99),pct(1),neg[(tag,j)])
    print("socket_drops",lost,"overcurrent_flag_frames",faults)
    print("Receive gaps reflect host scheduling too. Zero drops does not exclude upstream losses.")
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sp=ap.add_subparsers(dest="op",required=True)
    cap=sp.add_parser("capture")
    cap.add_argument("interface")
    cap.add_argument("file",type=Path)
    sp.add_parser("report").add_argument("file",type=Path)
    args=ap.parse_args()
    if args.op=="capture": capture(args.interface,args.file)
    else: report(args.file)
