"""Recheck the three 2026-12-16 recordings and export anonymous diagnostics to a new folder."""
import json,sys,csv,io,hashlib,os
from pathlib import Path
import numpy as np
from piper_passive import review
from piper_targets import target_rows,read_jsonl
a,b,c=map(Path,sys.argv[1:4])
report=Path(sys.argv[4])
if not __debug__: raise RuntimeError("Requires assertions")
os.umask(0o077)
report.mkdir(exist_ok=False,parents=True)
summary={}
tsv=[]
grand={}
for tag,root in zip("ABC",(a,b,c)):
    src = root/"checked"
    import tempfile
    with tempfile.TemporaryDirectory(dir=root) as temp:
        dest=Path(temp)/"rerun"
        s=review(root,dest)
        assert json.loads((src/"summary.json").read_text())==s
        with np.load(src/"feedback.npz",allow_pickle=False) as x,np.load(dest/"feedback.npz",allow_pickle=False) as y:
            assert set(x)==set(y) and all(np.array_equal(x[k],y[k]) for k in x)
            assert np.all(x["q_rad"]==0) and np.allclose(x["grip_width_m"],.0071)
            for key in ("history9","position8"):
                ix=x[key]
                assert np.all(np.diff(x['grid_index'][ix])==1) and np.all(np.diff(x['block'][ix])==0)
            assert np.all(x["source_ns"]<=x["t_ns"][:,None])
            assert all(set(x[key].flat)=={64} for key in ("drive_status","grip_status"))
            assert not x["arm_status"].any() and not x["fault_word"].any()
            assert "force_N" not in x and "goal_rad" not in x
    if tag!="A":
        r = b/"recorder_used.py" if tag=="B" else Path(__file__).with_name("piper_listen.py")
        assert hashlib.sha256(r.read_bytes()).hexdigest()==json.loads((root/"session.json").read_text())["recorder_sha256"]
    for cid,v in s['streams'].items():
        tsv.append(dict(capture=tag,can_id=cid,frames=v["n"],hz=v["hz"],host_gaps=v["gaps_over_1p5_median"],
                        **{f"{device}_{k}_ms":z for device in ("host","kernel") for k,z in v[device+"_ms"].items()}))
    summary[tag]={k:v for k,v in s.items() if k not in ["ranges","frames_by_id","streams","flags_all_samples"]}
    summary[tag]["drive_enabled_all_axes"]=True
    summary[tag]["controller_fault_word_zero"]=True
    for key in ('total_rx','history9','position8','rows','eligible_training_windows','socket_drops'):
        grand[key]=grand.get(key,0)+s[key]
with (report/"streams.tsv").open("x") as f:
    w=csv.DictWriter(f,fieldnames=list(tsv[0]),delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(tsv)
d={"sessions":0,"arm":0,"grip":0}
for p in sorted((Path.home()/"research/pi-q12-data").rglob("commands.jsonl")):
    cs=[v for v in read_jsonl(p) if v["kind"] in ["arm","grip"]]
    if {v["kind"] for v in cs}!={"arm","grip"}:continue
    used={v["id"] for v in cs}
    with (p.parent/"tx.csv").open() as f: tx=[r for r in csv.DictReader(f) if r["command_id"] in used]
    issued=target_rows(cs,tx)
    d["sessions"]+=1
    for k in ("arm","grip"):d[k]+=len(issued[k])
assert d==dict(sessions=11,arm=15484,grip=15)
cd=json.loads((c/"codec.json").read_text())
assert cd['checked']==sum(row['frames'] for row in tsv)
assert cd['checked']+cd['counts']['other']==grand['total_rx'] and cd['differing']==0
evidence=dict(total=grand,recordings=summary,sdk_codec=cd,
              archive_command_check_only=d,model=json.loads((c/"physics/physics.json").read_text()),
              camera_cache_separate=json.loads((b/"cache_public.json").read_text()),
              omx_gpu_offline=json.loads((a/"omx-gpu/gpu_public.json").read_text()),
              hardware_control_trials=0,trained=False,raw_data_uploaded=False)
(report/'proof.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
print(grand,d,len(tsv))
