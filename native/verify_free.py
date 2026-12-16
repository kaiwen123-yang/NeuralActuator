"""Verify an exported expanded free-motion dataset without reading raw CAN or using a robot."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from load_piper_free import episodes,samples


def require(ok,text):
    if not ok:
        raise ValueError(text)


def verify(root):
    summary=json.loads((root/'summary.json').read_text())
    design={r['id']:r for r in json.loads((root/'design.json').read_text())['rows']}
    manifest=[json.loads(t) for t in (root/'manifest.jsonl').read_text().splitlines()]
    require(len(manifest)==summary['total']['episodes']==len(set(r['id'] for r in manifest)),"duplicate or missing ID")
    for k in ('raw_file_sha256','command_sha256','grid_sha256'):
        require(len(set(r[k] for r in manifest))==len(manifest),"duplicate "+k)
    require(len(set(design[r['id']]['plan_sha256'] for r in manifest))==len(manifest),"repeated action plan")
    for r in manifest:
        require(design[r['id']]['split']==r['split'] and design[r['id']]['family']==r['family'],"split")
    expected=Counter((r['family'],r['split']) for r in manifest)
    if len(manifest)==120:
        require(all(expected[f,s]==n for f in {r['family'] for r in design.values()}
                    for s,n in (('train',8),('validation',1),('test',1))),"8/1/1 split")
    for split in ['train','validation','test']:
        total=summary['splits'][split]
        for view,suffix in [('command',''),('nad17','_17')]:
            cnt=0
            for r,x in episodes(root,split,view):
                frames=root/r["relative_root"]/"wrist_clock.npz"
                with np.load(frames,allow_pickle=False) as v:
                    joint=x["wrist_index"]>=0
                    stamp=x["t_ns"][joint]-v["obs_ns"][x["wrist_index"][joint]]
                    require((stamp>=0).all() and (stamp<=150000000).all() and r["rgb"]==len(v["index"]),"RGB")
                cnt+=1
                a=x['t_ns']
                valid=x['valid']
                require(np.all(np.diff(a)>0) and np.all(x['source_ns']<=a[:,None]),"clock")
                require(not x['force_valid'].any(),"unexpected force labels")
                require(all(np.isfinite(v).all() for v in x.values()),"numerical range")
                require(np.all(x['drive_status']==64) and np.all(x['grip_status']==64),"fault flags")
                require(np.all((x['current_i16']&65535)==x['current_u16']),"sign handling")
                if view=='command':
                    require(np.all(x['submitted_ns']<a) and np.all(x['grip_submitted_ns']<a),"target timing")
                    require(np.all((x['goal_width_m']>=.015)&(x['goal_width_m']<=.040)),"aperture")
                    require(np.allclose(x['goal_rad']-x['q_rad'],x['error_rad'],atol=1.e-12),"error channel")
                    require(np.all(x['kernel_mono_est_ns'][valid,:14]>=x['submitted_ns'][valid,None]),"pre-command source")
                    group=x['segment']
                else:
                    ind=x['arm_source_row'][valid]
                    require((ind>=0).all() and (x['arm_submitted_ns'][ind]<=a[valid]).all(),"grid target timing")
                    require((x['grip_source_row'][valid]>=0).all() and (x['grip_submitted_ns'][x['grip_source_row'][valid]]<=a[valid]).all(),"gripper submission")
                    group=x['block']
                for field,count in [('history9',9),('history9_next',10)]:
                    ix=x[field]
                    require(ix.shape==(r[field+suffix],count) and (ix>=0).all() and (ix<len(a)).all(),"index")
                    require(valid[ix].all() and (np.diff(group[ix],axis=1)==0).all(),"boundary")
                    require((np.diff(ix,axis=1)==1).all(),"noncontiguous history")
                    if view=='nad17':
                        require((np.diff(x["grid_index"][ix],axis=1)==1).all(),"missing grid point")
            num=0
            for w in samples(root,split,view):
                require(w['q_rad'].shape==w['goal_rad'].shape==w['current_A_sdk'].shape==(9,6)
                        and w['goal_width_m'].shape==w['width_m'].shape==(9,1)
                        and w['q_next_rad'].shape==(6,) and w['next_time_ns']>w['time_ns'][-1],"sample")
                num+=1
            require(cnt==total['episodes'] and num==total['history9_next'+suffix],"manifest total")
            print(split,view,cnt,num)
    print("OK: unique episodes, frozen splits, checksums, status, clocks, windows, next state and reader")


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    verify(cli.parse_args().root)
