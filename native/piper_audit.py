"""Offline audit only. Report aggregates by anonymous original recording, never combine signals across files."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np
from piper_offline import (QIDS,AIDS,RAD,read_csv,read_jsonl,require,quality,
                           command_value,decode,decode_feedback,pair_index,windows)

def tab(p,rows):
    with p.open('x') as f:
        w=csv.DictWriter(f,rows[0],delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def demo(ep,seq,p,raw):
    def arr(k):return np.load(p/(k+'.npy'),allow_pickle=False)
    q,a,t=map(arr,['state','actions','policy_timestamps_ns'])
    require(q.shape==a.shape==(len(t),7) and np.isfinite(q).all() and np.isfinite(a).all(),'arrays')
    meta=json.loads((raw/'run.json').read_text())
    require(meta['kind']=='teach' and meta['boot_id']==ep['boot_id'],'wrong source')
    source={'arm':{},'grip':{}}
    mismatches=0
    for z in read_csv(raw/'feedback.csv'):
        d=source[z['kind']]
        k=int(z['id'])
        require(k not in d and int(z['first_ns'])<=int(z['mono_ns']),'feedback identity')
        v=decode_feedback(z)
        vv=json.loads(z['values'])[:len(v)]
        mismatches+=any(abs(x-y)>1e-8 for x,y in zip(v,vv))
        d[k]=(int(z['mono_ns']),v)
    cmds=sum(1 for _ in read_jsonl(raw/'commands.jsonl'))
    tx=sum(1 for _ in read_csv(raw/'tx.csv'))
    require(cmds==tx==0,'review newly detected TX')
    rec=list(read_jsonl(p/'row_sources.jsonl'))
    require(len(rec)==len(t),'bad sources')
    rows=[]; bad=Counter(); reasons=Counter()
    for i,r in enumerate(rec):
        require(r['arm_action_source']=='future_measured_joint_positions' and
                r['gripper_action_source']=='future_measured_sdk_width' and
                r['action_at_ns']==r['t']+r['future_offset_ns']==int(t[i])+50000000 and r['t']==t[i],'unexpected source')
        for target,ka,kg,nsq,nsg,tt,vals in [
          ('obs','q','grip','q_ns','grip_ns','t',q),('proxy','future_joint_id','future_grip_id','future_joint_ns','future_grip_ns','action_at_ns',a)]:
            st,u=source['arm'][r[ka]]
            gt,g=source['grip'][r[kg]]
            bad['stamp']+=int(st!=r[nsq] or gt!=r[nsg])
            bad['future']+=int(max(st,gt)>r[tt])
            bad[target]+=int(not np.allclose(u+g,vals[i],rtol=0,atol=3e-7))
        reasons.update(r.get('excluded_reasons',[]))
        rows.append(dict(session=seq,boot=seq,episode=seq,segment=1,t_ns=int(t[i]),valid=r['training_row_valid']))
    orig=quality(t,50000000)
    arm=quality([v[0] for v in source['arm'].values()])
    grip=quality([v[0] for v in source['grip'].values()])
    return dict(id=seq,split=ep['split'],frames=len(t),arm_n=arm['n'],grip_n=grip['n'],arm_hz=arm['hz'],grip_hz=grip['hz'],
                grid_gap=orig['gap_candidates'],grid_repeat=orig['same_time'],grid_back=orig['backwards'],
                arm_gaps=arm['gap_candidates'],grip_gaps=grip['gap_candidates'],byte_vs_saved=mismatches,
                state_errors=bad['obs'],proxy_errors=bad['proxy'],stamp_errors=bad['stamp'],future_after_query=bad['future'],
                commands=cmds,tx=tx,flagged_rows=sum(not z['valid'] for z in rows),limit_flags=reasons['joint_outside_controller_limits'],
                state_only_windows=sum(1 for w in windows(rows,50000000)),eligible_NA_windows=0,
                missed_groups_reported=meta.get('rejected_triplets') if isinstance(meta.get('rejected_triplets'),int) else 'NA')

def can_file(f,idx,summary):
    streams=defaultdict(list)
    last={}; counts=Counter()
    wanted=(*QIDS,0x2a8,0x2a1,*range(0x251,0x257),*range(0x261,0x267))
    for r in read_csv(f):
        counts['rows']+=1
        if r['is_rx'] not in ('1','True') or r['is_error'] not in ('0','False') or r['is_remote'] not in ('0','False'):
            counts['excluded']+=1
            continue
        fid=int(r['id'],0)
        b=bytes.fromhex(r['data_hex'])
        if fid not in wanted:
            counts['other']+=1
            if len(b)!=8:counts['other_short']+=1
            continue
        if len(b)!=8:
            counts['bad_dlc']+=1
            continue
        t=int(r['host_monotonic_ns'])
        z=decode(fid,b)
        streams[fid].append(t)
        if last.get(fid)==(t,b):counts['duplicate']+=1
        last[fid]=(t,b)
        if 'current_u16' in z:
            counts['high']+=1
            counts['signbit']+=int(z['current_u16']>=32768)
        elif 'bus_current_counts' in z:
            counts['low']+=1
            counts['nonzero_bus']+=int(z['bus_current_counts']!=0)
            counts['j2_oc']+=int(z['axis']==2 and z['overcurrent'])
        elif 'width_m' in z:counts['nonwidth']+=int(z['width_m'] is None)
    for fid in wanted:
        stream=streams[fid]
        summary.append(dict(file=idx,can_id=hex(fid),**quality(stream)))
    return dict(file=idx,**{x:counts[x] for x in 'rows excluded other other_short bad_dlc duplicate high low signbit nonzero_bus j2_oc nonwidth'.split()})

def pairs(p,idx):
    tx=defaultdict(list)
    if (p/'tx.csv').is_file():
        for row in read_csv(p/'tx.csv'):tx[row['command_id']].append(row)
    commands=defaultdict(list); ids=set()
    if (p/'commands.jsonl').is_file():
        for c in read_jsonl(p/'commands.jsonl'):
            if c['kind'] not in ('arm','grip'):continue
            require(c['id'] not in ids,'duplicate command_id')
            ids.add(c['id']);commands[c['kind']].append(c)
    if not ids:return []
    times=defaultdict(list); ends=defaultdict(list)
    for r in read_csv(p/'feedback.csv'):
        kind=r['kind']
        times[kind].append(int(r['first_ns']));ends[kind].append(int(r['mono_ns']))
    out=[]
    for kind,items in commands.items():
        ns=times[kind]
        require(all(y>x for x,y in zip(ns,ns[1:])),'non-monotone RX')
        ok=0;counts=Counter()
        for i,c in enumerate(items):
            try:command_value(c,tx[c['id']])
            except (KeyError,ValueError,TypeError) as e:
                counts[str(e)]+=1
                continue
            ok+=1
            t=c['submitted_ns']
            stop=items[i+1]['start_ns'] if i+1<len(items) else None
            k=pair_index(t,ns,stop)
            if k is not None and (stop is None or ends[kind][k]<stop):
                counts['candidate']+=1
                counts['delay_ns']+=ends[kind][k]-t
        out.append(dict(file=idx,kind=kind,commands=len(items),verified_tx=ok,
                        fail=len(items)-ok,target_mismatch=counts['target versus transmitted value'],
                        next_complete_rx=counts['candidate'],mean_to_end_ms=round(counts['delay_ns']/counts['candidate']/1e6,4) if counts['candidate'] else 'NA'))
    return out

def audit(base,out):
    out.mkdir(exist_ok=False,parents=True)
    main=base/'pi-q12-data'
    index=main/'blue_red_direct_20261124_50_v1'
    eps=json.loads((index/'alignment_manifest.json').read_text())['episodes']
    demos=[];seen=set();by_stream=[];rawlogs=[];unique=set();aux=[]
    for i,ep in enumerate(eps,1):
        raw=Path(ep['raw_directory']).resolve()
        require(raw.is_relative_to(main) and raw not in seen,'invalid episode')
        seen.add(raw)
        demos.append(demo(ep,i,index/ep['directory'],raw))
    require(len(seen)==50 and sum(r['frames'] for r in demos)==33360,'demo coverage')
    tab(out/'demos.tsv',demos)
    print('demo pass',flush=True)
    for kind,folder in [('C',main),('H',base/'dog-and-arm/results/raw_large/hardware')]:
        for i,f in enumerate(sorted(folder.rglob('raw_can.csv')),1):
            h=sha(f)
            require(h not in unique,'duplicate recording')
            unique.add(h)
            rawlogs.append(can_file(f,kind+str(i).zfill(2),by_stream))
    require(len(unique)==23,'archive changed')
    tab(out/'can-files.tsv',rawlogs)
    tab(out/'can-streams.tsv',by_stream)
    print('can pass',flush=True)
    for kind,folder in [('F',main),('P',base/'pi05-blue-red50-deploy/field')]:
        for i,f in enumerate(sorted(folder.rglob('feedback.csv')),1):
            if f.parent.resolve() not in seen:
                aux.extend(pairs(f.parent,kind+str(i).zfill(3)))
    tab(out/'pairing.tsv',aux)
    def totals(rs,keys):return {k:sum(r[k] for r in rs) for k in keys.split()}
    def rates(rs):
        x=[r['hz'] for r in rs if r['hz'] is not None]
        return [float(v) for v in np.percentile(x,[0,50,100])] if x else []
    result=dict(demo=totals(demos,'frames arm_n grip_n grid_gap grid_repeat grid_back arm_gaps grip_gaps byte_vs_saved state_errors proxy_errors stamp_errors future_after_query commands tx flagged_rows limit_flags state_only_windows eligible_NA_windows'),
        raw=totals(rawlogs,'rows excluded other other_short bad_dlc duplicate high low signbit nonzero_bus j2_oc nonwidth'),
        stream=totals(by_stream,'n backwards same_time gap_candidates'),
        hz_min_median_max={hex(k):rates([r for r in by_stream if int(r['can_id'],0)==k]) for k in sorted(set(int(r['can_id'],0) for r in by_stream))},
        aux={k:totals([r for r in aux if r['kind']==k],'commands verified_tx fail target_mismatch next_complete_rx') for k in ('arm','grip')})
    (out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))

if __name__=='__main__':audit(*(Path(k).resolve() for k in sys.argv[1:]))
