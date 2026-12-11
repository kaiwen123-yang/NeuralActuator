"""Sensitivity check. Credit W1 over-delivery at its own measured unshared event cost."""
from pathlib import Path
import sys,os,statistics as st
root=Path(os.environ['NA_ROOT']);kit=Path(os.environ.get('WIDE_KIT',root/'project'))
sys.path.insert(0,str(kit/'server96'))
from common import *
from history import events
from signals96 import Changes,MODIFY,CLOSE
def main():
    out=PUBLIC/'parallel/expansion-20261212/isolated-replay'
    selection=read(out/'decision.json'); trial=ROOT/'wide'/selection['group']
    phases=read(trial/'rounds.json')
    assert len(phases)==12 and sha(trial/'rounds.json')==selection['run_sha256']
    model=read(STATE/'jobs/W1.json');folder=ROOT/model['output_path']/'logs_weight_all'
    ch=Changes();ch.add(ROOT/'runs'/model['run_id'],MODIFY|CLOSE)
    while True:
        ds=events(folder);dates={e:x['time'] for e,x in ds.items() if 'time' in x}
        if max(dates.values())>=max(p['end_time'] for p in phases):break
        if read(STATE/'jobs/W1.json')['status']!='training':raise RuntimeError('No complete tail interval')
        list(ch.take())
    def mode(e):return 'test' if e%100==0 else 'val' if e%10==0 else 'train'
    g=[(e,a,dates[e+1]) for e,a in dates.items() if e+1 in dates]
    dt=lambda hh:datetime.fromisoformat('2026-12-12T'+hh+'+08:00').timestamp()
    baseline=[(dt('01:27:50'),dt('01:32:58')),(dt('01:33:23'),dt('01:35:38'))]
    used={m:[b-a for e,a,b in g if mode(e)==m and any(left<=a<b<=right for left,right in baseline)] for m in ['train','val','test']}
    assert all(used.values())
    nominal={m:st.median(vals) for m,vals in used.items()}
    rows=[]
    for k in (4,5,6):
        ps=[p for p in phases if p['parallel_jobs']==k]
        wall=sum(p['matched_packet_seconds'] for p in ps);service=0
        for p in ps:
            for e,a,b in g:
                overlap=min(b,p['end_time'])-max(a,p['start_time'])
                if overlap>0:service+=overlap/(b-a)*nominal[mode(e)]
        rows.append(dict(jobs=k,measured_matched_wall_s=wall,w1_solo_equivalent_seconds=service))
    target=max(row['w1_solo_equivalent_seconds'] for row in rows)
    for row in rows:
        row['estimated_w1_catchup_s']=target-row['w1_solo_equivalent_seconds']
        row['adjusted_s']=row['measured_matched_wall_s']+row['estimated_w1_catchup_s']
    for row in rows:row['adjusted_ratio_vs_four']=rows[0]['adjusted_s']/row['adjusted_s']
    tab(out/'resident-credit.tsv',rows)
    write(out/'credit-method.json',dict(at=now(),reference_periods=baseline,reference_median_seconds=nominal,
           reference_interval_counts={m:len(v) for m,v in used.items()},note='Estimated catch-up time at W1 alone, using fractional overlap and ordinary/validation/test original event intervals. This is a sensitivity estimate, not an observed end-to-end speedup.'))
    print(rows)
if __name__=='__main__':main()
