"""Read measured training-event rates and calculate capacity examples from a live six-job snapshot."""
from common import *
import itertools
import fill_runtime as rt
from fill_policy import SIX,plan
from history import events,window
from measure import check_free
def report():
    ts=now();deadline='2026-12-17T22:00:00+08:00'
    hours=(datetime.fromisoformat(deadline)-datetime.fromisoformat(ts)).total_seconds()/3600
    tasks=rt.current();used=rt.identify(tasks);hw=check_free()
    assert set(used)==set(SIX) and all(tasks[c]['status']=='training' and tasks[c]['run_id']==name for c,name in SIX.items())
    configs=read(PUBLIC/'r0/jobs.json')
    rates=[]
    for k in SIX:
        job=tasks[k];cfg=configs[k]['settings']
        stream=events(ROOT/job['output_path']/('logs_'+job['job']))
        rows=[stream[i] for i in sorted(stream) if 'Loss/Train_Total' in stream[i]]
        a,b=rows[-401],rows[-1]
        assert b['epoch']-a['epoch']==400
        rates.append(dict(code=k,run_id=job['run_id'],epoch=b['epoch'],events=len(rows),start=a['epoch'],
            from_window=window(cfg,a['epoch']),to_window=window(cfg,b['epoch']),
            observed_seconds=round(b['time']-a['time'],2),per_hour=round(400*3600/(b['time']-a['time']),2),
            first_event=datetime.fromtimestamp(a['time'],timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
            last_event=datetime.fromtimestamp(b['time'],timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
            tests=sum('Test/Max_deg' in i for i in rows[-400:]),remaining_cap=cfg['epochs']-len(rows)))
    total=sum(r['per_hour'] for r in rates)
    left=sum(configs[k]['settings']['epochs'] for k in JOBS)-sum(r['events'] for r in rates)
    summary=dict(at=ts,target=deadline,hours_left=round(hours,3),total_events_per_hour=round(total,2),
                 budget_remaining_15=left,required_per_hour=round(left/hours,2),
                 required_over_observed=round(left/hours/total,3),gross_capacity_at_sample_rate=int(total*hours),
                 note='All budgets, S1 starts at zero. Does not assume early stops or include later compilation, final evaluations or publication.',
                 tracks=rates)
    print(json.dumps(summary,ensure_ascii=False))
    decisions=[]
    for n in (0,1,2):
        for released in itertools.combinations(SIX,n):
            copy=dict(tasks)
            for k in released:
                copy[k]=dict(tasks[k],status='evaluating' if k=='W1' else 'complete',training_exit_code=0,
                     training_verified=True,selection_rule='best_test',checkpoint_sha256='assumed-for-in-memory-calculation')
            free=hw['free_mib']+sum(used[k] for k in released)
            updated={k:v for k,v in used.items() if k not in released}
            estimated=plan(copy,dict(hw,free_mib=free),updated,'W1' in released,True)
            decisions.append(dict(released_together='+'.join(released) or 'none',scenario='capacity_only',
                projected_physical_free_mib=round(free,2),available_after_peak_accounting_mib=estimated['available_mib'],
                slots=estimated['slots'],requires_W1_raw_ema='W1' in released,first_candidate=estimated['action'] or 'wait',
                diagnostic_fraction=estimated.get('fraction'),net_after_candidate_mib=estimated['available_mib']-estimated.get('cost_mib',0)))
    dest=rt.PUB
    assert not (dest/'release-cases.tsv').exists() and not (dest/'rates.json').exists()
    tab(dest/'release-cases.tsv',decisions);write(dest/'rates.json',summary)
if __name__=='__main__':report()
