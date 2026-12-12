"""Sampled host utilization during actual XLA compilation of the D54 probes."""
from common import *
from statistics import mean,median,quantiles
def measure():
    paths={'U1':ROOT/'u1-recovery-20261212/probe01',
           'P1':ROOT/'backfill-mjx310/probes/P1-590b557e8c6d/shape',
           'W1':ROOT/'diagnostics/weight_all-vr5__hso',
           'S1':ROOT/'diagnostics/force_sensor-iwdqqwrb'}
    result=[]
    for code,d in paths.items():
        logs=[json.loads(r) for r in (d/'events.jsonl').read_text().splitlines()]
        samples=tsv(d/'samples.tsv')
        launch=read(d/'launch.json')
        for event in logs:
            if event['event']!='compiled':continue
            elapsed=event['xla_compile_s']
            finish=datetime.fromisoformat(event['at']).timestamp()
            # Leave the ends out because the events have integral seconds.
            pct=[float(s['cpu_pct']) for s in samples if finish-elapsed+1 < float(s['unix_s']) < finish-1]
            if len(pct)<3:continue
            result.append(dict(code=code,steps=event['window'],elapsed_s=round(elapsed,3),
                  allowed_cpus=len(launch['affinity']) if 'affinity' in launch else None,
                  samples=len(pct),mean_cores=round(mean(pct)/100,3),median_cores=round(median(pct)/100,3),
                  p95_cores=round(quantiles(pct,n=20,method='inclusive')[18]/100,3),max_cores=round(max(pct)/100,3),
                  samples_at_least_3p5=sum(x>=350 for x in pct)))
    return result
if __name__=='__main__':print(json.dumps(measure()))
