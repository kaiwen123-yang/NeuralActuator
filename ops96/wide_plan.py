"""Separate observed capacities, runway for future incumbent windows, and actual admission."""
from pathlib import Path
import os,sys,itertools,math,statistics
root=Path(os.environ['NA_ROOT']);kit=Path(os.environ.get('WIDE_KIT',root/'project'))
sys.path.insert(0,str(kit/'server96'))
from common import *
from measure import check_free,procs
from wide_probe import SPECS
INC=('W1','F1','F2')
ORDER=('P1','O1','U1','U2','X1')
PUB=PUBLIC/'parallel/expansion-20261212'
RETAIN=9500
OVERHEAD=1024
def groupmeta(code,d):
    m=read(d/'exit.json'); assert m['exit_code']==0
    p=read(d/'passed.json'); its=read(d/'updates.json')
    assert p['updates']==its and p['code']==code
    cfg=read(PUBLIC/'r0/jobs.json')[code]
    settings=cfg['settings']
    assert p['windows']==settings.get('curriculum_steps',[])+[settings['rollout_steps']]
    ev=[json.loads(l) for l in (d/'events.jsonl').read_text().splitlines()]
    assert all(e['pid']==ev[0]['pid'] for e in ev)
    assert ev[0]['job']==cfg['job'] and ev[0]['seed']==settings.get('seed',0) and ev[0]['config_sha256']==cfg['config_sha256']
    assert sum(e['event']=='passed' for e in ev)==1
    assert all(r['x64'] and r['backend']=='gpu' and r['batch']==settings['batch_size'] and r['finite'] for r in its)
    roll=p['windows']; assert [r['step_after'] for r in its]==list(range(1,len(its)+1))
    assert [r['window'] for r in its if r['accepted']]==[v for v in roll for _ in range(2)]
    log=(d/'console.log').read_text(errors='replace')
    assert 'Test MAE @Full:' in log and 'Val Loss' in log and 'FATAL ERROR' not in log and 'RESOURCE_EXHAUSTED' not in log
    launch=read(d/'launch.json');f=float(launch['env']['XLA_CLIENT_MEM_FRACTION'])
    rate=[]
    for h in roll:
        s=[x for x in its if x['window']==h]
        pk=m['peaks'][str(h)]
        assert pk['process_mib']>0 and pk['compute_processes']>=3
        rate.append(dict(code=code,window=h,batch=s[0]['batch'],calls=len(s),accepted=sum(x['accepted'] for x in s),
             explicit_skips=sum(x['grad_finite'] is False for x in s),skip_counter_available=any(x['grad_finite'] is not None for x in s),
             xla_temp_bytes=s[0]['xla_temp_bytes'],lower_s=s[0]['lower_s'],compile_or_cache_s=s[0]['compile_s'],
             peak_process_mib=pk['process_mib'],peak_board_mib=pk['card_mib'],peak_rss_mib=pk['rss_mib'],
             next_accepted_s=[x['update_s'] for x in s if x['accepted']][-1],peak_cpu_pct=pk['cpu_pct']))
    return dict(code=code,job=cfg['job'],fraction=f,case=d.name,config_sha256=cfg['config_sha256'],dataset_sha256=cfg['dataset_sha256'],
              peak_mib=m['peaks']['all']['process_mib'],rss_mib=m['peaks']['all']['rss_mib'],test=cfg['test'],
              exit_code=0,events_sha256=sha(d/'events.jsonl'),samples_sha256=sha(d/'samples.tsv'),
              outcomes_sha256=sha(d/'updates.json'),max_xla_temp_bytes=max(r['xla_temp_bytes'] for r in rate),windows=rate)
def incumbent_facts():
    config=read(PUBLIC/'r0/jobs.json')
    cases={'W1':ROOT/'diagnostics/weight_all-vr5__hso','F1':ROOT/'parallel/no_load_no_gripper-o3ko61eh','F2':ROOT/'parallel/no_load_with_gripper-k6lj9w4z'}
    out={}
    from psutil import Process
    ids=procs()
    for code,d in cases.items():
        m=read(STATE/'jobs'/(code+'.json'))
        assert m['status']=='training' and m['training_exit_code'] is None
        cwd=ROOT/m['training_path']
        ps=[p for p in ids if Path(Process(p).cwd())==cwd]
        assert len(ps)==1
        dx=read(d/'exit.json')['peaks']['all']
        mx=read(ROOT/'runs'/m['run_id']/'peak.json')['all']
        out[code]=dict(run_id=m['run_id'],pid=ps[0],peak_mib=max(dx['process_mib'],mx['process_mib']),
                       rss_mib=max(dx['rss_mib'],mx['rss_mib']),committed_horizon=config[code]['settings']['rollout_steps'])
    return out
def inventory():
    PUB.mkdir(exist_ok=True,parents=True)
    allcases={};failed=[]
    for d in sorted((ROOT/'wide').glob('*')):
        if not d.is_dir() or not (d/'exit.json').is_file() or not (d/'launch.json').is_file():continue
        if read(d/'launch.json').get('mode')!='qualification' or (d/'timing-case').is_file():continue
        code=d.name.split('-')[0]
        if code not in ORDER:continue
        try:q=groupmeta(code,d)
        except (ValueError,AssertionError,FileNotFoundError,KeyError) as ex:
            failed.append(dict(case=d.name,exit_code=read(d/'exit.json')['exit_code'],note=type(ex).__name__));continue
        allcases.setdefault(code,[]).append(q)
    best={k:min(v,key=lambda x:x['peak_mib']) for k,v in allcases.items()}
    for code,q in best.items():q['rss_mib']=max(case['rss_mib'] for case in allcases[code])
    inc=incumbent_facts()
    hw=check_free();available=hw['total_mib']-OVERHEAD-sum(x['peak_mib'] for x in inc.values())
    fixed_rss=sum(x['rss_mib'] for x in inc.values());sets=[]
    for n in range(1,len(best)+1):
        for codes in itertools.combinations((k for k in ORDER if k in best),n):
            reserve=available-sum(best[k]['peak_mib'] for k in codes)
            rss=fixed_rss+sum(best[k]['rss_mib'] for k in codes)
            sets.append(dict(codes=list(codes),concurrency=3+n,after_overhead_mib=reserve,peak_rss_sum_mib=rss,
                             fits=reserve>=RETAIN and rss<80000))
    fits=[a for a in sets if a['fits']]
    assert fits
    estimates={}
    for p in (ROOT/'wide').glob('*/compiled-only.json'):
        e=read(p);assert e['window']==320 and e['config_sha256']==read(PUBLIC/'r0/jobs.json')[e['code']]['config_sha256']
        estimates[e['code']]=e
    bound={k:q['peak_mib'] for k,q in best.items()}
    for k,e in estimates.items():
        if k not in bound:bound[k]=e['temp_bytes']/2**20
    seven=[]
    for combo in itertools.combinations((c for c in ORDER if c in bound),4):
        seven.append(dict(codes=list(combo),at_most_free_after_overhead_mib=available-sum(bound[c] for c in combo),
                             includes_only_temp_lower_bound=[c for c in combo if c not in best]))
    selected=sorted(fits,key=lambda a:(-len(a['codes']),tuple(ORDER.index(x) for x in a['codes'])))[0]
    report=dict(at=now(),incumbents=inc,configs=best,all_cases={k:[x['case'] for x in v] for k,v in allcases.items()},excluded_cases=failed,
        gpu_total_mib=hw['total_mib'],reserved_overhead_mib=OVERHEAD,min_free_after_reserve_mib=RETAIN,options=sets,selected=selected,
        seven_or_more_screen=seven,max_shape_compilations=estimates,
        notes='Combined maxima are projections; timings and the three existing curricula are verified separately.')
    write(PUB/'capacity.json',report)
    tab(PUB/'shapes.tsv',[dict(case=q['case'],fraction=q['fraction'],**r) for vv in allcases.values() for q in vv for r in q['windows']])
    return report
if __name__=='__main__':print(inventory()['selected'])
