"""Check the self-contained report, digests and row arithmetic without executing training."""
import csv, hashlib, json, re, sys
from pathlib import Path
from statistics import fmean
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/personal'


def read(p):
    with (OUT/p).open() as f:
        lines=list(csv.DictReader(f,delimiter='\t'))
    assert lines and all(None not in r and None not in r.values() for r in lines),p
    return lines


def j(p):
    return json.loads((OUT/p).read_text())


def check():
    assert __debug__
    checks={}
    for path in OUT.rglob('*.json'):
        j(path)
    for path in OUT.rglob('*.tsv'):
        read(path)
    for path in [*OUT.rglob('*.md'),ROOT/'daily/2026-12-11-personal.md',ROOT/'personal/README.md']:
        for url in re.findall(r'\]\(([^)\s]+)\)',path.read_text()):
            if '://' in url or url.startswith('#'):continue
            link=(path.parent/url.split('#')[0]).resolve()
            assert link.is_relative_to(ROOT) and link.exists(),(path,url)
    audit=j('crosscheck/status.json')
    assert not audit['errors'] and not audit['all_r2_verified'] and not audit['repeated_formal_evidence']
    assert len(audit['chains'])==8 and len(audit['jobs'])==16 and audit['verified_chains']==0
    c=read('cells.tsv')
    assert len(c)==1405 and len({(r['table'],r['task'],r['window'],r['metric']) for r in c})==len(c)
    for r in c:
        for k,l in (('measured','delta'),('self_snapshot','snapshot_delta')):
            if r[k]=='NA':assert r[l]=='NA'
            else:assert abs(float(r[k])-float(r['paper'])-float(r[l]))<1e-9,r
    checks['cells']=len(c)
    m=read('matrix.tsv')
    assert len(m)==28 and len({r['编号'] for r in m})==28
    assert all(len(r)==27 and all(r.values()) and (OUT/r['证据']).is_file() for r in m)
    assert [r['编号'] for r in m if 'G' in r['分类']]==['XI-B']
    checks['matrix_fields']=20
    checks['matrix_items']=len(m)
    g=read('gradient/gradients.tsv')
    assert [int(r['H']) for r in g]==[64,128,256,320,500]
    assert all(-1.000001<=float(x['cos128'])<=1.000001 and float(x['theta_l2'])>0 for x in g)
    meta=j('gradient/setup.json')
    assert float(g[1]['cos128'])==1. and meta['H64_fd_relative_error']<1e-6 and meta['optimizer_updates']==0
    checks['derivative_windows']=len(g)
    ledger=read('r3r/ledger.tsv')
    from collections import Counter
    assert len(set((x['group'],x['task'],x['window']) for x in ledger))==len(ledger)==158
    assert Counter(x['coverage'] for x in ledger)=={'common':110,'NPZ-only':6,'official-only':42}
    assert all(len(x['csv_sha256'])==len(x['config_sha256'])==len(x['model_sha256'])==64 for x in ledger)
    raw=read('r3r/artifacts.tsv')
    assert len({r['csv_sha256'] for r in raw})==19
    for p in ('r3r/windows.tsv','r3r/all_official_windows.tsv'):
        windows=read(p)
        for x in windows:
            assert sum(int(x[k]) for k in ['tp','tn','fp','fn'])==int(x['n'])
            assert int(x['gate_open'])==int(x['fp'])+int(x['tp'])
            assert abs(fmean(float(x[k]) for k in ('Fx_N','Fy_N','Fz_N'))-float(x['xyz_N']))<2.e-6
    for r in read('r3r/means.tsv'):
        if r['window']=='full' and r['subset']=='all':
            data=[x for x in read('r3r/tasks.tsv') if x['group']==r['group']]
            for k in ['Fz_N','xyz_N','arm_deg']:
                assert abs(fmean(float(d[k]) for d in data)-float(r[k]))<1e-7
    checks['extra_trajectories']=len(raw)
    checks['extra_steps']=sum(int(x['n']) for x in raw)
    assert checks['extra_steps']==17638 and len(raw)==24
    assert len(read('comparison/three_hosts.tsv'))==891 and len(read('comparison/platform_cells.tsv'))==2097
    for k,n in (('w1_inspection',4),('parameter_tracks',2)):
        docs=j('parameter_tracks/run.json') if k=='parameter_tracks' else [j(p) for p in (OUT/k).glob('*/diagnostic.json')]
        assert len(docs)==n
        for r in docs:
            prefix=k+'/'+r['case']+'/' if k=='w1_inspection' else k+'/'+r['track'].split('.')[0]
            log,score=('eval.txt','weight_all_eval.json') if k=='w1_inspection' else ('.txt','.json')
            for file,label in ((log,'log_sha256'),(score,'result_sha256')):
                assert hashlib.sha256((OUT/(prefix+file)).read_bytes()).hexdigest()==r[label]
    assert not j('bc/bc.json')['bc_training_started'] and not j('bc/bc.json')['strict_reproduction']
    assert sum(x['agrees_at_display']=='True' for x in read('baselines/xi/cells.tsv'))==12
    assert j('materials/packing.json')['different']==0
    assert j('materials/protection.json')['same_size_mtime_and_sha256']==1737
    web=(OUT/'index.html').read_text()
    data=json.loads(web.split('id="data" type="application/json">',1)[1].split('</script>',1)[0])
    assert data['refs']==audit['refs'][:3] and data['cells']==[{k:None if v=='NA' else v for k,v in r.items()} for r in c]
    assert '@@' not in web and len(data['runs'])==19 and len(data['direct'])==42
    assert data['verified']==audit['verified_chains'] and len(data['matrix'])==len(m)
    checks['report']=hashlib.sha256(web.encode()).hexdigest()
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    check()
