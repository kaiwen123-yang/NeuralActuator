"""Read previously qualified models without moving failed runs. Never launch a formal retry."""
from pathlib import Path
import os,sys
r=Path(os.environ['NA_ROOT']);k=Path(os.environ.get('WIDE_KIT',r/'project'))
sys.path.insert(0,str(k/'server96'))
from common import *
from wide_plan import groupmeta,PUB
from wide_safety import servers,clients
from measure import procs
from qualify import check_case
import psutil
def isolated_spec():
    assert os.environ['WIDE_DIAGNOSTICS_ONLY']=='1'
    assert not servers() or all(not clients(sid) for sid in servers())
    m=read(STATE/'jobs/W1.json')
    assert m['status']=='training'
    assert set(procs())-servers()=={41479} and Path(psutil.Process(41479).cwd())==ROOT/m['training_path']
    for code in ('S1','F1','F2'):assert read(STATE/'jobs'/(code+'.json'))['status']=='failed'
    configs={}
    for c,d in [('P1','P1-a4z7x9j1'),('U1','U1-l8nj86ey'),('U2','U2-i8en4fah')]:
        configs[c]=groupmeta(c,ROOT/'wide'/d)
    for c,frac,name in [('F1',.14,'no_load_no_gripper-o3ko61eh'),('F2',.135,'no_load_with_gripper-k6lj9w4z')]:
        _,rr=check_case(ROOT/'parallel'/name,c)
        configs[c]=dict(case=name,peak_mib=max(x['process_mib'] for x in rr),fraction=frac)
    need=sum(x['peak_mib'] for x in configs.values())+read(STATE/'weight_all.diagnostic.json')['peaks']['all']['process_mib']
    assert 97887-need-1024>=9500
    return dict(selected=dict(codes=list(configs)),incumbents={'W1':dict(pid=41479)},configs=configs)
