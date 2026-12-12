"""Read-only attribution and peak accounting shared by the D54 dispatcher and workers."""
from common import *
from fill_policy import SIX,ALLOWED,PROBES,ACTIVE,plan,budget,cost,RESERVE
from relay_policy import require
from measure import procs,check_free
import psutil,fcntl
import future_env as future
AREA=future.AREA
PUB=PUBLIC/'parallel/backfill-20261212'
ROSTER=STATE/'expanded-def9b7ff6652.json'
OLD_ID='S1-force_sensor-bn1cm4f2'
ORIGINAL_MPS=set(SIX)-{'W1'}
PIPE=ROOT/'wide-services/formal-1797012173/pipe'
REVISION=git(KIT,'rev-parse','HEAD')
def manifest(c):
    f=STATE/'jobs'/(c+'.json')
    m=read(f) if f.exists() else {}
    return {} if future.is_pending(c,m) else m
def current():
    return {f.stem:m for f in (STATE/'jobs').glob('*.json') if (m:=manifest(f.stem))}
def roster():
    g=read(ROSTER)
    require(g['name']=='def9b7ff6652' and g['primary_pid']==41479 and g['coordinator']==68785 and g['daemon']==68783,'group changed')
    require(g['commit']=='449defc5668102744b28b0f00d049f325488ec95' and g['slots']==5 and g['pipe']==str(PIPE),'invalid private service')
    probes={'diagnostics/'+k for k in ('S1',*PROBES)}
    require(ORIGINAL_MPS<=set(g['codes'])<=((ALLOWED-{'W1'})|probes),'invalid job list')
    require(sha(PUBLIC/'parallel/expansion-20261212/isolated-replay/decision.json')==g['decision_sha256'],'qualification changed')
    return g
def register(code,probe=None):
    # Only the lookup list for GPU cwd validation changes. Never edit quotas,
    # start a new MPS client, or place a diagnostic in the formal job inventory.
    g=roster()
    before=sha(ROSTER)
    name=code
    if probe is not None:
        name='diagnostics/'+code
        require(probe.resolve()==probe and probe.is_relative_to(AREA/'probes'),'diagnostic path')
        write(STATE/'jobs'/(name+'.json'),dict(status='diagnostic',code=code,formal=False,
            training_path=str(probe.relative_to(ROOT)),at=now(),git=REVISION))
    if name not in g['codes'] and not (STATE/'expanded-formal-01.exit').exists():
        require((AREA/'enabled.json').is_file() and read(AREA/'enabled.json')['git']==REVISION,'missing dispatch handover')
        require(sha(ROSTER)==before,'concurrent registry change')
        backup=AREA/'rosters'/(before+'.json')
        if not backup.exists():write(backup,g)
        g['codes'].append(name)
        write(ROSTER,g)
        write(PUB/('registration-'+name.replace('/','-')+'.json'),dict(at=now(),code=name,
              before=before,after=sha(ROSTER),role='cwd verification only',mps_client=False))
def guard_master():
    w=manifest('W1')
    require(w['run_id']==SIX['W1'],'unexpected W1 identity')
    if (AREA/'enabled.json').exists():
        future.ownership()
        if w['status'] in ('complete','evaluation_incomplete','failed'):
            require(type(w.get('training_exit_code'))==int,'missing W1 exit')
            return
    p=psutil.Process(41411)
    require(p.cmdline()[-1]==str(ROOT/'project/server96/queue96.py') and not (STATE/'queue.exit').exists(),'legacy driver ended unexpectedly')
    require(w['status'] in ('training','evaluating'),'unexpected W1 status')
    require(not (ROOT/'runs'/SIX['W1']/'evaluation/raw/launch.json').exists(),'original W1 evaluation in progress')
def waiting_w1(tasks):
    return tasks['W1']['status']=='evaluating' and not (ROOT/'runs'/SIX['W1']/'evaluation/raw/launch.json').exists()
def identify(tasks,checking_evaluation=False):
    g=roster()
    table={}
    for k,m in tasks.items():
        if m.get('status') not in ACTIVE or not m.get('training_path'):continue
        p=ROOT/'runs'/m['run_id']/'code/NeuralActuator'
        require(p.resolve()==p and p==ROOT/m['training_path'] and p.is_relative_to(ROOT/'runs'),'unknown worktree')
        table[p]=k
    used={}
    for pid,mem in procs().items():
        p=psutil.Process(pid)
        if p.name()=='nvidia-cuda-mps-server':
            require(p.ppid()==g['daemon'] and p.environ().get('CUDA_MPS_PIPE_DIRECTORY')==str(PIPE),'foreign service')
            continue
        cwd=Path(p.cwd()).resolve()
        if checking_evaluation and cwd not in table:
            # Existing workers may switch to their own reserved evaluator while
            # another worker is still qualifying. Accept only a registered probe.
            valid=[]
            for code in ('S1',*PROBES):
                probe=manifest('diagnostics/'+code)
                if not probe or probe.get('git')!=REVISION:continue
                path=ROOT/probe['training_path']
                if cwd==path/'shape' and path.is_relative_to(AREA/'probes') and probe.get('formal') is False:
                    valid.append(code)
            require(len(valid)==1 and not p.environ().get('CUDA_MPS_PIPE_DIRECTORY') and
                any(Path(x).name in ('diag.py','slot_probe.py','evaluate_actuator.py') for x in p.cmdline()),'unexpected GPU probe')
            continue
        require(cwd in table,'unknown CUDA process')
        k=table[cwd];cmd=p.cmdline()
        require(k not in used and any('actuator' in s for s in cmd),'unverified client')
        pipe=p.environ().get('CUDA_MPS_PIPE_DIRECTORY')
        historical=k in SIX and tasks[k]['run_id']==SIX[k]
        require(pipe==(str(PIPE) if historical and k in ORIGINAL_MPS else None),'wrong service')
        if historical and k in ORIGINAL_MPS:require(k in g['codes'],'unregistered MPS client')
        if not historical:require(tasks[k].get('git')==REVISION,'other dispatcher')
        require(mem is not None and 0<mem<97887*2**20,'invalid process measurement')
        used[k]=mem/2**20
    return used
def observe_plan(skip=(),floor=0):
    guard_master()
    tasks=current()
    used=identify(tasks)
    hw=check_free()
    is_old=tasks['S1']['run_id']==OLD_ID
    if is_old:require(tasks['S1']['status']=='failed' and tasks['S1']['training_exit_code']==1,'old S1 changed')
    enabled=read(AREA/'enabled.json') if (AREA/'enabled.json').exists() else {}
    retry=enabled.get('p1_retry_of')==SIX['P1'] and enabled.get('git')==REVISION
    r=plan(tasks,hw,used,waiting_w1(tasks),(PUB/'W1-replay.json').is_file(),skip,floor,is_old,owned=bool(enabled),p1_retry=retry)
    r.update(owners=sorted(used),anon_mib=round(hw['anon_mib'],1),disk_free_gib=round(hw['disk_free_gib'],1))
    return r
def before_launch(code,q,shared=True):
    # A fresh launch may not rely on a momentarily vacant evaluator slot.
    # During a worker's own training/evaluation transition drop its old reservation once.
    tasks=current();used=identify(tasks)
    if code not in ('replay',) and code in tasks and tasks[code]['status'] in ACTIVE:
        require(code not in used and tasks[code]['git']==REVISION,'overlap or owner changed')
        tasks.pop(code)
    hw=check_free()
    if shared:
        guard_master()
        s=budget(tasks,hw,used,waiting_w1(tasks),launching=code)
        require(s['slots']>=1 and s['available_mib']>=cost(code,q,hw['total_mib'])+RESERVE,'insufficient reserved capacity')
    require(hw['free_mib']>=cost(code,q,hw['total_mib'])+RESERVE and hw['anon_mib']<62000 and hw['disk_free_gib']>45,'insufficient physical capacity')
    return sorted(procs())
def shape_evidence():
    from audit import audit
    from relay import validate_kit
    items,shapes=validate_kit()
    require(items==audit(AREA/'input-check'),'original inputs changed')
    require(sha(AREA/'input-check/files.tsv')==read(STATE/'gate.json')['source'],'source delta')
    rows=tsv(PUBLIC/'parallel/saturation-6p_9ej6r/windows.tsv')
    older=read(STATE/'force_sensor.diagnostic.json')
    require(older['status']=='passed' and [r['window'] for r in older['windows']]==[128,256,320],'S1 prior evidence')
    refs=[r for r in rows if r['code']=='S1']
    require(len(refs)==3 and max(float(r['process_mib']) for r in refs)<=28000,'S1 historical peak')
    require(max(r['allocator_peak_bytes_cumulative'] for r in older['windows'])<.195*97887*2**20,'smallest pool under prior use')
    from fill_policy import BUDGET
    for c in SIX:
        data=tsv(PUBLIC/'parallel/expansion-20261212/shapes.tsv') if c[0] in 'PU' else rows
        z=[r for r in data if r['code']==c and (c!='P1' or float(r['fraction'])==.06)]
        key='peak_process_mib' if c[0] in 'PU' else 'process_mib'
        require(max(float(r[key]) for r in z)<=BUDGET[c],'peak changed')
        require(max(int(r['window']) for r in z)==items[c]['settings']['rollout_steps'],'max window missing')
    return items
