"""Admission math for D54, using the larger of observed and reserved process peaks."""
import math
from s1_policy import SIX,DONE
from relay_policy import require,ready
BUDGET={'W1':29526,'F1':14326,'F2':13862,'P1':6656,'U1':9932,'U2':9934}
PARENTS={'P2':'P1','P3':'P2','W2':'W1','W3':'W2','W4':'W1','X2':'X1'}
PROBES=('P1','O1','X1','X2','W4','W2','W3','P2','P3')
FRACTIONS={'U1':.094,'P1':.06,'P2':.06,'P3':.06,'W2':.16,'W3':.16,'W4':.115,'O1':.12,'X1':.12,'X2':.12,'replay':.06}
AFFINITY={'U1':'28-31','P1':'24-27','P2':'24-27','P3':'24-27','W2':'0-13','W3':'0-13','W4':'52-57','O1':'58-63','X1':'76-81','X2':'76-81','S1':'64-75','replay':'52-57'}
ALLOWED=set(SIX)|set(AFFINITY)-{'replay'}
ACTIVE={'training','preparing','evaluating'}
S_POOLS=(.28,.25,.24,.23,.22,.21,.20,.195)
LARGE_POOLS=(.36,.60)
RESERVE=12000
BOARD=1024
def cost(code,q,total):
    if code=='P1':return 6900
    if code=='U1' and q==FRACTIONS['U1']:return math.ceil(total*q)+1024
    if code in BUDGET:return BUDGET[code]
    if code in ('W2','W3'):return 17408
    if code in ('P2','P3','replay'):return 6900
    return math.ceil(total*q)+1024
def budget(tasks,hw,used,waiting_w1,launching=None):
    require(hw['gpu'].startswith('NVIDIA RTX PRO 6000') and hw['total_mib']>=95000,'hardware')
    require(hw['cpu_max']=='2500000 100000' and hw['memory_max']>=120*2**30,'limits')
    require(set(used)<=ALLOWED and set(tasks)<=ALLOWED,'unknown GPU participant or job')
    caps={}
    for k,run in SIX.items():
        if k in ('P1','U1') and k not in tasks and launching==k:continue
        if k=='U1' and tasks[k]['run_id']!=run:
            m=tasks[k]
            require(m.get('restart_of')==run and m.get('seed')==0 and m.get('mujoco')==m.get('mjx')=='3.10.0'
                and m.get('execution')=='CUDA' and m.get('allocation_fraction')==FRACTIONS[k]
                and m.get('initialization')=='fresh_original_seed' and m.get('run_id','').startswith('U1-lift_hold-')
                and m.get('parent') is None and m.get('parent_checkpoint_sha256') is None
                and m.get('batch')==16 and m.get('max_epochs')==100000,'wrong U1 replacement')
            continue
        if k=='P1' and tasks[k]['run_id']!=run:
            m=tasks[k]
            require(m.get('restart_of')==run and m.get('seed')==2 and m.get('mujoco')==m.get('mjx')=='3.10.0'
                and m.get('execution')=='CUDA' and m.get('allocation_fraction')==FRACTIONS[k]
                and m.get('initialization')=='fresh_original_seed' and m.get('run_id','').startswith('P1-franka_lift_hold-'),'wrong P1 replacement')
        else:require(tasks[k]['run_id']==run,'incumbent changed')
    for k,m in tasks.items():
        if k=='W1' and waiting_w1:
            require(m['status']=='evaluating' and k not in used and m.get('training_verified') and m.get('training_exit_code')==0,'W1 blocked evaluation')
            continue
        if m['status'] not in ACTIVE:
            require(m['status'] in DONE|{'blocked_parent','blocked_diagnostic'} and k not in used,'release not confirmed')
            if k in SIX:require(type(m.get('training_exit_code'))==int,'missing exit')
            continue
        q=m.get('allocation_fraction',0)
        if k not in BUDGET:
            require((k=='S1' and q in S_POOLS+LARGE_POOLS) or (k!='S1' and q==FRACTIONS[k]),'not a pooled job')
        expected=BUDGET['P1'] if k=='P1' and m['run_id']==SIX['P1'] else cost(k,q,hw['total_mib'])
        caps[k]=max(expected,math.ceil(used.get(k,0)))
    require(set(used)<=set(caps),'unaccounted process')
    # Charge unused capacity to peers even across training -> raw -> EMA gaps.
    measured=hw['free_mib']-sum(v-used.get(k,0) for k,v in caps.items())
    usable=math.floor(min(measured,hw['total_mib']-BOARD-sum(caps.values())))
    return dict(committed_mib=caps,free_mib=round(hw['free_mib'],2),available_mib=usable,
                slots=6-len(caps),reserve_mib=RESERVE,total_mib=hw['total_mib'])
def plan(tasks,hw,used,waiting_w1,done_replay,skip=(),floor=0,s_pending=True,owned=False,p1_retry=False):
    snapshot=budget(tasks,hw,used,waiting_w1)
    allowed=snapshot['available_mib']-RESERVE
    total=hw['total_mib']
    def choose(k,q):
        return dict(snapshot,action=k,fraction=q,cost_mib=cost(k,q,total))
    def ready_for(k):
        if k in tasks or k in skip:return False
        if k not in PARENTS:return True
        p=tasks.get(PARENTS[k])
        if not ready(p,k,PARENTS):return False
        if PARENTS[k]=='W1' and waiting_w1 and not done_replay:return False
        return True
    hold=dict(snapshot,action=None)
    if hw['disk_free_gib']<=50 or hw['anon_mib']>=56000 or snapshot['slots']<=0:return hold
    # Do not take the legacy queue's own slot once it starts a standalone evaluation.
    post_w1=owned and tasks['W1']['status'] in DONE
    if not post_w1 and tasks['W1']['status']!='training' and not waiting_w1:return hold
    if not used and not post_w1:return hold
    if waiting_w1 and not done_replay and 'replay' not in skip and allowed>=cost('replay',.06,total):
        return choose('replay',.06)
    next_ready=[k for k in ('W2','W3','P2','P3') if ready_for(k)]
    if s_pending and 'S1' not in skip:
        candidates=S_POOLS if floor<=.28 else LARGE_POOLS
        options=[q for q in candidates if q>=floor and cost('S1',q,total)<=allowed]
        if options:
            if snapshot['slots']>1:
                for k in next_ready:
                    for q in options:
                        if cost('S1',q,total)+cost(k,FRACTIONS[k],total)<=allowed:return choose('S1',q)
            return choose('S1',options[0])
    if p1_retry and owned and 'P1' not in skip:
        m=tasks['P1']
        if m['run_id']==SIX['P1'] and m['status']=='failed' and m['training_exit_code']==1 and m.get('nan_abort'):
            if cost('P1',FRACTIONS['P1'],total)<=allowed:return choose('P1',FRACTIONS['P1'])
    for k in next_ready:
        q=FRACTIONS[k]
        if cost(k,q,total)<=allowed:return choose(k,q)
    # Hold small gaps for S1 until its first viable combined release. The P
    # chain may recycle its own short slot without exceeding its measured peak.
    if s_pending and 'S1' not in skip:return hold
    for k in ('W4','O1','X2','X1'):
        if ready_for(k) and cost(k,FRACTIONS[k],total)<=allowed:return choose(k,FRACTIONS[k])
    return hold
