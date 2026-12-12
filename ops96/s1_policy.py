"""Pure admission checks for the one S1 attempt. No timers or signals."""
SIX={'F1':'F1-no_load_no_gripper-sfnjxv2c','F2':'F2-no_load_with_gripper-ejbilzih',
     'U1':'U1-lift_hold-3ly_p9dq','U2':'U2-pick_place-471shviy','P1':'P1-franka_lift_hold-egr_mn9i',
     'W1':'W1-weight_all-znegww3m'}
DONE={'complete','failed','evaluation_incomplete'}
def reasons(jobs,group_closed,other_gpu,hw):
    blocked=[]
    for name,run in SIX.items():
        m=jobs.get(name,{})
        if m.get('run_id')!=run:raise ValueError('incumbent changed '+name)
        if m.get('status') not in DONE or type(m.get('training_exit_code'))!=int:
            blocked.append(name)
    if any(m.get('status') in ('training','preparing','evaluating') for k,m in jobs.items() if k not in SIX and k!='S1'):
        blocked.append('another active job')
    if not group_closed:blocked.append('five-worker group still present')
    if other_gpu:blocked.append('GPU in use')
    if not hw['gpu'].startswith('NVIDIA RTX PRO 6000') or hw['total_mib']<95000:raise ValueError('unexpected device')
    if hw['free_mib']<.94*hw['total_mib']:blocked.append('GPU not free')
    if hw['memory_max']<120*2**30 or hw['anon_mib']>60000 or hw['cpu_max']!='2500000 100000':blocked.append('CPU or RAM')
    if hw['disk_free_gib']<50:blocked.append('disk')
    return blocked
def check_updates(updates):
    if [v['window'] for v in updates]!=[128,128,256,256,320,320]:raise ValueError('windows or rejected update')
    for i,v in enumerate(updates):
        if not (v['step_before']==i and v['step_after']==i+1 and v['batch']==32 and v['backend']=='gpu'
                and v['x64'] and v['accepted'] and v['grad_finite'] and v['finite'] and not v['total_notfinite']
                and not v['nan_in_outputs'] and v['max_param_delta']>0):raise ValueError('invalid update')
