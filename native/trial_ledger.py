"""Write empty research ledgers, with no robot interface and no prefilled trial outcomes."""
from pathlib import Path
from collections import Counter
import sys,csv,json
from piper_offline import require,SIZES
from piper_audit import tab

ROOT=Path(__file__).resolve().parents[1]
TRIAL_FIELDS=('measured_g object_id center_of_mass contact_height_mm device_config '
              'tool_config session boot_id clock_map run_order prep_pose command_log feedback_log '
              'expert_manifest bc_train_loads_g pretrain_loads_g actuator_sha256 normalizer_sha256 '
              'frozen_before_sha256 frozen_after_sha256 policy_sha256 policy_seed config_sha256 '
              'actual_action_spec action_ts_index prediction_log force_reference reference_calibration '
              'force_frame success_rule_id hold_time_s drop_zone_id start_ns end_ns release_ns '
              'success failure_type protection_code protection_ts_ns intervention video_id video_sync '
              'raw_manifest_sha256 inclusion_decision exclusion_reason review_id notes').split()

def read_csv(path):
    with path.open(encoding='utf-8',newline='') as f:
        yield from csv.DictReader(f,delimiter='\t')

def trials(platform):
    omx=platform=='OMX'
    for task,code,g in [('lift_hold','L',400),('pick_place','P',500)]:
        for policy,p in [('position','A'),('position_frozen_force','B')]:
            for n in range(1,41):
                yield dict(trial_id=f'{platform}-{code}{p}-{n:02d}',platform=platform,task=task,
                           policy=policy,slot=n,planned_g=g if omx else '',
                           bc_history=8,na_context=9 if p=='B' else '',action_dim=5 if omx else 7,
                           **{k:'' for k in TRIAL_FIELDS},state='unrun' if omx else 'unassigned')

def make(out):
    out.mkdir(parents=True,exist_ok=False)
    stats={}
    for model in ('OMX','PIPER_H_PC'):
        f=out/(model+'.tsv')
        tab(f,list(trials(model)))
        rs=list(read_csv(f))
        counts=Counter((r['task'],r['policy']) for r in rs)
        require(len(counts)==4 and set(counts.values())=={40} and len({r['trial_id'] for r in rs})==160,'counts')
        require(not any(r[k] for r in rs for k in TRIAL_FIELDS),'prefilled')
        require(not any(r['planned_g']for r in rs) if model!='OMX' else all(int(r['planned_g'])==dict(lift_hold=400,pick_place=500)[r['task']] for r in rs),'loads')
        stats[model]=dict(groups={'/'.join(k):v for k,v in counts.items()},performed=0,results=0)
    tasks=list(read_csv(ROOT/'reports/dev2/r0/tasks.tsv'))
    tasks=[x for x in tasks if x['task'].split('/')[0] in ('force_unlabeled','weight','force_sensor','motor_condition')]
    require(len(tasks)==35 and sum(int(t['files']) for t in tasks)==350,'published list changed')
    collect=[]
    for t in tasks:
        key=t['task']
        family=key.split('/')[0]
        pair_id=key.removesuffix('_ref') if family=='force_sensor' else ''
        collect.append(dict(source_task=key,source='NAD',original_paths=t['files'],train=t['train'],validation=t['validation'],test=t['test'],
                            matched_pair=pair_id,required_reference={'force_sensor':'matched_reference' if key.endswith('_ref') else 'calibrated_six_axis',
                            'weight':'unloaded' if key.endswith('no_force') else 'weighed_object_and_support_interval',
                            'force_unlabeled':'none','motor_condition':'original_condition_and_load_record'}[family],
                            omx_capture='unrun',piper_equivalence='unconfirmed',piper_g='',piper_capture='unrun'))
    for key,ref in [('lift_hold_100g','weighed_object_and_support_interval'),('pick_place_100g','weighed_object_and_support_interval'),
                    ('gauge_front_1_to_3','gauge_axis'),('gauge_top_1_to_3','gauge_axis'),('adaptation_12','identity_of_7810_frames'),
                    ('expert_bc','expert_tx_and_telemetry'),('visual_6_frames','camera_mask_and_extrinsic')]:
        collect.append(dict(source_task=key,source='paper_only',original_paths='',train='',validation='',test='',matched_pair='',
                            required_reference=ref,omx_capture='unrun',piper_equivalence='unconfirmed',piper_g='',piper_capture='unrun'))
    tab(out/'collection.tsv',collect)
    stats['collection']=dict(published_groups=len(tasks),additional_checklist_rows=len(collect)-len(tasks),executed=0)
    (out/'verification.json').write_text(json.dumps(stats,indent=2)+'\n')
    metadata=dict(format='piper_h/1',model='piper_h',source=None,session=None,boot=None,episode=None,segment=None,
        task=None,split_provenance=None,joint_order=['joint'+str(n)for n in range(1,7)],clock='monotonic_ns',clock_map=None,
        firmware=None,sdk_revision=None,urdf_sha256=None,mount_calibration=None,current_calibration=None,velocity_calibration=None,
        gripper_mapping=None,raw_manifest_sha256=None,bounds={},max_gap_ns=None,max_age_ns={k:None for k in SIZES},
        force_kind=None,force_frame=None,reference_calibration=None,measured_mass_kg=None)
    frame=dict(session=None,boot=None,episode=None,segment=None,t_ns=None,valid=False,cmd_source=None,
        tx_id=None,grip_tx_id=None,tx_ns=[None]*2,grip_tx_ns=[None]*2,wire_verified=False,rx_first_ns=None,rx_last_ns=None,
        fault_free_verified=False,source_ns={k:[None]*n for k,n in SIZES.items()},**{k:[None]*n for k,n in SIZES.items()},
        force_N=None,force_source=None,force_t_ns=None,reference_id=None,reference_valid=False,support_verified=False)
    for name,data in [('metadata',metadata),('frame',frame)]:
        (out/(name+'.template.json')).write_text(json.dumps(data,indent=2)+'\n')
    print(stats)
if __name__=='__main__':make(Path(sys.argv[1]))
