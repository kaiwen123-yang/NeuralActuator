"""Inventory pinned hardware sources, instrument receipt requirements and named channels."""
from readiness import *
from statistics import median
import importlib.util
def run(repo,src,work):
    out=work/'public/interfaces';out.mkdir(exist_ok=True);need(not any(out.iterdir()),'new interface output required')
    hist=work/'private/history'
    records=rows(hist/'can-streams.tsv');meta=read(hist/'audit.json')
    path=work/'private/model'
    joints=rows(path/'joints.tsv')
    need([x['name'] for x in joints if x['kind']=='revolute']==['joint'+str(i) for i in range(1,7)],'H-specific model')
    installed=read(path/'sources.json')
    need(Counter(x['kind'] for x in joints)=={'revolute':6,'fixed':3,'prismatic':3} and installed['historical_model']=='piper_h','H revision')
    summary=[]
    def record(indices,label,piper,unit,sources,review):
        rates=[float(r['hz']) for r in records if int(r['can_id'],0) in sources and r['hz'] not in ('','NA','None')]
        summary.append(dict(omx_index=indices,source_signal=label,piper_candidate=piper,canonical_unit=unit,
          nominal_ids=','.join(hex(i) for i in sources) or 'NA',streams=len(rates),archived_median_hz=round(median(rates),3) if rates else 'NA',
          open_check=review,site_confirmed=False))
    position=range(0x2a5,0x2a8);high=range(0x251,0x257);low=range(0x261,0x267)
    record('00-04','goal_pos[5]','goal_rad[6]','rad',range(0x155,0x158),'verify six actually submitted targets; no H jaw angle equivalent')
    record('05-08','pos[4]','q_rad[6]','rad',position,'joint order, sign and mechanical zero')
    record('09','aperture','width_m[1]','m',[0x2a8],'total width versus single-finger coordinate, offset and mode')
    record('10-14','current[5]','current_A[6]','A',high,'signedness and scale; no jaw motor current substitution')
    record('15-19','velocity[5]','velocity_rad_s[6]','rad/s',high,'motor vs output shaft, drive ratio and sign')
    record('20-24','volts[5]','voltage_V[6]','V',low,'verify voltage scale and sample age')
    record('25-29','temp[5]','motor_C[6]','degC',low,'driver and coil temperature stay separate')
    record('30','goal_aperture','goal_width_m[1]','m',[0x159],'actual command timing and width mode')
    record('31-34','goal_pos[:4]-pos[:4]','goal_rad-q_rad','rad',[],'aligned six-joint data only')
    record('35','goal_aperture-aperture','goal_width_m-width_m','m',[],'require calibrated widths')
    record('extra','status','arm_status, drive_status, gripper_status, fault_word','codes',[0x2a1],'keep unresolved flags out of training data')
    record('reference','external force','force_N[3]','N',[],'separate mass, gauge and six-axis provenance; no gripper effort substitution')
    table(out/'signal_map.tsv',summary)
    lines=rows(work/'public/stage01/omx_inventory.tsv')
    counts=Counter(x['family'] for x in lines)
    need(sum(counts.values())==350 and counts['force_sensor']==120,'OMX inventory')
    table(out/'inventory.tsv',[
      dict(item='OMX_leader_follower',expected='2 x OpenManipulator-X, 5 x XM430-W350 per arm',checked='teleop/omx/README.md',physical='unknown'),
      dict(item='OMX_interfaces',expected='U2D2 pair in collection README; board identity pending',checked='teleop/omx/README.md and paper Appendix A',physical='unknown'),
      dict(item='OMX_dynamics',expected='4 hinges, 2 slides, 5 inputs',checked='loaded scene.xml and finite static forward',physical='unknown'),
      dict(item='OMX_teleop',expected='ROS 1 messages and full goal/feedback timing',checked='file-only import audit',physical='unknown'),
      dict(item='six_axis',expected='independent calibration, axis transform, zero and shared clock',checked='recorded CSV plus synthetic parse and axis checks',physical='unknown'),
      dict(item='single_axis',expected='calibrated signed force and height, complete timestamped records',checked='six Table VI slots and negative tests',physical='unknown'),
      dict(item='expert',expected='original demos, timestamps and target order; frozen front end and policies',checked='90 NAD files, no 100 g evidence',physical='unknown'),
      dict(item='PIPER_H',expected='six joints and separately calibrated gripper',checked='archived model and streams only',physical='unknown')])
    # Keep recorded protocols, simulated outcomes and paper conditions apart.
    versions={}
    for package in ['rospy','soft_hand_control','dynamixel_sdk','serial','numpy','matplotlib']:
        versions[package]=bool(importlib.util.find_spec(package))
    inventory=list((src/'teleop/omx/msg').glob('*.msg'))
    need(len(inventory)==5,'ROS source messages')
    driver=(src/'teleop/omx/dxl_arm.py').read_text()
    need('rospy.init_node' in driver,'expected ROS import side effect')
    ev=(src/'evaluate_actuator.py').read_text()
    need("if 'front' in task_name.lower()" in ev and "elif 'top' in task_name.lower()" in ev and "results[f'Force@{window}']" in ev,'gauge')
    raw=rows(hist/'can-files.tsv')
    need(len(raw)==23 and sum(int(r['rows']) for r in raw)==meta['raw']['rows'],'CAN archive')
    calibration=read(path/'sources.json')
    need(not calibration['tcp_verified'] and not calibration['as_mounted_inertia_verified'],'unexpected hardware qualification')
    # No absolute paths, raw messages or personal identifiers in this receipt.
    prior=repo/'reports/dev2/dev2-20261211-pm'
    repeated={}
    for sub,name in [('history','audit.json'),('model','sources.json'),('model','joints.tsv'),('model','inertia.tsv')]:
        x=work/'private'/sub/name
        repeated[name]=dict(sha256=sha(x),identical_to_prior=sha(x)==sha(prior/sub/name))
    training=src.parents[1]/'NA-R2-free-F9ocHNeG'
    failure=(training/'train.log').read_text(errors='replace')
    alloc=re.findall(r'Out of memory while trying to allocate (\d+) bytes',failure)
    queue=int((src.parents[1]/'free-queue-KhCpYDRa/queue.exit').read_text().strip())
    need(alloc and queue==1 and '2000/100000' in failure,'free queue evidence')
    check=work/'logs/test_piper.log'
    need('Ran 22 tests' in check.read_text() and check.read_text().rstrip().endswith('OK'),'original tests')
    save(out/'offline_checks.json',dict(upstream=UP,dev2=DEV,original_ros_messages=len(inventory),imports_visible_in_project_python=versions,
      original_omx_csv_by_family=counts,actual_hardware_inventory='pending',serial_opened=False,robot_programs_started=False,
      tests_passed=22,raw_files=len(raw),raw_rows=meta['raw']['rows'],piper=meta['demo'],other_capture_pairs=meta['aux'],
      piper_model_sha256=installed['hashes']['arm'],piper_gripper_sha256=installed['hashes']['gripper'],
      arm_joint_count=6,gripper_mimic=[v['ratio'] for v in joints if v['mimic']],
      actual_piper_dimensions_confirmed=False,repeated=repeated,
      dev2_F1=dict(queue_exit=queue,observed_updates_before_halt=2000,allocation_bytes=int(alloc[-1]),training_log_sha256=sha(training/'train.log'),
                   old_run_preserved=True,restarted=False)))
    print(json.dumps(read(out/'offline_checks.json')))
if __name__=='__main__':run(*(Path(x).resolve() for x in sys.argv[1:]))
