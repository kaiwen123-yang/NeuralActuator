"""Read versioned H-specific URDF and gripper Xacro as XML. No ROS nodes or device queries."""
import csv,sys,json,hashlib,subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from piper_offline import require
from piper_audit import tab,sha

def pose(e):
    a,b,c=map(float,e.attrib['rpy'].split())
    u,v,w=np.cos([a,b,c])
    x,y,z=np.sin([a,b,c])
    t=np.eye(4)
    t[:3,:3]=[[v*w,x*y*w-u*z,u*y*w+x*z],[v*z,x*y*z+u*w,u*y*z-x*w],[-y,x*v,u*v]]
    t[:3,3]=list(map(float,e.attrib['xyz'].split()))
    return t

def run(base,out):
    project=base/'OSCBF-research'
    sdk=project/'src/pyAgxArm'
    ros=project/'ros_ws/src/agx_arm_ros'
    ur=ros/'src/agx_arm_description/agx_arm_urdf'
    hw=ur/'piper_h/urdf'
    docs=base/'pi-q12-data/20261122_q12_recollect_01'
    proto=docs/'after_reported_home_01/protocol_sheet.txt'
    files=[hw/'piper_h_description.urdf',hw/'piper_h_with_gripper_description.xacro']
    extra=[docs/'manual_body.html',docs/'manual_text.txt',proto,sdk/'docs/piper/firmware_reference.md',
           sdk/'pyAgxArm/protocols/can_protocol/drivers/piper/default/parser.py',
           sdk/'pyAgxArm/protocols/can_protocol/drivers/effector/agx_gripper/default/parser.py',
           ros/'src/agx_arm_ctrl/agx_arm_ctrl/agx_arm_ctrl_single_node.py']
    sources={}
    for name,d in [('sdk',sdk),('ros2',ros),('urdf',ur)]:
        sources[name]=subprocess.check_output(['git','-C',d,'rev-parse','HEAD'],text=True).strip()
        require(not subprocess.check_output(['git','-C',d,'diff','HEAD','--name-only']),'changed model tree')
    sources['hashes']={k:sha(p) for k,p in zip(['arm','gripper','manual','manual_text','protocol','firmware_ref','parser','gripper_parser','ros_node'],files+extra)}
    require(sources['hashes']['manual']=='907b17869c38695dcc97d7c83aa3d5d75e58a32ab160fbcb18389c5219eece49','manual revision')
    require(sources['hashes']['protocol']=='5022630d8f16f4bf5a67e96f76e23263806cb011076d15c1600270c8f51065da','protocol revision')
    links=[];joints=[];T={'world':np.eye(4)}
    for p in files:
        robot=ET.parse(p).getroot()
        require(robot.get('name')=='piper_h','model')
        for link in robot.findall('link'):
            e=link.find('inertial')
            if e is None:continue
            d=e.find('inertia').attrib
            ixx,ixy,ixz,iyy,iyz,izz=[float(d[k]) for k in 'ixx ixy ixz iyy iyz izz'.split()]
            I=np.array([[ixx,ixy,ixz],[ixy,iyy,iyz],[ixz,iyz,izz]])
            vals=np.linalg.eigvalsh(I)
            links.append(dict(link=link.get('name'),kg=float(e.find('mass').get('value')),com_m=e.find('origin').get('xyz'),
                              rpy=e.find('origin').get('rpy'),**d,min_eigen=float(vals[0]),positive=bool(min(vals)>0),
                              triangle=bool(vals[0]+vals[1]+1e-12>=vals[2])))
        for j in robot.findall('joint'):
            par=j.find('parent').get('link');child=j.find('child').get('link')
            x=j.find('origin')
            T[child]=T[par]@pose(x)
            axis=j.find('axis');limits=j.find('limit');mimic=j.find('mimic')
            z=axis.get('xyz') if axis is not None else ''
            axis0=T[child][:3,:3]@np.fromstring(z,sep=' ') if z else []
            joints.append(dict(name=j.get('name'),kind=j.get('type'),parent=par,child=child,
                xyz_m=x.get('xyz'),rpy_rad=x.get('rpy'),axis_local=z,zero_axis_world=' '.join('%.7g'%v for v in axis0),
                lower=limits.get('lower') if limits is not None else '',upper=limits.get('upper') if limits is not None else '',
                mimic=mimic.get('joint') if mimic is not None else '',ratio=mimic.get('multiplier') if mimic is not None else 'NA'))
    require([j['name'] for j in joints if j['kind']=='revolute']==['joint'+str(k)for k in range(1,7)],'order')
    diag=base/'pi-q12-data/20261122_start_diagnosis'
    fw=json.loads((diag/'logs/firmware_20261122_150254_718514.json').read_text())
    calib=json.loads((diag/'wrist_rgb_calibration.json').read_text())
    C=np.array(calib['T_flange_camera'])
    require(calib['parent_frame']=='flange_link' and np.allclose(C[:3,:3].T@C[:3,:3],np.eye(3),atol=1e-5) and
            np.isclose(np.linalg.det(C[:3,:3]),1),'extrinsic')
    sources.update(archive_date='2026-11-22',historical_model=fw['robot'],historical_profile=fw['sdk_profile'],
                   historical_software=fw['firmware']['software_version'],camera=dict(parent=calib['parent_frame'],frame=calib['image_frame'],
                   views=calib['independent_views'],size=calib['image_size_wh'],valid_rigid_matrix=True),
                   total_kg=sum(x['kg'] for x in links),base_and_arm_kg=sum(x['kg'] for x in links[:7]),
                   T_base_flange_urdf_zero=T['flange_link'].round(8).tolist(),tcp_verified=False,as_mounted_inertia_verified=False)
    out.mkdir(exist_ok=False)
    tab(out/'inertia.tsv',links);tab(out/'joints.tsv',joints)
    (out/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(sources)
if __name__=='__main__':run(*(Path(x).resolve() for x in sys.argv[1:]))
