"""Task-specific diagnostics, using the nominal point 142.5 mm along flange +Z."""
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco as mj
from pathlib import Path
from piper_physics import generate
m=mj.MjModel.from_xml_string(generate(Path.home()/"research/OSCBF-research/models/piper_h_with_gripper.urdf")[0])
d=mj.MjData(m)
def measure(row,x):
    f=row['family']
    reported=1000*x["end_xyz_m"]+142.5*Rotation.from_euler("xyz",x["end_rpy_rad"]).as_matrix()[:,:,2]
    # Reconstruct in the original joint coordinates so that an Euler
    # representation jump around 90 degrees is not a physical displacement.
    tip=np.empty_like(reported)
    for i,rad in enumerate(x['q_rad']):
        d.qpos[:6]=rad
        mj.mj_kinematics(m,d)
        b=d.body('flange_link')
        tip[i]=1000*b.xpos+142.5*b.xmat.reshape(3,3)[:,2]
    discrepancy=np.linalg.norm(reported-tip,axis=1)
    span=np.ptp(tip,axis=0)
    q=np.degrees(x['q_rad'])
    jaw=x['width_m'][:,0]*1000
    z=dict(fk_vs_controller_mm_max=round(float(np.max(discrepancy)),4),fk_vs_controller_mm_median=round(float(np.median(discrepancy)),4),episode=row['id'],family=f,split=row['split'],tip_span_mm=span.round(2).tolist(),
           tip_min_z_mm=round(float(tip[:,2].min()),3),tip_max_z_mm=round(float(tip[:,2].max()),3),
           jaw_min_mm=round(float(jaw.min()),2),jaw_max_mm=round(float(jaw.max()),2),
           lower_deg=q.min(0).round(3).tolist(),upper_deg=q.max(0).round(3).tolist(),
           current_peak_abs_A_sdk=round(float(abs(x['current_A_sdk']).max()),3),
           driver_C_max=int(x['driver_C'].max()),motor_C_max=int(x['motor_C'].max()))
    if f.startswith('circle_'):
        ev=row["events"]
        points=tip[ev['circle_start']:ev['circle_end']+1]-ev['center_mm']
        theta=np.unwrap(np.arctan2(points[:,1],points[:,0]))
        r=np.linalg.norm(points[:,:2],axis=1)
        turns=float((theta[-1]-theta[0])/(2*np.pi))
        z.update(turns=round(turns,4),radius_target_mm=round(ev['radius_mm'],3),
                 radius_measured_median_mm=round(float(np.median(r)),3),
                 abs_radial_error_mm=round(float(np.mean(abs(r-ev['radius_mm']))),3),
                 z_error_abs_mean_mm=round(float(np.mean(abs(points[:,2]))),3))
        z['pattern']=bool(.88 < turns*(1 if f=='circle_ccw' else -1)<1.12 and z['abs_radial_error_mm']<5)
    elif f=='lift':
        ev=row['events']
        a,b=ev['hold_start'],ev['hold_end']
        plateau=tip[a+6:b,2]
        z.update(lift_mm=round(float(np.median(plateau)-tip[0,2]),2),hold_span_mm=round(float(np.ptp(plateau)),3))
        z['pattern']=bool(z['lift_mm']>80 and z['hold_span_mm']<5)
    elif f=='extend':
        z['pattern']=bool(span[0]>70 and tip[-1,0]<tip[:,0].max()-50)
    elif f=='pick_empty':
        z['pattern']=bool(span[1]>45 and np.ptp(jaw)>10 and span[2]>45)
    elif f=='jaw':
        z['pattern']=bool(np.ptp(jaw)>14)
    else:
        j=int(f[-1])-1
        z['pattern']=bool(np.ptp(q[:,j])>=.9*np.ptp(np.degrees(x['goal_rad'][:,j])))
    return z
