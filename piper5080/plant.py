"""PiPER H model adaptation: URDF geometry and inertials, OMX simulation settings."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

from recordings import ROOT,UP,HERE,require,sha,dump
from piper_physics import generate,independent,ARM,FINGERS

def make(visual=False,*,audit_original=False):
    urdf=ROOT.parent/'private/piper_h_with_gripper.urdf'
    original=ET.parse(urdf)
    text,chain=generate(urdf)
    xml=ET.fromstring(text)
    xml.set('model','piper_h_air_7')
    author=ET.parse(UP/'robot/open_manipulator_x.xml')
    defaults=author.find('default/joint')
    for joint in xml.findall('.//worldbody//joint'):
        joint.set("armature",defaults.get("armature"))
        joint.set("damping",defaults.get("damping"))
        # Simulator-only padding at the PiPER H rest-pose boundaries.
        # Never modifies the source URDF, measured pose, controller, or device.
        if not audit_original and joint.get("name") in ARM[1:3]:
            span=list(map(float,joint.get('range').split()))
            side=0 if joint.get("name")==ARM[1] else 1
            require(span[side]==0,'unexpected rest limit')
            span[side]=-.051 if side==0 else .051
            joint.set('range',' '.join(map(str,span)))
    opt=xml.find('option')
    opt.set('integrator',author.find("option").get('integrator'))
    opt.set('timestep','0.00425')
    opt.set('solver','Newton')
    opt.set('iterations','1')
    opt.set('ls_iterations','0')
    opt.set('tolerance','0')
    opt.set('ls_tolerance','0')
    ET.SubElement(opt,'flag',contact='disable')
    control=ET.SubElement(xml,'actuator')
    for n in ARM+[FINGERS[0]]:
        ET.SubElement(control,'motor',name='drive_'+n,joint=n,ctrlrange='-10 10' if n in ARM else '-2 2')
    ET.SubElement(xml.find(".//body[@name='flange_link']"),'site',name='nominal_tip',
                  pos='0 0 .1425',size='.002',rgba='0 0 0 0')
    if visual:
        setup_scene(xml, original)
    m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))
    require((m.nq,m.nv,m.nu,m.neq)==(8,8,7,1),'plant shape')
    require([m.joint(i).name for i in range(m.nq)]==ARM+FINGERS,'joint order')
    require(abs(m.opt.timestep-.017/4)<1e-12 and (m.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_CONTACT)),'MJX options')
    return m

def pack(y):
    a=np.asarray(y)
    return np.concatenate((a,-a[...,6:7]),axis=-1)

def step(m,d,tau):
    d.ctrl[:]=np.clip(tau,[-5]*6+[-1.5],[5]*6+[1.5])
    for _ in range(4):mj.mj_step(m,d)
    d.qpos[6]=np.clip(d.qpos[6],0,.05)
    d.qpos[7]=np.clip(d.qpos[7],-.05,0)
    d.qvel[:]=np.clip(d.qvel,-10,10)
    require(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),'MuJoCo divergence')
    return d.qpos[:7].copy()

def setup_scene(xml,src):
    assets=ET.SubElement(xml,'asset')
    vis=ET.SubElement(xml,'visual')
    ET.SubElement(vis,'global',offwidth='960',offheight='780')
    ET.SubElement(vis,'headlight',ambient='.46 .46 .49',diffuse='.52 .51 .5',specular='.1 .1 .1')
    ET.SubElement(vis,'quality',shadowsize='2048',offsamples='4')
    world=xml.find("worldbody")
    ET.SubElement(world,'light',pos='.2 -.4 1.4',dir='-.1 .3 -1',directional='true',diffuse='.56 .57 .59')
    ET.SubElement(world,'geom',type='plane',size='2 2 .01',pos='0 0 -.003',rgba='.62 .69 .74 1',contype='0',conaffinity='0')
    for j in range(-10,12):
        for k in (0,1):
            pos=['0','0','-.0026'];pos[k]=str(j/10)
            sizes=['1.5','1.5','.0002'];sizes[k]='.00038'
            ET.SubElement(world,'geom',type='box',size=' '.join(sizes),pos=' '.join(pos),rgba='.42 .52 .59 1',contype='0',conaffinity='0')
    for link in src.findall('link'):
        mesh=link.find('collision/geometry/mesh')
        if mesh is None:continue
        name=link.get('name')
        f=ROOT.parent/'private/meshes'/Path(mesh.get('filename')).name
        require(f.is_file(),'visual mesh')
        ET.SubElement(assets,'mesh',name=name,file=str(f))
        body=xml.find(f".//body[@name='{name}']")
        shade='.16 .22 .27 1' if name in ('base_link','link1','link4','link6','gripper_base') else '.77 .83 .86 1'
        if name.startswith('gripper_link'):shade='.10 .17 .20 1'
        origin=link.find('collision/origin')
        require(origin.get('rpy')=='0 0 0','mesh orientation')
        ET.SubElement(body,'geom',name=name,type='mesh',mesh=name,pos=origin.get('xyz'),rgba=shade,contype='0',conaffinity='0')
    # Calibration model is a nominal bare arm. The wrist-camera housing and cable are not simulated.

if __name__=='__main__':
    m=make()
    q=pack([0]*6+[.01])
    d=mj.MjData(m); d.qpos[:]=q; mj.mj_forward(m,d)
    print('mass',m.body_mass.sum(),'armature',m.dof_armature,'damping',m.dof_damping,'bias',d.qfrc_bias)
    print('h0',d.site('nominal_tip').xpos)
    print('visual',make(True).ngeom)
    print('step',step(m,d,np.zeros(7)))
