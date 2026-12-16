"""Generate a passive, nominal PiPER H MJCF and verify poses and gravity offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from piper_offline import require

ARM = [f"joint{i}" for i in range(1, 7)]
FINGERS = ["gripper_joint1", "gripper_joint2"]
SHA = "1a86430ca8e9c8ba9c0a01a1a704a227b0a1d2b23fea8399180c22e628f6cfd1"


def vec(s):
    return np.fromstring(s, sep=" ")


def rot(o):
    return Rotation.from_euler("xyz", vec(o.get("rpy")))


def generate(urdf):
    require(hashlib.sha256(urdf.read_bytes()).hexdigest() == SHA, "review different H URDF")
    robot = ET.parse(urdf).getroot()
    require(robot.get("name") == "piper_h", "wrong model")
    links = {e.get("name"): e.find("inertial") for e in robot.findall("link")}
    model = ET.Element("mujoco", model="piper_h_nominal_no_contact")
    ET.SubElement(model, "compiler", angle="radian", inertiafromgeom="false")
    ET.SubElement(model, "option", gravity="0 0 -9.81")
    bodies = {"world": ET.SubElement(model,"worldbody")}
    chain = []
    for j in robot.findall("joint"):
        typ,name = j.get("type"),j.get("name")
        parent,child = [j.find(k).get("link") for k in ("parent","child")]
        if name == "gripper":
            require(links[child] is None and child == "gripper_link", "virtual jaw")
            continue
        origin = j.find("origin")
        q = np.roll(rot(origin).as_quat(),1)
        body = ET.SubElement(bodies[parent],"body",name=child,pos=origin.get("xyz"),
                             quat=" ".join(map(str,q)))
        bodies[child] = body
        inertial = links[child]
        o = inertial.find("origin")
        require(np.allclose(vec(o.get("rpy")),0), "inertial rotation")
        tensor = inertial.find("inertia")
        inertia = " ".join(tensor.get(s) for s in ("ixx","iyy","izz","ixy","ixz","iyz"))
        mass = inertial.find("mass").get("value")
        ET.SubElement(body,"inertial",mass=mass,pos=o.get("xyz"),fullinertia=inertia)
        axis = None
        if typ != "fixed":
            require(name in ARM+FINGERS, "unknown moving joint")
            axis = j.find("axis").get("xyz")
            limit = j.find("limit")
            if name in FINGERS:
                mimic = j.find("mimic")
                require(mimic.get("joint") == "gripper" and float(mimic.get("offset")) == 0
                        and float(mimic.get("multiplier")) == (0.5,-0.5)[FINGERS.index(name)], "jaw relation")
            ET.SubElement(body,"joint",name=name,type={"revolute":"hinge","prismatic":"slide"}[typ],
                          axis=axis,limited="true",range=limit.get("lower")+" "+limit.get("upper"))
        chain.append((parent,child,name,typ,vec(origin.get("xyz")),rot(origin).as_matrix(),
                      vec(axis) if axis else None,vec(o.get("xyz")),float(mass)))
    # Eliminate the massless width coordinate. Two physical slides have opposite q.
    eq = ET.SubElement(model,"equality")
    ET.SubElement(eq,"joint",joint1=FINGERS[1],joint2=FINGERS[0],polycoef="0 -1 0 0 0")
    ET.indent(model)
    return ET.tostring(model,encoding="unicode"),chain


def independent(chain, q):
    coords = dict(zip(ARM+FINGERS,q))
    T = {"world": (np.zeros(3),np.eye(3))}
    potential = 0.
    for parent,child,name,typ,d,r,axis,com,mass in chain:
        p,C = T[parent]
        pos, R = p+C@d,C@r
        if typ == "revolute":
            R = R @ Rotation.from_rotvec(coords[name]*axis).as_matrix()
        if typ == "prismatic":
            pos += R @ (axis*coords[name])
        T[child] = pos,R
        potential += 9.81*mass*(pos+R@com)[2]
    return T,potential


def audit(urdf, sessions, dest):
    xml,chain = generate(urdf)
    m = mj.MjModel.from_xml_string(xml)
    require(m.nq == 8 and m.nu == 0 and m.ngeom == 0 and m.neq == 1, "model structure")
    require([m.joint(i).name for i in range(8)] == ARM+FINGERS, "joint order")
    d = mj.MjData(m)
    rng = np.random.default_rng(20261216)
    poses = []
    for path in sessions:
        with np.load(path,allow_pickle=False) as z:
            live = np.column_stack((z["q_rad"],z["grip_width_m"],z["end_m"],z["rpy_rad"]))
            require(np.max(np.ptp(live,axis=0))<1e-10,"static segment only")
            poses.append(live[0])
    require(len(poses) and np.allclose(poses,poses[0]), "poses differ")
    current = poses[0]
    qq = np.r_[current[:6],current[6]/2,-current[6]/2]
    require(np.all((m.jnt_range[:,0]<=qq)&(qq<=m.jnt_range[:,1])), "outside URDF")
    configs = [qq]
    for _ in range(32):
        # Independent numerical checks in joint space, never an executable path.
        pos = rng.uniform(m.jnt_range[:6,0],m.jnt_range[:6,1])
        finger = rng.uniform(0,.05)
        configs.append(np.r_[pos,finger,-finger])
    errors = []
    for i,q in enumerate(configs):
        d.qpos[:] = q
        d.qvel[:] = 0
        mj.mj_forward(m,d)
        frames,_ = independent(chain,q)
        pos_err = max(np.linalg.norm(d.body(k).xpos-v[0]) for k,v in frames.items() if k!="world")
        rot_err = max(np.max(np.abs(d.body(k).xmat.reshape(3,3)-v[1])) for k,v in frames.items() if k!="world")
        h = 1e-6
        gravity = [(independent(chain,q+step)[1]-independent(chain,q-step)[1])/(2*h)
                   for step in h*np.eye(8)[:6]]
        grav_err = np.max(np.abs(gravity-d.qfrc_bias[:6]))
        require(np.isfinite(d.qacc).all(), "non-finite nominal dynamics")
        errors.append([pos_err,rot_err,grav_err])
        if i==0:
            f = d.body("flange_link")
            p_error = float(np.linalg.norm(f.xpos-current[7:10])*1000)
            R = Rotation.from_matrix(f.xmat.reshape(3,3))
            r_error = float(np.rad2deg((R.inv()*Rotation.from_euler("xyz",current[10:])).magnitude()))
            live = dict(flange_mm=(f.xpos*1000).round(6).tolist(),
                        feedback_mm=(current[7:10]*1000).round(6).tolist(),
                        difference_mm=p_error, difference_deg=r_error,
                        model_gravity_Nm=d.qfrc_bias[:6].round(7).tolist())
    mx = np.max(errors,axis=0)
    require(np.all(mx < [1e-10,1e-10,1e-6]), "independent model check")
    result = dict(urdf_sha256=SHA,mujoco=mj.__version__,configurations=len(errors),
                  modeled_mass_kg=float(m.body_mass.sum()),max_link_error_m=float(mx[0]),
                  max_rotation_element_error=float(mx[1]),max_gravity_error_Nm=float(mx[2]),
                  static_pose=live,verified_contact_geometry=False,verified_mounted_inertia=False,
                  calibrated_gripper_or_tcp=False,verified_physical_torque=False,
                  validated_for_control=False,collision_shapes=0,actuators=0)
    dest.mkdir(parents=True,exist_ok=False,mode=0o700)
    (dest/"piper_h_nominal.xml").write_text(xml+"\n")
    (dest/"physics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sessions",nargs="+",type=Path,help="static feedback.npz inputs")
    p.add_argument("--urdf",type=Path,default=Path.home()/"research/OSCBF-research/models/piper_h_with_gripper.urdf")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    print(json.dumps(audit(args.urdf,args.sessions,args.out),indent=2))
