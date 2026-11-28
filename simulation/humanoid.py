"""Humanoid URDF (generated into models/humanoid.urdf), joint discovery and base-pose control.

Revolute joints: waist_yaw, head_yaw, head_pitch, and per side shoulder_pitch/roll, elbow, hip_pitch/roll, knee.
The pelvis is a fixed-base body that we move kinematically (stand / lean / lie down); limbs are motor-driven.
Robot faces +X, its left is +Y.
"""
import math
import numpy as np
import pybullet as p
import config

_n = 0
STAND_Z = 0.976


def _inertial(mass):
    i = max(0.002, mass * 0.01)
    return (f'<inertial><mass value="{mass}"/><inertia ixx="{i}" ixy="0" ixz="0" '
            f'iyy="{i}" iyz="0" izz="{i}"/></inertial>')


def _link(name, mass, parts):
    """parts: (kind, size, xyz, rgba). kind: box(x,y,z) | cyl(radius,length) | sph(radius)."""
    global _n
    s = f'<link name="{name}">{_inertial(mass)}'
    for kind, size, xyz, rgba in parts:
        if kind == "box":
            geom = f'<box size="{size[0]} {size[1]} {size[2]}"/>'
        elif kind == "cyl":
            geom = f'<cylinder radius="{size[0]}" length="{size[1]}"/>'
        else:
            geom = f'<sphere radius="{size[0]}"/>'
        origin = f'<origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}"/>'
        _n += 1
        s += (f'<visual>{origin}<geometry>{geom}</geometry><material name="m{_n}">'
              f'<color rgba="{rgba}"/></material></visual><collision>{origin}<geometry>{geom}</geometry></collision>')
    return s + "</link>"


def _joint(name, jtype, parent, child, xyz, axis=None, lim=None):
    s = (f'<joint name="{name}" type="{jtype}"><parent link="{parent}"/><child link="{child}"/>'
         f'<origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}"/>')
    if axis:
        s += f'<axis xyz="{axis}"/>'
    if lim:
        s += f'<limit lower="{lim[0]}" upper="{lim[1]}" effort="80" velocity="12"/>'
    return s + "</joint>"


def build_urdf():
    BLUE, GREY, SKIN, DARK, RED = "0.2 0.4 0.8 1", "0.5 0.5 0.55 1", "0.9 0.75 0.6 1", "0.1 0.1 0.1 1", "0.9 0.1 0.1 1"
    x = ['<?xml version="1.0"?><robot name="humanoid">']
    x.append(_link("pelvis", 6, [("box", (0.2, 0.3, 0.15), (0, 0, 0), GREY)]))
    x.append(_link("torso", 8, [("box", (0.2, 0.36, 0.45), (0, 0, 0.225), BLUE)]))
    x.append(_joint("waist_yaw", "revolute", "pelvis", "torso", (0, 0, 0.075), "0 0 1", (-1.0, 1.0)))
    x.append(_link("neck", 0.5, [("cyl", (0.04, 0.08), (0, 0, 0.04), SKIN)]))
    x.append(_joint("head_yaw", "revolute", "torso", "neck", (0, 0, 0.45), "0 0 1", (-1.2, 1.2)))
    x.append(_link("head", 3, [("sph", (0.11,), (0, 0, 0.11), SKIN),
                               ("box", (0.04, 0.04, 0.04), (0.11, 0, 0.10), RED),           # nose = facing direction
                               ("sph", (0.015,), (0.095, 0.04, 0.14), DARK),
                               ("sph", (0.015,), (0.095, -0.04, 0.14), DARK)]))
    x.append(_joint("head_pitch", "revolute", "neck", "head", (0, 0, 0.08), "0 1 0", (-0.6, 0.6)))
    for side, sy, aroll, lroll in (("right", -1, (-3.0, 1.7), (-0.9, 0.5)), ("left", 1, (-1.7, 3.0), (-0.5, 0.9))):
        # arm
        x.append(_link(f"{side}_shoulder", 0.5, [("sph", (0.06,), (0, 0, 0), BLUE)]))
        x.append(_link(f"{side}_upper_arm", 1.2, [("cyl", (0.045, 0.28), (0, 0, -0.14), BLUE)]))
        x.append(_link(f"{side}_forearm", 1.0, [("cyl", (0.04, 0.25), (0, 0, -0.125), SKIN),
                                                ("sph", (0.05,), (0, 0, -0.27), SKIN)]))
        x.append(_joint(f"{side}_shoulder_pitch", "revolute", "torso", f"{side}_shoulder", (0, sy * 0.22, 0.38), "0 1 0", (-3.3, 3.3)))
        x.append(_joint(f"{side}_shoulder_roll", "revolute", f"{side}_shoulder", f"{side}_upper_arm", (0, 0, 0), "1 0 0", aroll))
        x.append(_joint(f"{side}_elbow", "revolute", f"{side}_upper_arm", f"{side}_forearm", (0, 0, -0.28), "0 1 0", (-2.4, 0.0)))
        # leg
        x.append(_link(f"{side}_hip", 0.5, [("sph", (0.06,), (0, 0, 0), GREY)]))
        x.append(_link(f"{side}_thigh", 3, [("cyl", (0.065, 0.43), (0, 0, -0.215), GREY)]))
        x.append(_link(f"{side}_shin", 2.5, [("cyl", (0.05, 0.42), (0, 0, -0.21), GREY),
                                             ("box", (0.22, 0.1, 0.05), (0.04, 0, -0.445), DARK)]))
        x.append(_joint(f"{side}_hip_pitch", "revolute", "pelvis", f"{side}_hip", (0, sy * 0.09, -0.075), "0 1 0", (-2.2, 1.0)))
        x.append(_joint(f"{side}_hip_roll", "revolute", f"{side}_hip", f"{side}_thigh", (0, 0, 0), "1 0 0", lroll))
        x.append(_joint(f"{side}_knee", "revolute", f"{side}_thigh", f"{side}_shin", (0, 0, -0.43), "0 1 0", (0.0, 2.5)))
    x.append("</robot>")
    return "".join(x)


def _slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        th = math.acos(d)
        q = (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


class Humanoid:
    def __init__(self, base_pos=(0, 0, STAND_Z)):
        config.MODELS_DIR.mkdir(exist_ok=True)
        self.urdf_path = config.MODELS_DIR / "humanoid.urdf"
        self.urdf_path.write_text(build_urdf(), encoding="utf-8")
        self.id = p.loadURDF(str(self.urdf_path), list(base_pos), useFixedBase=True)
        self.base_z = base_pos[2]
        self.base_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.joints = {}
        for i in range(p.getNumJoints(self.id)):
            info = p.getJointInfo(self.id, i)
            self.joints[info[1].decode()] = {"index": i, "type": info[2], "lower": info[8], "upper": info[9],
                                             "link": info[12].decode()}
        self.controllable = [n for n, j in self.joints.items() if j["type"] == p.JOINT_REVOLUTE]
        self.head_link = self.joints["head_pitch"]["index"]

    def move_base(self, z, euler=(0, 0, 0), alpha=0.25):
        """Smoothly move the pelvis to height z and orientation euler=(roll, pitch, yaw)."""
        target = np.array(p.getQuaternionFromEuler(list(euler)))
        self.base_quat = _slerp(self.base_quat, target, alpha)
        self.base_z += (z - self.base_z) * alpha
        p.resetBasePositionAndOrientation(self.id, [0, 0, self.base_z], self.base_quat.tolist())

    def print_joints(self):
        names = {p.JOINT_REVOLUTE: "REVOLUTE", p.JOINT_FIXED: "FIXED", p.JOINT_PRISMATIC: "PRISMATIC"}
        print(f"\nHumanoid joints ({len(self.joints)}):")
        for n, j in self.joints.items():
            lim = f"[{j['lower']:.2f}, {j['upper']:.2f}]" if j["type"] == p.JOINT_REVOLUTE else ""
            print(f"  {j['index']:2d}  {n:22s} {names.get(j['type'], j['type']):9s} link={j['link']:16s} {lim}")
        print()