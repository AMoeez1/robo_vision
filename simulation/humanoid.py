"""Humanoid URDF (generated into models/humanoid.urdf) and joint discovery.

The robot has a fixed pelvis (gravity is on, the robot stands in place) and revolute joints for
waist yaw, head yaw/pitch, and both arms (shoulder pitch/roll, elbow). Legs are rigid.
Robot faces +X, its left is +Y.
"""
import pybullet as p
import config

_n = 0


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
        s += f'<limit lower="{lim[0]}" upper="{lim[1]}" effort="50" velocity="6"/>'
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
    for side, sy, roll in (("right", -1, (-3.0, 0.5)), ("left", 1, (-0.5, 3.0))):
        x.append(_link(f"{side}_shoulder", 0.5, [("sph", (0.06,), (0, 0, 0), BLUE)]))
        x.append(_link(f"{side}_upper_arm", 1.2, [("cyl", (0.045, 0.28), (0, 0, -0.14), BLUE)]))
        x.append(_link(f"{side}_forearm", 1.0, [("cyl", (0.04, 0.25), (0, 0, -0.125), SKIN),
                                                ("sph", (0.05,), (0, 0, -0.27), SKIN)]))
        x.append(_joint(f"{side}_shoulder_pitch", "revolute", "torso", f"{side}_shoulder", (0, sy * 0.22, 0.38), "0 1 0", (-3.14, 1.0)))
        x.append(_joint(f"{side}_shoulder_roll", "revolute", f"{side}_shoulder", f"{side}_upper_arm", (0, 0, 0), "1 0 0", roll))
        x.append(_joint(f"{side}_elbow", "revolute", f"{side}_upper_arm", f"{side}_forearm", (0, 0, -0.28), "0 1 0", (-2.4, 0.0)))
        x.append(_link(f"{side}_leg", 3, [("cyl", (0.06, 0.85), (0, 0, -0.425), GREY),
                                          ("box", (0.22, 0.1, 0.05), (0.04, 0, -0.875), DARK)]))
        x.append(_joint(f"{side}_hip", "fixed", "pelvis", f"{side}_leg", (0, sy * 0.09, -0.075)))
    x.append("</robot>")
    return "".join(x)


class Humanoid:
    def __init__(self, base_pos=(0, 0, 0.976)):
        config.MODELS_DIR.mkdir(exist_ok=True)
        self.urdf_path = config.MODELS_DIR / "humanoid.urdf"
        self.urdf_path.write_text(build_urdf(), encoding="utf-8")
        self.id = p.loadURDF(str(self.urdf_path), list(base_pos), useFixedBase=True)
        self.joints = {}
        for i in range(p.getNumJoints(self.id)):
            info = p.getJointInfo(self.id, i)
            self.joints[info[1].decode()] = {"index": i, "type": info[2], "lower": info[8], "upper": info[9],
                                             "link": info[12].decode()}
        self.controllable = [n for n, j in self.joints.items() if j["type"] == p.JOINT_REVOLUTE]
        self.head_link = self.joints["head_pitch"]["index"]

    def print_joints(self):
        names = {p.JOINT_REVOLUTE: "REVOLUTE", p.JOINT_FIXED: "FIXED", p.JOINT_PRISMATIC: "PRISMATIC"}
        print(f"\nHumanoid joints ({len(self.joints)}):")
        for n, j in self.joints.items():
            lim = f"[{j['lower']:.2f}, {j['upper']:.2f}]" if j["type"] == p.JOINT_REVOLUTE else ""
            print(f"  {j['index']:2d}  {n:22s} {names.get(j['type'], j['type']):9s} link={j['link']:16s} {lim}")
        print()