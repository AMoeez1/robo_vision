"""Turns a MediaPipe pose into a humanoid command: posture + joint angles + base pose.

Postures: standing (limbs copied joint by joint), walking / running (animated gait at your measured step
rate), lying (lying-down template facing the same way as your head). No PyBullet import here.

Frame notes: the camera image is mirrored before detection, so by default the robot acts like your
mirror image (you raise the hand on the right of the screen -> the robot arm on the right of the screen
rises, as seen from the robot's front). Set config.POSE_SWAP_SIDES = True for same-side copying.
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import config

NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
IDX = {"left": dict(sh=L_SH, el=L_EL, wr=L_WR, hip=L_HIP, kn=L_KN, an=L_AN),
       "right": dict(sh=R_SH, el=R_EL, wr=R_WR, hip=R_HIP, kn=R_KN, an=R_AN)}

THIGH, SHIN, HIP_Y, HIP_DROP, ANKLE_Z, STAND_Z = 0.43, 0.42, 0.09, 0.075, 0.051, 0.976
JOINTS = ["waist_yaw", "head_yaw", "head_pitch"] + [
    f"{s}_{j}" for s in ("left", "right")
    for j in ("shoulder_pitch", "shoulder_roll", "elbow", "hip_pitch", "hip_roll", "knee")]


@dataclass
class MimicCommand:
    posture: str
    joints: dict
    base_z: float
    base_euler: tuple          # (roll, pitch, yaw) of the pelvis
    steps_per_s: float = 0.0


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _robot(p):
    """MediaPipe world (x right, y down, z away) -> robot frame (x forward, y left, z up)."""
    return np.array([-p[2], p[0], -p[1]], float)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def stance_z(joints, Rb):
    """Pelvis height that keeps the lowest foot on the floor for the given leg pose."""
    lows = []
    for side, sy in (("left", 1), ("right", -1)):
        R = _ry(joints[f"{side}_hip_pitch"]) @ _rx(joints[f"{side}_hip_roll"])
        leg = R @ np.array([0, 0, -THIGH]) + R @ (_ry(joints[f"{side}_knee"]) @ np.array([0, 0, -SHIN]))
        lows.append((Rb @ (np.array([0, sy * HIP_Y, -HIP_DROP]) + leg))[2])
    return _clamp(ANKLE_Z - min(lows), 0.3, 1.05)


class PoseMimic:
    def __init__(self):
        self.reset()

    def reset(self):
        self.posture = "standing"
        self.note = ""
        self.steps_per_s = 0.0
        self.smooth = {}
        self.sig = deque()
        self.phase = 0.0
        self._last_t = None
        self._cand, self._cand_n = None, 0
        self.lean = [0.0, 0.0]          # base roll, pitch

    # ---------- gait detection ----------
    def _gait_class(self):
        if len(self.sig) < 8 or self.sig[-1][0] - self.sig[0][0] < 0.7 * config.STEP_WINDOW_S:
            return "standing"
        vals = [v for _, v in self.sig]
        amp = max(vals) - min(vals)
        mean, thr = sum(vals) / len(vals), 0.25 * amp
        state, cross = 0, 0
        for v in vals:
            d = v - mean
            if d > thr:
                cross += state == -1
                state = 1
            elif d < -thr:
                cross += state == 1
                state = -1
        self.steps_per_s = cross / max(self.sig[-1][0] - self.sig[0][0], 1e-3)
        if amp >= config.STEP_MIN_AMPLITUDE:
            if self.steps_per_s >= config.RUN_MIN_RATE:
                return "running"
            if self.steps_per_s >= config.WALK_MIN_RATE:
                return "walking"
        return "standing"

    def _debounce(self, cand):
        if cand == self.posture:
            self._cand, self._cand_n = None, 0
            return
        self._cand_n = self._cand_n + 1 if cand == self._cand else 1
        self._cand = cand
        if self._cand_n >= config.POSTURE_HOLD_FRAMES:
            self.posture, self._cand, self._cand_n = cand, None, 0

    # ---------- main ----------
    def update(self, pose, size, now):
        if pose is None:
            self.note = "No body found. Step back so your whole body is in view."
            return None
        w, h = size
        img, wl = pose["img"], pose["world"]

        def vis(*ids):
            return all(img[i][2] >= config.POSE_MIN_VIS for i in ids)

        if not vis(L_SH, R_SH, L_HIP, R_HIP):
            self.note = "Shoulders and hips must be visible."
            return None
        pt = lambda i: np.array([img[i][0] * w, img[i][1] * h])
        v = (pt(L_SH) + pt(R_SH)) / 2 - (pt(L_HIP) + pt(R_HIP)) / 2
        torso = float(np.linalg.norm(v)) + 1e-6
        angle = math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6))
        head_left = v[0] < 0
        dt = 1 / 30 if self._last_t is None else min(now - self._last_t, 0.2)
        self._last_t = now

        # leg motion signal (ankles preferred, knees as fallback)
        legs = (L_AN, R_AN) if vis(L_AN, R_AN) else ((L_KN, R_KN) if vis(L_KN, R_KN) else None)
        if legs and angle < config.STANDING_ANGLE_DEG:
            self.sig.append((now, (pt(legs[0])[1] - pt(legs[1])[1]) / torso))
            while self.sig and now - self.sig[0][0] > config.STEP_WINDOW_S:
                self.sig.popleft()
        else:
            self.sig.clear()
            self.steps_per_s = 0.0

        if angle >= config.LYING_ANGLE_DEG:
            cand = "lying"
        elif angle <= config.STANDING_ANGLE_DEG:
            cand = self._gait_class()
        else:
            cand = self.posture
        self._debounce(cand)
        self.note = "" if legs else "Legs not visible: step back for walk/run detection."

        swap = config.POSE_SWAP_SIDES
        if self.posture == "lying":
            joints = {n: 0.0 for n in JOINTS}
            yaw = (math.pi / 2) if (head_left != swap) else (-math.pi / 2)
            self.smooth.update(joints)
            return MimicCommand("lying", joints, 0.13, (0.0, -math.pi / 2, yaw))

        if self.posture in ("walking", "running"):
            return self._gait(self.posture == "running", dt)

        # ---------- standing: copy the limbs ----------
        sh_mid = (np.array(wl[L_SH][:3]) + np.array(wl[R_SH][:3])) / 2
        hip_mid = (np.array(wl[L_HIP][:3]) + np.array(wl[R_HIP][:3])) / 2
        t = _unit(_robot(sh_mid - hip_mid))
        tr = _clamp(math.asin(_clamp(-t[1], -1, 1)), -0.5, 0.5)
        tp = _clamp(math.atan2(t[0], t[2]), -0.6, 0.6)
        self.lean[0] += (tr - self.lean[0]) * 0.25
        self.lean[1] += (tp - self.lean[1]) * 0.25
        Rb = _ry(self.lean[1]) @ _rx(self.lean[0])
        RbT = Rb.T

        joints = {n: 0.0 for n in JOINTS}
        for side in ("left", "right"):
            m = IDX[side if not swap else ("right" if side == "left" else "left")]
            if vis(m["sh"], m["el"]):
                u = _unit(_robot(wl[m["el"]]) - _robot(wl[m["sh"]]))
                th, ph = self._angles(f"{side}_shoulder_pitch", RbT @ u)
                joints[f"{side}_shoulder_pitch"], joints[f"{side}_shoulder_roll"] = th, ph
                if vis(m["wr"]):
                    f = _unit(_robot(wl[m["wr"]]) - _robot(wl[m["el"]]))
                    joints[f"{side}_elbow"] = -math.acos(_clamp(float(u @ f), -1, 1))
            if vis(m["hip"], m["kn"]):
                u = _unit(_robot(wl[m["kn"]]) - _robot(wl[m["hip"]]))
                th, ph = self._angles(f"{side}_hip_pitch", RbT @ u)
                joints[f"{side}_hip_pitch"], joints[f"{side}_hip_roll"] = th, ph
                if vis(m["an"]):
                    f = _unit(_robot(wl[m["an"]]) - _robot(wl[m["kn"]]))
                    joints[f"{side}_knee"] = math.acos(_clamp(float(u @ f), -1, 1))
        if config.POSE_HEAD_FOLLOW and vis(NOSE, L_EAR, R_EAR):
            mid = (_robot(wl[L_EAR]) + _robot(wl[R_EAR])) / 2
            vh = RbT @ (_robot(wl[NOSE]) - mid)
            joints["head_yaw"] = _clamp(math.atan2(vh[1], vh[0]), -1.2, 1.2)
            joints["head_pitch"] = _clamp(math.atan2(-vh[2], math.hypot(vh[0], vh[1])) - 0.2, -0.6, 0.6)

        a = config.POSE_SMOOTH
        for n, val in joints.items():
            prev = self.smooth.get(n, val)
            self.smooth[n] = joints[n] = prev + (val - prev) * a
        return MimicCommand("standing", joints, stance_z(joints, Rb), (self.lean[0], self.lean[1], 0.0))

    @staticmethod
    def _decomp(d, prev):
        """Direction (robot frame, unit) -> (pitch about y, roll about x) for a pitch-then-roll joint pair."""
        phi = math.asin(_clamp(float(d[1]), -1, 1))
        if math.cos(phi) < 0.25 and prev is not None:
            return prev, phi                                 # near the sideways singularity: hold pitch
        th = math.atan2(-d[0], -d[2])
        if prev is not None:                                 # unwrap so the arm never spins the long way
            th = prev + (th - prev + math.pi) % (2 * math.pi) - math.pi
        return th, phi

    def _angles(self, pitch_name, d):
        return self._decomp(d, self.smooth.get(pitch_name))

    # ---------- walking / running animation ----------
    def _gait(self, run, dt):
        rate = self.steps_per_s
        freq = _clamp(rate / 2, 0.9, 2.4) if run else _clamp(rate / 2, 0.6, 1.3)
        self.phase += 2 * math.pi * freq * dt
        hipA, kneeK, armA, elbow, lean = (0.9, 1.5, 0.9, 1.5, 0.18) if run else (0.45, 0.8, 0.4, 0.5, 0.03)
        j = {n: 0.0 for n in JOINTS}
        for side, ph, sgn in (("left", self.phase, 1), ("right", self.phase + math.pi, -1)):
            j[f"{side}_hip_pitch"] = -hipA * math.sin(ph)
            j[f"{side}_knee"] = 0.1 + kneeK * max(0.0, math.cos(ph))
            j[f"{side}_shoulder_pitch"] = sgn * armA * math.sin(self.phase)
            j[f"{side}_shoulder_roll"] = sgn * 0.08
            j[f"{side}_elbow"] = -elbow
        Rb = _ry(lean)
        self.smooth.update(j)
        return MimicCommand("running" if run else "walking", j, stance_z(j, Rb), (0.0, lean, 0.0), rate)