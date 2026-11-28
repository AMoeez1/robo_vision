"""Smooth joint control and simple gesture animations for the humanoid."""
import math
import time
import pybullet as p
import config


class JointController:
    def __init__(self, humanoid, max_speed=4.0):
        self.h = humanoid
        self.max_speed = max_speed
        self.cur = {n: 0.0 for n in humanoid.controllable}
        self.tgt = dict(self.cur)
        self.action = None          # (name, start_time, duration)
        self.last_look = 0.0

    # ---------- low level ----------
    def set_target(self, name, angle):
        j = self.h.joints.get(name)
        if j is None or name not in self.tgt:
            return
        self.tgt[name] = max(j["lower"], min(j["upper"], angle))

    def _reset_pose(self):
        for n in self.tgt:
            self.tgt[n] = 0.0

    # ---------- commands ----------
    def look_at(self, yaw, pitch):
        if self.action:
            return
        self.set_target("head_yaw", yaw)
        self.set_target("head_pitch", pitch)
        self.last_look = time.time()

    def turn_body(self, yaw):
        if self.action:
            return
        self.set_target("waist_yaw", yaw)
        self.last_look = time.time()

    def _start(self, name, duration):
        self._reset_pose()
        self.action = (name, time.time(), duration)

    def greet(self):
        self._start("greet", 3.0)

    def stop(self):
        self._start("stop", 2.0)

    def nod(self):
        self._start("nod", 1.4)

    def _animate(self, now):
        name, start, dur = self.action
        t = now - start
        if t >= dur:
            self.action = None
            self._reset_pose()
            self.last_look = now
            return
        if name == "greet":                      # raise right arm and wave
            self.set_target("right_shoulder_roll", -2.3)
            self.set_target("right_elbow", -0.8 + 0.5 * math.sin(2 * math.pi * 1.5 * t))
        elif name == "stop":                     # both arms forward like a stop sign
            for side in ("right", "left"):
                self.set_target(f"{side}_shoulder_pitch", -1.5)
        elif name == "nod":
            self.set_target("head_pitch", 0.3 * math.sin(2 * math.pi * 2.0 * t))

    # ---------- per-frame update ----------
    def update(self, dt):
        now = time.time()
        if self.action:
            self._animate(now)
        elif now - self.last_look > config.ROBOT_IDLE_RETURN_S:
            for n in ("head_yaw", "head_pitch", "waist_yaw"):
                self.tgt[n] = 0.0
        step = self.max_speed * max(dt, 1e-3)
        for name, target in self.tgt.items():
            c = self.cur[name]
            c += max(-step, min(step, target - c))
            self.cur[name] = c
            p.setJointMotorControl2(self.h.id, self.h.joints[name]["index"], p.POSITION_CONTROL,
                                    targetPosition=c, force=40, positionGain=0.2, velocityGain=1.0)