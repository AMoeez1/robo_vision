"""Turns perception results into robot events, and (separately) maps events to robot actions.

This file does not import PyBullet: event generation is independent of joint movement.
"""
import time
from dataclasses import dataclass, field

import config

FACE_DETECTED = "FACE_DETECTED"      # continuous: data = nx, ny (-1..1 from image centre)
FACE_LOST = "FACE_LOST"
RED_OBJECT = "RED_OBJECT"            # continuous: data = nx, ny
OPEN_PALM = "OPEN_PALM"              # one-shot
CLOSED_FIST = "CLOSED_FIST"          # one-shot
THUMBS_UP = "THUMBS_UP"              # one-shot

CONTINUOUS = {FACE_DETECTED, RED_OBJECT}


@dataclass
class RobotEvent:
    type: str
    data: dict = field(default_factory=dict)
    time: float = 0.0


class EventGenerator:
    GESTURES = (("Open Palm", OPEN_PALM), ("Closed Fist", CLOSED_FIST), ("Thumbs Up", THUMBS_UP))

    def __init__(self):
        self._count, self._fired, self._last = {}, {}, {}
        self._face_present = False

    def _stable_once(self, key, present, now):
        """True once when `present` held for N frames (debounce), then re-arms after release + cooldown."""
        if not present:
            self._count[key], self._fired[key] = 0, False
            return False
        self._count[key] = self._count.get(key, 0) + 1
        if (self._count[key] >= config.EVENT_STABLE_FRAMES and not self._fired.get(key)
                and now - self._last.get(key, 0.0) >= config.EVENT_COOLDOWN_S):
            self._fired[key], self._last[key] = True, now
            return True
        return False

    @staticmethod
    def _norm(track, size):
        w, h = size
        return {"nx": (track.center[0] - w / 2) / (w / 2), "ny": (track.center[1] - h / 2) / (h / 2), "id": track.id}

    def generate(self, result):
        now, events = time.time(), []
        faces = [t for t in result.faces if t.status == "tracking"]
        if faces:
            biggest = max(faces, key=lambda t: t.bbox[2] * t.bbox[3])
            events.append(RobotEvent(FACE_DETECTED, self._norm(biggest, result.frame_size), now))
            self._face_present = True
        elif self._face_present:
            events.append(RobotEvent(FACE_LOST, {}, now))
            self._face_present = False

        reds = [t for t in result.colors if t.label == "Red" and t.status == "tracking"]
        if reds:
            biggest = max(reds, key=lambda t: t.bbox[2] * t.bbox[3])
            events.append(RobotEvent(RED_OBJECT, self._norm(biggest, result.frame_size), now))

        seen = {h["gesture"] for h in result.hands}
        for gesture, etype in self.GESTURES:
            if self._stable_once(gesture, gesture in seen, now):
                events.append(RobotEvent(etype, {}, now))
        return events


class RobotEventHandler:
    """Maps events to controller actions. `controller` is simulation.joint_controller.JointController."""

    def __init__(self, controller):
        self.controller = controller

    def handle(self, ev):
        c = self.controller
        if ev.type == FACE_DETECTED:
            c.look_at(config.HEAD_YAW_SIGN * ev.data["nx"] * config.HEAD_YAW_RANGE,
                      config.HEAD_PITCH_SIGN * ev.data["ny"] * config.HEAD_PITCH_RANGE)
        elif ev.type == RED_OBJECT:
            c.turn_body(config.BODY_YAW_SIGN * ev.data["nx"] * config.BODY_YAW_RANGE)
        elif ev.type == OPEN_PALM:
            c.greet()
        elif ev.type == CLOSED_FIST:
            c.stop()
        elif ev.type == THUMBS_UP:
            c.nod()