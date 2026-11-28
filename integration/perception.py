"""Runs all enabled vision modules on a REAL webcam frame and draws the overlays."""
import time
from dataclasses import dataclass, field

import cv2
import config
from vision.face_detection import FaceDetector
from vision.color_detection import ColorDetector
from vision.hand_detection import HandDetector
from vision.pose_detection import PoseDetector
from vision.obstacle_detection import ObstacleDetector
from vision.object_detection import ObjectDetector
from vision.motion_detection import MotionDetector
from vision.tracking import CentroidTracker


@dataclass
class PerceptionResult:
    frame_size: tuple
    faces: list = field(default_factory=list)      # list[Track]
    colors: list = field(default_factory=list)     # list[Track]
    hands: list = field(default_factory=list)      # list[dict]
    objects: list = field(default_factory=list)    # list[dict]
    motion: list = field(default_factory=list)     # list[Track]
    motion_level: float = 0.0
    pose: dict = None                              # MediaPipe pose or None
    obstacle: dict = None                          # obstacle analysis or None


def put_text(img, text, org, color=(255, 255, 255), scale=0.5):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class Perception:
    def __init__(self):
        self.face = FaceDetector()
        self.color = ColorDetector()
        self.hand = HandDetector()
        self.pose = PoseDetector()
        self.obstacle = ObstacleDetector()
        self.obj = ObjectDetector()
        self.motion = MotionDetector()
        self.face_tracker = CentroidTracker()
        self.color_tracker = CentroidTracker()
        self.motion_tracker = CentroidTracker(max_distance=150)
        self.features = {k: False for k in config.FEATURES}
        self.notices = {}
        for name, state in config.FEATURES.items():
            self.set_feature(name, state)

    # ---------- feature switches ----------
    def set_feature(self, name, state):
        if name not in self.features:
            return
        self.notices.pop(name, None)
        if state:
            if name == "faces" and not self.face.available:
                self.notices[name], state = self.face.error, False
            elif name == "hands" and not self.hand.available:
                self.notices[name], state = self.hand.error, False
            elif name == "pose" and not self.pose.available:
                self.notices[name], state = self.pose.error, False
            elif name == "obstacles":
                self.obstacle.reset()
            elif name == "objects" and not self.obj.ensure_loaded():
                self.notices[name], state = self.obj.error, False
            elif name == "motion":
                self.motion.reset()
        self.features[name] = state

    def toggle(self, name):
        self.set_feature(name, not self.features.get(name, False))

    # ---------- processing ----------
    def process(self, frame):
        h, w = frame.shape[:2]
        res = PerceptionResult(frame_size=(w, h))
        f = self.features
        res.faces = self.face_tracker.update(self.face.detect(frame) if f["faces"] else [])
        res.colors = self.color_tracker.update(self.color.detect(frame) if f["colors"] else [])
        res.hands = self.hand.detect(frame) if f["hands"] else []
        res.pose = self.pose.detect(frame) if f["pose"] else None
        res.obstacle = self.obstacle.detect(frame) if f["obstacles"] else None
        if f["objects"]:
            res.objects = self.obj.detect(frame)
            if self.obj.model is None:                      # inference failed -> auto-disable
                self.notices["objects"], f["objects"] = self.obj.error, False
        if f["motion"]:
            res.motion = self.motion_tracker.update(self.motion.detect(frame))
            res.motion_level = self.motion.level
        else:
            self.motion_tracker.update([])
        return res

    # ---------- drawing ----------
    def _draw_tracks(self, frame, tracks, color_for, prefix):
        show_info = self.features["tracking"]
        for t in tracks:
            if t.status != "tracking" and not show_info:
                continue
            lost = t.status != "tracking"
            color = (130, 130, 130) if lost else color_for(t)
            x, y, w, h = t.bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.circle(frame, t.center, 4, color, -1)
            name = f"{prefix}{t.label}" if prefix == "" else prefix
            text = f"{name} ({t.center[0]},{t.center[1]})"
            if show_info:
                text = f"{name} #{t.id} ({t.center[0]},{t.center[1]}) {t.direction} [{t.status}]"
            put_text(frame, text, (x, y - 6 if y > 18 else y + h + 14), color, 0.45)

    def draw(self, frame, res):
        f = self.features
        if f["faces"]:
            self._draw_tracks(frame, res.faces, lambda t: (0, 255, 0), "Face")
        if f["colors"]:
            self._draw_tracks(frame, res.colors, lambda t: config.COLOR_BGR[t.label], "")
        if f["hands"]:
            self.hand.draw(frame, res.hands)
        if f["pose"]:
            self.pose.draw(frame, res.pose)
        if f["obstacles"]:
            self.obstacle.draw(frame, res.obstacle)
        if f["objects"]:
            for o in res.objects:
                x, y, w, h = o["bbox"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
                put_text(frame, f'{o["label"]} {o["conf"]:.2f}', (x, y - 6 if y > 18 else y + 14), (255, 0, 255), 0.5)
        if f["motion"]:
            cv2.drawContours(frame, self.motion.last_contours, -1, (0, 200, 255), 1)
            self._draw_tracks(frame, res.motion, lambda t: (0, 200, 255), "Motion")