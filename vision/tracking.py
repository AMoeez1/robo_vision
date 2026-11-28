"""Simple centroid tracker with ids, movement direction and status."""
import math
from collections import deque
from dataclasses import dataclass, field

import config


@dataclass
class Track:
    id: int
    label: str
    bbox: tuple
    center: tuple
    status: str = "tracking"     # "tracking" | "lost" (coasting, not currently seen)
    direction: str = "still"
    missed: int = 0
    age: int = 1
    extra: dict = field(default_factory=dict)
    history: deque = field(default_factory=lambda: deque(maxlen=8))


def bbox_center(b):
    x, y, w, h = b
    return (x + w // 2, y + h // 2)


class CentroidTracker:
    """Detections are dicts: {"label": str, "bbox": (x, y, w, h), "extra": {...}}."""

    def __init__(self, max_distance=None, max_missed=None, move_threshold=None):
        self.max_distance = max_distance or config.TRACK_MAX_DISTANCE
        self.max_missed = max_missed or config.TRACK_MAX_MISSED
        self.move_threshold = move_threshold or config.TRACK_MOVE_THRESHOLD
        self.tracks = {}
        self._next_id = 1

    def _direction(self, track):
        if len(track.history) < 4:
            return "still"
        (x0, y0), (x1, y1) = track.history[0], track.history[-1]
        dx, dy, t = x1 - x0, y1 - y0, self.move_threshold
        parts = []
        if dy < -t: parts.append("up")
        if dy > t: parts.append("down")
        if dx < -t: parts.append("left")
        if dx > t: parts.append("right")
        return "-".join(parts) if parts else "still"

    def update(self, detections):
        # 1) match existing tracks to detections (greedy, nearest first, same label only)
        pairs = []
        for tid, tr in self.tracks.items():
            for di, d in enumerate(detections):
                if d["label"] != tr.label:
                    continue
                dist = math.dist(tr.center, bbox_center(d["bbox"]))
                if dist <= self.max_distance:
                    pairs.append((dist, tid, di))
        pairs.sort()
        matched_t, matched_d = set(), set()
        for _, tid, di in pairs:
            if tid in matched_t or di in matched_d:
                continue
            matched_t.add(tid)
            matched_d.add(di)
            tr, d = self.tracks[tid], detections[di]
            tr.bbox = tuple(d["bbox"])
            tr.center = bbox_center(tr.bbox)
            tr.extra = d.get("extra", {})
            tr.status, tr.missed = "tracking", 0
            tr.age += 1
            tr.history.append(tr.center)
            tr.direction = self._direction(tr)

        # 2) age out tracks that were not matched
        for tid in list(self.tracks):
            if tid in matched_t:
                continue
            tr = self.tracks[tid]
            tr.missed += 1
            tr.status = "lost"
            tr.direction = "still"
            if tr.missed > self.max_missed:
                del self.tracks[tid]

        # 3) create tracks for new detections
        for di, d in enumerate(detections):
            if di in matched_d:
                continue
            bbox = tuple(d["bbox"])
            tr = Track(self._next_id, d["label"], bbox, bbox_center(bbox), extra=d.get("extra", {}))
            tr.history.append(tr.center)
            self.tracks[tr.id] = tr
            self._next_id += 1

        return list(self.tracks.values())