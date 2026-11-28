"""Path obstacle warning from ONE normal camera (no depth sensor).

Method: learn the floor colour from the area just in front of the camera, then mark grid cells in the
lower part of the image that differ from the floor. Distance is a rough estimate from image row using a
flat-floor model (camera height / tilt / field of view in config.py).

Limits: patterned or shiny floors, glass, thin objects, steps and holes are NOT reliably detected.
This is an assistive demo, not a safety device.
"""
import math
import cv2
import numpy as np
import config

ROWS, COLS = 4, 3
LANES = ("left", "center", "right")


class ObstacleDetector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.floor_mean = None
        self.floor_std = None
        self._request = True            # calibrate on the next frame

    def request_calibration(self):
        """Call while the floor ahead is clear. Done on the next (clean) frame."""
        self._request = True

    @staticmethod
    def _lab(img):
        return cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    def _floor_patch(self, lab):
        H, W = lab.shape[:2]
        return lab[int(H * 0.78):, int(W * 0.35):int(W * 0.65)].reshape(-1, 3)

    def _row_distance(self, r, h, w):
        top = config.OBSTACLE_ROI_TOP
        y = (top + (r + 0.5) * (1 - top) / ROWS) * h
        f = (w / 2) / math.tan(math.radians(config.OBSTACLE_HFOV_DEG / 2))
        ang = math.radians(config.OBSTACLE_CAMERA_TILT_DEG) + math.atan((y - h / 2) / f)
        return config.OBSTACLE_CAMERA_HEIGHT_M / math.tan(ang) if ang > 0.05 else float("inf")

    def detect(self, frame):
        h, w = frame.shape[:2]
        s = 320.0 / w
        small = cv2.resize(frame, None, fx=s, fy=s)
        H, W = small.shape[:2]
        roi = small[int(H * config.OBSTACLE_ROI_TOP):]
        lab = self._lab(roi)
        if self._request or self.floor_mean is None:
            patch = self._floor_patch(lab)
            self.floor_mean = patch.mean(0)
            self.floor_std = np.maximum(patch.std(0), 6.0)
            self._request = False

        diff = (lab - self.floor_mean) / self.floor_std
        diff[..., 0] *= 0.5                                  # lighting changes matter less than colour
        nonfloor = (np.sqrt((diff ** 2).sum(2)) > config.OBSTACLE_FLOOR_SIGMA).astype(np.uint8) * 255
        nonfloor = cv2.morphologyEx(nonfloor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 60, 150)

        RH, RW = nonfloor.shape
        frac = np.zeros((ROWS, COLS))
        for r in range(ROWS):
            for c in range(COLS):
                ys, ye = r * RH // ROWS, (r + 1) * RH // ROWS
                xs, xe = c * RW // COLS, (c + 1) * RW // COLS
                area = float((ye - ys) * (xe - xs))
                nf = cv2.countNonZero(nonfloor[ys:ye, xs:xe]) / area
                ed = cv2.countNonZero(edges[ys:ye, xs:xe]) / area
                frac[r, c] = max(nf, 0.0) if ed < 0.10 else max(nf, 0.0) + 0.15   # busy edges add evidence
        blocked = frac >= config.OBSTACLE_BLOCK_FRACTION

        if not blocked[-1, 1] and not blocked[-2, 1]:        # slowly follow lighting changes
            self.floor_mean = 0.98 * self.floor_mean + 0.02 * self._floor_patch(lab).mean(0)

        lane_dist = []
        for c in range(COLS):
            rows = [r for r in range(ROWS) if blocked[r, c]]
            lane_dist.append(self._row_distance(max(rows), h, w) if rows else float("inf"))
        level, text = self._advice(lane_dist)
        return {"cells": frac, "blocked": blocked, "lane_dist": lane_dist, "level": level, "instruction": text}

    @staticmethod
    def _advice(d):
        left, center, right = d
        stop, caution = config.OBSTACLE_STOP_M, config.OBSTACLE_CAUTION_M
        if center == float("inf") or center > caution:
            if left <= stop:
                return "caution", "Path clear. Obstacle close on your left."
            if right <= stop:
                return "caution", "Path clear. Obstacle close on your right."
            return "clear", "Path clear. Keep going."
        level = "stop" if center <= stop else "caution"
        side = max(left, right)
        if side > center + 0.4:
            go = "left" if left > right else "right"
            lead = "Stop!" if level == "stop" else "Slow down."
            return level, f"{lead} Obstacle ahead, about {center:.1f} meters. Move {go}."
        return "stop", "Stop! Path blocked ahead. Turn around or wait."

    def draw(self, frame, res):
        if res is None:
            return
        h, w = frame.shape[:2]
        y0 = int(h * config.OBSTACLE_ROI_TOP)
        overlay = frame.copy()
        for r in range(ROWS):
            for c in range(COLS):
                x1, x2 = c * w // COLS, (c + 1) * w // COLS
                y1 = y0 + r * (h - y0) // ROWS
                y2 = y0 + (r + 1) * (h - y0) // ROWS
                color = (0, 0, 255) if res["blocked"][r, c] else (0, 160, 0)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
        for c in range(1, COLS):
            cv2.line(frame, (c * w // COLS, y0), (c * w // COLS, h), (255, 255, 255), 1)
        for c, d in enumerate(res["lane_dist"]):
            label = "clear" if d == float("inf") else f"~{d:.1f}m"
            cv2.putText(frame, f"{LANES[c]}: {label}", (c * w // COLS + 6, h - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        color = {"clear": (0, 140, 0), "caution": (0, 165, 255), "stop": (0, 0, 220)}[res["level"]]
        cv2.rectangle(frame, (0, 0), (w, 34), color, -1)
        cv2.putText(frame, res["instruction"], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)