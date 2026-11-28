"""Motion detection with MOG2 background subtraction."""
import cv2
import numpy as np
import config


class MotionDetector:
    def __init__(self):
        self.kernel = np.ones((3, 3), np.uint8)
        self.reset()

    def reset(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=config.MOTION_HISTORY, varThreshold=config.MOTION_VAR_THRESHOLD, detectShadows=True)
        self.frames = 0
        self.level = 0.0            # % of pixels moving
        self.last_contours = []

    def detect(self, frame):
        small = cv2.GaussianBlur(cv2.resize(frame, None, fx=0.5, fy=0.5), (5, 5), 0)
        fg = self.bg.apply(small)
        _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)   # drop shadows (value 127)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        self.level = 100.0 * cv2.countNonZero(mask) / mask.size
        self.last_contours = []
        if self.frames < config.MOTION_WARMUP_FRAMES:
            self.frames += 1
            return []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            if cv2.contourArea(c) < config.MOTION_MIN_AREA / 4:
                continue
            c2 = c * 2
            self.last_contours.append(c2)
            x, y, w, h = cv2.boundingRect(c2)
            dets.append({"label": "motion", "bbox": (x, y, w, h)})
        return dets