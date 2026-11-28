"""HSV colour detection: Red, Orange, Yellow, Green, Blue (several at once)."""
import cv2
import numpy as np
import config


class ColorDetector:
    def __init__(self):
        self.kernel = np.ones((5, 5), np.uint8)

    def detect(self, frame):
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)      # BGR -> HSV
        detections = []
        for name, ranges in config.COLOR_RANGES.items():
            mask = None
            for lo, hi in ranges:
                part = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
                mask = part if mask is None else cv2.bitwise_or(mask, part)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:config.COLOR_MAX_PER_COLOR]
            for c in contours:
                area = cv2.contourArea(c)
                if area < config.COLOR_MIN_AREA:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                detections.append({"label": name, "bbox": (x, y, w, h), "extra": {"area": area}})
        return detections