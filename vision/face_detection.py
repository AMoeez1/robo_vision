"""Face DETECTION (not identification) using OpenCV Haar Cascade.

Swap this class for a MediaPipe / DNN detector later: keep the same detect() output.
"""
import cv2
import config


class FaceDetector:
    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        self.available = not self.cascade.empty()
        self.error = "" if self.available else f"Haar cascade file not found: {path}"

    def detect(self, frame):
        if not self.available:
            return []
        s = config.FACE_PROCESS_SCALE
        small = cv2.resize(frame, None, fx=s, fy=s) if s != 1.0 else frame
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        min_size = tuple(max(20, int(v * s)) for v in config.FACE_MIN_SIZE)
        rects = self.cascade.detectMultiScale(
            gray, scaleFactor=config.FACE_SCALE_FACTOR,
            minNeighbors=config.FACE_MIN_NEIGHBORS, minSize=min_size)
        return [{"label": "face", "bbox": tuple(int(v / s) for v in r)} for r in rects]