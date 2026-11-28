"""Optional YOLO object detection (CPU). Loaded lazily, only when the user enables it."""
import config


class ObjectDetector:
    def __init__(self):
        self.model = None
        self.error = ""
        self._n = 0
        self._last = []

    def ensure_loaded(self):
        if self.model is not None:
            return True
        try:
            from ultralytics import YOLO
        except Exception:
            self.error = "Objects: run 'pip install ultralytics' to enable YOLO."
            return False
        try:
            local = config.MODELS_DIR / config.OBJECT_MODEL
            self.model = YOLO(str(local) if local.exists() else config.OBJECT_MODEL)
        except Exception as exc:
            self.error = f"Objects: could not load YOLO model ({exc})"
            return False
        return True

    def detect(self, frame):
        if self.model is None:
            return []
        self._n += 1
        if (self._n - 1) % config.OBJECT_EVERY_N:
            return self._last
        try:
            res = self.model.predict(frame, imgsz=config.OBJECT_IMGSZ, conf=config.OBJECT_CONF,
                                     classes=list(config.OBJECT_CLASSES), device="cpu", verbose=False)[0]
            dets = []
            for b in res.boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                cls = int(b.cls[0])
                dets.append({"label": config.OBJECT_CLASSES.get(cls, str(cls)),
                             "bbox": (x1, y1, x2 - x1, y2 - y1), "conf": float(b.conf[0])})
            self._last = dets
        except Exception as exc:
            self.error = f"Objects: inference failed ({exc})"
            self.model = None
            self._last = []
        return self._last