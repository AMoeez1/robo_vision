"""MediaPipe Hands: landmarks, left/right, finger states, basic gestures."""
import math
import cv2
import config

try:
    import mediapipe as mp
    _MP_ERROR = ""
except Exception as exc:  # not installed / incompatible
    mp = None
    _MP_ERROR = f"MediaPipe unavailable: {exc}"

# finger name -> (tip landmark, pip landmark)
FINGERS = {"Index": (8, 6), "Middle": (12, 10), "Ring": (16, 14), "Pinky": (20, 18)}


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class HandDetector:
    def __init__(self):
        self.available = mp is not None
        self.error = _MP_ERROR
        self.hands = None
        if self.available:
            if not hasattr(mp, "solutions"):
                self.available = False
                self.error = ("MediaPipe Hands failed to start: installed MediaPipe "
                              "has no 'solutions' module (>=0.10.22). "
                              "Install a compatible version: pip install 'mediapipe>=0.10.9,<0.10.22'")
            else:
                try:
                    self.hands = mp.solutions.hands.Hands(
                        static_image_mode=False,
                        max_num_hands=config.HAND_MAX,
                        model_complexity=config.HAND_MODEL_COMPLEXITY,
                        min_detection_confidence=config.HAND_DETECT_CONF,
                        min_tracking_confidence=config.HAND_TRACK_CONF)
                    self._draw = mp.solutions.drawing_utils
                    self._styles = mp.solutions.drawing_styles
                    self._conn = mp.solutions.hands.HAND_CONNECTIONS
                except Exception as exc:
                    self.available = False
                    self.error = f"MediaPipe Hands failed to start: {exc}"

    @staticmethod
    def finger_states(pts):
        wrist = pts[0]
        states = {name: _d(pts[tip], wrist) > _d(pts[pip], wrist) * 1.2 for name, (tip, pip) in FINGERS.items()}
        states["Thumb"] = _d(pts[4], pts[17]) > _d(pts[3], pts[17]) * 1.1
        return states

    @staticmethod
    def classify(pts, fingers):
        n_ext = sum(fingers[n] for n in FINGERS)
        if n_ext == 4:
            return "Open Palm"
        if n_ext == 0:
            thumb_up = fingers["Thumb"] and pts[4][1] < pts[3][1] < pts[2][1] and pts[4][1] < min(pts[5][1], pts[9][1]) - 15
            return "Thumbs Up" if thumb_up else "Closed Fist"
        return "Other"

    def detect(self, frame):
        if not self.available:
            return []
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.hands.process(rgb)
        out = []
        if not res.multi_hand_landmarks:
            return out
        h, w = frame.shape[:2]
        for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
            pts = [(int(p.x * w), int(p.y * h)) for p in lm.landmark]
            fingers = self.finger_states(pts)
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            bbox = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
            out.append({
                "hand": handed.classification[0].label,    # frame is mirrored before detection -> correct for the user
                "gesture": self.classify(pts, fingers),
                "fingers": fingers, "points": pts, "bbox": bbox,
                "center": (bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2),
                "landmarks": lm,
            })
        return out

    def draw(self, frame, hands):
        for hd in hands:
            self._draw.draw_landmarks(frame, hd["landmarks"], self._conn,
                                      self._styles.get_default_hand_landmarks_style(),
                                      self._styles.get_default_hand_connections_style())
            x, y, _, _ = hd["bbox"]
            ext = [n for n, v in hd["fingers"].items() if v]
            text = f'{hd["hand"]}: {hd["gesture"]}'
            cv2.putText(frame, text, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, text, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(frame, "up: " + ",".join(ext) if ext else "up: -", (x, y + hd["bbox"][3] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)