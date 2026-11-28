"""OpenCV dashboard: webcam view + status panel with clickable feature toggles."""
import cv2
import numpy as np

from integration.perception import put_text

FEATURE_ROWS = [
    ("faces", "1  Face detection"),
    ("colors", "2  Color detection"),
    ("hands", "3  Hands / gestures"),
    ("objects", "4  Object detection (YOLO)"),
    ("motion", "5  Motion detection"),
    ("tracking", "6  Tracking overlay"),
    ("pose", "7  Body mimic (pose)"),
    ("obstacles", "8  Obstacle warning"),
]
KEYMAP = {"1": "faces", "2": "colors", "3": "hands", "4": "objects", "5": "motion", "6": "tracking",
          "7": "pose", "8": "obstacles", "c": "camera", "r": "robot", "v": "voice", "f": "calib", "m": "mirror"}
BG, TXT, DIM = (36, 36, 36), (230, 230, 230), (150, 150, 150)
GOOD, BAD = (120, 230, 120), (90, 90, 255)
LEVEL_COLOR = {"clear": GOOD, "caution": (60, 190, 255), "stop": BAD}


class Dashboard:
    WINDOW = "Computer Vision (real webcam)"
    PANEL_W = 330
    HEIGHT = 680

    def __init__(self, perception):
        self.perception = perception
        self.actions = []
        self._boxes = []
        cv2.namedWindow(self.WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.WINDOW, self._on_mouse)

    # ---------- input ----------
    def _on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for x1, y1, x2, y2, action in self._boxes:
            if x1 <= x <= x2 and y1 <= y <= y2:
                self._do(action)
                break

    def _do(self, action):
        if action in self.perception.features:
            self.perception.toggle(action)
        else:
            self.actions.append(action)

    def handle_key(self, key):
        if key in (-1, 255):
            return
        ch = chr(key).lower() if 0 <= key < 128 else ""
        if ch in KEYMAP:
            self._do(KEYMAP[ch])
        elif ch == "q" or key == 27:
            self.actions.append("quit")

    def pop_actions(self):
        acts, self.actions = self.actions, []
        return acts

    # ---------- drawing ----------
    def render(self, frame, result, info):
        h, w = frame.shape[:2]
        canvas = np.zeros((max(self.HEIGHT, h), w + self.PANEL_W, 3), np.uint8)
        canvas[:h, :w] = frame
        canvas[:, w:] = BG
        x0, y = w + 14, 26
        f = self.perception.features
        self._boxes = []

        def line(text, color=TXT, scale=0.5, dy=21):
            nonlocal y
            put_text(canvas, text, (x0, y), color, scale)
            y += dy

        def wrap(text, color, scale=0.45, width=44):
            nonlocal y
            for i in range(0, len(text), width):
                put_text(canvas, text[i:i + width], (x0, y), color, scale)
                y += 17

        line("HUMANOID VISION", (255, 220, 120), 0.65, 26)
        fps = info["fps"]
        line(f"FPS: {fps:.1f}", GOOD if fps >= 15 else BAD)
        line(f"Camera {info['camera']} | view {'mirrored' if info['mirror'] else 'normal'} | "
             f"voice {'ON' if info['voice'] else 'OFF'}", DIM, 0.42)
        y += 2
        nf = len([t for t in result.faces if t.status == "tracking"])
        line(f"Faces: {nf}" if f["faces"] else "Faces: off")
        colors = sorted({t.label for t in result.colors if t.status == "tracking"})
        line(("Colors: " + (", ".join(colors) or "-")) if f["colors"] else "Colors: off")
        hands = "; ".join(f'{hd["hand"]}: {hd["gesture"]}' for hd in result.hands)
        line(("Hands: " + (hands or "-")) if f["hands"] else "Hands: off", scale=0.45)
        if f["objects"]:
            counts = {}
            for o in result.objects:
                counts[o["label"]] = counts.get(o["label"], 0) + 1
            line("Objects: " + (", ".join(f"{k} x{v}" for k, v in counts.items()) or "-"), scale=0.45)
        else:
            line("Objects: off")
        line(f"Motion: {result.motion_level:.1f}%" if f["motion"] else "Motion: off")
        y += 2
        if f["pose"]:
            line("Body: " + info["posture"], (120, 200, 255), 0.5)
            if info["pose_note"]:
                wrap(info["pose_note"], DIM)
        else:
            line("Body mimic: off")
        obs = result.obstacle
        if f["obstacles"] and obs:
            line(f"Path: {obs['level'].upper()}", LEVEL_COLOR[obs["level"]], 0.55)
            wrap(obs["instruction"], LEVEL_COLOR[obs["level"]])
        else:
            line("Path warning: off")
        y += 2
        line("Robot: " + info["sim_status"], DIM, 0.45)
        if info["events"]:
            line("Last event: " + info["events"][-1], (120, 200, 255), 0.45)
        y += 4

        cv2.line(canvas, (x0 - 4, y - 12), (w + self.PANEL_W - 10, y - 12), (80, 80, 80), 1)
        put_text(canvas, "Features (click or press number)", (x0, y + 4), DIM, 0.45)
        y += 24
        for key, label in FEATURE_ROWS:
            on = f[key]
            cv2.rectangle(canvas, (x0, y - 13), (x0 + 16, y + 3), GOOD if on else (90, 90, 90), -1 if on else 1)
            put_text(canvas, label, (x0 + 26, y), TXT if on else DIM, 0.5)
            self._boxes.append((x0, y - 16, w + self.PANEL_W - 10, y + 6, key))
            y += 24
        y += 4
        for text in ("C camera   R robot on/off   V voice", "F calibrate floor   M mirror   Q quit"):
            put_text(canvas, text, (x0, y), DIM, 0.45)
            y += 18
        y += 4
        for msg in self.perception.notices.values():
            wrap(msg, BAD, 0.42, 46)

        put_text(canvas, "Real webcam -> OpenCV/MediaPipe.  Robot camera is a separate window.", (10, h + 24), DIM, 0.45)
        return canvas

    def show(self, canvas):
        cv2.imshow(self.WINDOW, canvas)