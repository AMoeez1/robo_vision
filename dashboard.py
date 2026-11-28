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
]
KEYMAP = {"1": "faces", "2": "colors", "3": "hands", "4": "objects", "5": "motion", "6": "tracking",
          "c": "camera", "r": "robot"}
BG = (36, 36, 36)
TXT = (230, 230, 230)
DIM = (150, 150, 150)
GOOD = (120, 230, 120)
BAD = (90, 90, 255)


class Dashboard:
    WINDOW = "Computer Vision (real webcam)"
    PANEL_W = 310
    HEIGHT = 560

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
        x0, y = w + 14, 28
        f = self.perception.features
        self._boxes = []

        def line(text, color=TXT, scale=0.5, dy=22):
            nonlocal y
            put_text(canvas, text, (x0, y), color, scale)
            y += dy

        line("HUMANOID VISION", (255, 220, 120), 0.65, 28)
        fps = info["fps"]
        line(f"FPS: {fps:.1f}", GOOD if fps >= 15 else BAD)
        line(f"Frame: {w}x{h}   Camera index: {info['camera']}", DIM, 0.45)
        y += 4

        nf = len([t for t in result.faces if t.status == "tracking"])
        line(f"Face detection: {'ACTIVE' if f['faces'] else 'OFF'}   Faces: {nf if f['faces'] else '-'}")
        colors = sorted({t.label for t in result.colors if t.status == "tracking"})
        line("Colors: " + (", ".join(colors) if colors else "-") if f["colors"] else "Colors: off")
        hands = "; ".join(f'{hd["hand"]}: {hd["gesture"]}' for hd in result.hands)
        line("Hands: " + (hands if hands else "-") if f["hands"] else "Hands: off", scale=0.45)
        if f["objects"]:
            counts = {}
            for o in result.objects:
                counts[o["label"]] = counts.get(o["label"], 0) + 1
            line("Objects: " + (", ".join(f"{k} x{v}" for k, v in counts.items()) or "-"), scale=0.45)
        else:
            line("Objects: off")
        line(f"Motion: {result.motion_level:.1f}%  ({len(result.motion)} movers)" if f["motion"] else "Motion: off")
        y += 4
        line("Robot: " + info["sim_status"], DIM, 0.45)
        if info["events"]:
            line("Events: " + info["events"][-1], (120, 200, 255), 0.45)
        y += 8

        cv2.line(canvas, (x0 - 4, y - 14), (w + self.PANEL_W - 10, y - 14), (80, 80, 80), 1)
        put_text(canvas, "Controls (click or press key)", (x0, y), DIM, 0.45)
        y += 22
        for key, label in FEATURE_ROWS:
            on = f[key]
            cv2.rectangle(canvas, (x0, y - 13), (x0 + 16, y + 3), GOOD if on else (90, 90, 90), -1 if on else 1)
            put_text(canvas, label, (x0 + 26, y), TXT if on else DIM, 0.5)
            self._boxes.append((x0, y - 16, w + self.PANEL_W - 10, y + 6, key))
            y += 26
        for action, label in (("camera", f"C  Switch camera (now {info['camera']})"),
                              ("robot", f"R  Robot response: {'ON' if info['robot_on'] else 'OFF'}")):
            put_text(canvas, label, (x0 + 26, y), TXT, 0.5)
            cv2.rectangle(canvas, (x0, y - 13), (x0 + 16, y + 3), (200, 160, 60), 1)
            self._boxes.append((x0, y - 16, w + self.PANEL_W - 10, y + 6, action))
            y += 26
        put_text(canvas, "Q / Esc  Quit", (x0 + 26, y), DIM, 0.5)
        y += 28
        for msg in self.perception.notices.values():
            for i in range(0, len(msg), 42):
                put_text(canvas, msg[i:i + 42], (x0, y), BAD, 0.42)
                y += 16

        fy = h + 24
        put_text(canvas, "Real webcam -> OpenCV/MediaPipe. Robot camera is a separate window.", (10, fy), DIM, 0.45)
        return canvas

    def show(self, canvas):
        cv2.imshow(self.WINDOW, canvas)